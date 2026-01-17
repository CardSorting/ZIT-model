# https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32
# app_a10g.py — Modal + A10G, Z-Image-Turbo (ZIT) uint4 SDNQ
import modal
from fastapi import FastAPI, Response
from pydantic import BaseModel
import gc

import modal
from fastapi import FastAPI, Response, BackgroundTasks
from pydantic import BaseModel
import gc
import os
import json
import time

app = modal.App("zit-a10g")

# Define Modal Volumes
# 1. Model Weights (Shared)
model_vol = modal.Volume.from_name("zit-model-vol", create_if_missing=True)
# 2. Results & Job State (Persistent)
results_vol = modal.Volume.from_name("zit-results-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim()
    .apt_install("git")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "safetensors",
        "xformers",
        "Pillow",
        "huggingface_hub",
        "fastapi[standard]",
        "triton",
        "packaging",
        "ninja",
        "requests", # For webhooks
    )
    .pip_install("git+https://github.com/huggingface/diffusers.git")
)

GPU = "A10G"
MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
MODEL_DIR = "/model"
results_dir = "/results"

@app.function(
    image=image,
    volumes={MODEL_DIR: model_vol},
    timeout=3600,  # 1 hour timeout for download
    secrets=[modal.Secret.from_dict({"HF_TOKEN": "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"})],
)
def download_model():
    """Downloads the model to the Modal Volume."""
    from huggingface_hub import snapshot_download
    import os
    
    print(f"Downloading {MODEL_ID} to {MODEL_DIR}...")
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=MODEL_DIR,
        ignore_patterns=["*.git*"],  # Ignore git metadata
        token=os.environ["HF_TOKEN"],
    )
    print("Download complete.")
    model_vol.commit()  # Persist changes to the volume

@app.cls(
    image=image,
    gpu=GPU,
    volumes={MODEL_DIR: model_vol, results_dir: results_vol},  # Mount both volumes
    timeout=1800,
    container_idle_timeout=300, # Keep warm for 5 minutes
    allow_concurrent_inputs=10, # Handle bursts but queue efficiently
    concurrency_limit=1, # Strict serialization for GPU safety on A10G
)
class ZITServiceA10G:
    @modal.enter()
    def setup(self):
        import torch
        import os
        from diffusers import DiffusionPipeline

        # Optimize for VRAM fragmentation (Critical for long-running A10G)
        os.environ["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:128"

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Optimize for Ampere (A10G) Tensor Cores
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        # Check if model exists in volume
        if not os.path.exists(os.path.join(MODEL_DIR, "model_index.json")):
            raise FileNotFoundError(f"Model not found at {MODEL_DIR}. Please run `modal run app.py::download_model` first.")

        print(f"Loading model from {MODEL_DIR}...")
        self.pipe = DiffusionPipeline.from_pretrained(
            MODEL_DIR,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            local_files_only=True,
        ).to(self.device)
        
        # Optimize memory layout for Tensor Cores
        self.pipe.to(memory_format=torch.channels_last)
            

        # A10G Optimization: Disable torch.compile for stability and enable memory saving
        # Enable VAE slicing and tiling to prevent OOM
        print("Enabling VAE slicing and tiling for A10G...")
        try:
            self.pipe.enable_vae_slicing()
            self.pipe.enable_vae_tiling()
        except AttributeError:
             print("WARNING: Pipeline does not support VAE slicing/tiling. Skipping.")
        except Exception as e:
             print(f"WARNING: Failed to enable VAE optimizations: {e}")
        
        # Enable attention slicing for memory savings
        print("Enabling attention slicing (max)...")
        self.pipe.enable_attention_slicing("max")
        
        # Force garbage collection
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect() # Deep clean

        # Warmup (no compile, just load check)
        print("Warming up...")
        ratios = [
            (1024, 1024), # 1:1
        ]
        
        for w, h in ratios:
            try:
                print(f"Warming up for {w}x{h}...")
                self.pipe(
                    prompt="warmup", 
                    num_inference_steps=1,
                    width=w,
                    height=h,
                    guidance_scale=0.0
                )
            except Exception as e:
                print(f"⚠️ Warmup failed for {w}x{h}: {e}")
                print("Continuing with other resolutions...")
                # Attempt recovery
                gc.collect()
                torch.cuda.empty_cache()
        print("All warmups complete.")

    def _update_status(self, job_id, status, error=None):
        """Helper to update the job status JSON on the persistent volume."""
        status_data = {"status": status, "updated_at": time.time()}
        if error:
            status_data["error"] = str(error)
        
        path = os.path.join(results_dir, f"{job_id}.json")
        with open(path, "w") as f:
            json.dump(status_data, f)
        
        # IMPORTANT: Commit to make it visible to other containers immediately
        # Note: modal.Volume commiting can be slow if volume is large, 
        # but for small JSONs it's the only way to ensure strong consistency if using multi-container.
        # However, for simple setups, writing to the shared POSIX mount is usually sufficient 
        # if the web endpoint reads from the same volume.
        results_vol.commit()

    @modal.method()
    def generate(
        self,
        job_id: str,
        prompt: str,
        steps: int = 9,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        webhook_url: str | None = None
    ):
        """
        Runs generation and saves result to volume.
        """
        import torch
        import sys
        import requests

        print(f"Starting job {job_id}...")
        self._update_status(job_id, "generating")

        # 1. Validate Max Resolution
        MAX_PIXELS = 1536 * 1536 # Approx 2.3MP
        if width * height > MAX_PIXELS:
            err = f"Resolution {width}x{height} exceeds maximum allowed pixels."
            self._update_status(job_id, "failed", error=err)
            return

        # 2. Snap dimensions to multiples of 8 (prevent padding OOMs)
        width = (width // 8) * 8
        height = (height // 8) * 8

        # 3. Pre-Flight VRAM Safety Check
        t_free, t_total = torch.cuda.mem_get_info()
        t_free_gb = t_free / (1024 ** 3)
        if t_free_gb < 1.5: 
            print(f"PRE-FLIGHT CHECK FAILED: Only {t_free_gb:.2f}GB VRAM free. Restarting container for stability.")
            sys.exit(1) # Modal will restart this container and retry the input if retries enabled, strictly speaking we should fail the job if valid. 
                        # But failing hard here lets Modal infrastructure handle retries or fresh container.

        # 4. Aggressive GC before run
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        gen = torch.Generator(self.device)
        if seed is not None:
            gen.manual_seed(seed)
        else:
            seed = gen.seed()

        img = None
        try:
            img = self.pipe(
                prompt=prompt,
                num_inference_steps=steps,
                width=width,
                height=height,
                guidance_scale=0.0,
                generator=gen,
            ).images[0]
            
            # Save Image
            out_path = os.path.join(results_dir, f"{job_id}.png")
            img.save(out_path, format="PNG")
            
            # Mark Success
            self._update_status(job_id, "completed")
            print(f"Job {job_id} completed successfully.")

            # Fire Webhook
            if webhook_url:
                try:
                    requests.post(webhook_url, json={"job_id": job_id, "status": "completed"})
                except Exception as e:
                    print(f"Webhook failed for {job_id}: {e}")

        except torch.cuda.OutOfMemoryError as e:
            print(f"CRITICAL: OOM detected. Restarting container... Error: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Generation failed: {e}")
            self._update_status(job_id, "failed", error=str(e))
            if webhook_url:
                 try:
                    requests.post(webhook_url, json={"job_id": job_id, "status": "failed", "error": str(e)})
                 except: pass
        finally:
            if img is not None:
                del img
            gc.collect()
            torch.cuda.empty_cache()


# --- Async API Implementation (Submit & Poll) ---

class GenerateRequest(BaseModel):
    prompt: str
    steps: int = 9
    width: int | None = None
    height: int | None = None
    aspect_ratio: str | None = None
    seed: int | None = None
    webhook_url: str | None = None

web_app = FastAPI(
    title="Z-Image-Turbo A10G Async API",
    description="Async Submit & Poll API for ZIT on A10G",
    version="2.0.0",
)

def get_dimensions(aspect_ratio: str | None, width: int | None, height: int | None) -> tuple[int, int]:
    # Default to 1024x1024 if nothing specified
    if not aspect_ratio and not width and not height:
        return 1024, 1024
        
    # If width/height explicit, use them (defaulting other to 1024 if missing)
    if width or height:
        return width or 1024, height or 1024

    ratios = {
        "1:1": (1024, 1024),
        "16:9": (1344, 768),
        "9:16": (768, 1344),
        "4:3": (1152, 864),
        "3:4": (864, 1152),
        "21:9": (1536, 640),
        "9:21": (640, 1536),
    }
    return ratios.get(aspect_ratio, (1024, 1024))

@web_app.get("/health")
async def health():
    """Health check endpoint for load balancers."""
    return {"status": "healthy", "service": "zit-a10g-async"}

@web_app.post("/generate")
async def submit_job(request: GenerateRequest, response: Response):
    import uuid
    
    job_id = str(uuid.uuid4())
    width, height = get_dimensions(request.aspect_ratio, request.width, request.height)
    
    # Initialize status file
    init_status = {"status": "queued", "created_at": time.time()}
    status_path = os.path.join(results_dir, f"{job_id}.json")
    
    # We write status proactively so polling immediately returns 'queued'
    # Note: Volume writing inside the web endpoint container
    with open(status_path, "w") as f:
        json.dump(init_status, f)
    # results_vol.commit() # Optional here for speed, but good for safety

    # Spawn background task on GPU
    ZITServiceA10G().generate.spawn(
        job_id=job_id,
        prompt=request.prompt,
        steps=request.steps,
        width=width,
        height=height,
        seed=request.seed,
        webhook_url=request.webhook_url
    )
    
    response.status_code = 202 # Accepted
    return {"job_id": job_id, "status": "queued"}

@web_app.get("/result/{job_id}")
async def get_result(job_id: str):
    """
    Polls for the result.
    - If status='completed', returns the PNG image.
    - If status='failed', returns JSON error.
    - If status='queued' | 'generating', returns JSON status.
    """
    # Force volume refresh to see latest updates from GPU workers
    results_vol.reload()
    
    status_path = os.path.join(results_dir, f"{job_id}.json")
    if not os.path.exists(status_path):
        return Response(status_code=404, content=json.dumps({"error": "Job not found"}), media_type="application/json")
        
    try:
        with open(status_path, "r") as f:
            status_data = json.load(f)
    except Exception:
        # Race condition handling
        return {"status": "unknown/reading"}

    status = status_data.get("status")
    
    if status == "completed":
        img_path = os.path.join(results_dir, f"{job_id}.png")
        if os.path.exists(img_path):
            with open(img_path, "rb") as f:
                img_bytes = f.read()
            return Response(content=img_bytes, media_type="image/png")
        else:
            return {"status": "completed", "error": "Image file missing"}
            
    # Return status JSON for all other states
    return status_data

@app.function(image=image, volumes={results_dir: results_vol}) # Web app needs access to results volume too
@modal.asgi_app()
def fastapi_app():
    return web_app
