# https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32
# app_a10g.py — Modal + A10G, Z-Image-Turbo (ZIT) uint4 SDNQ
import modal
import os
import time
import json
import gc

app = modal.App("zit-a10g")

# Define Modal Volumes
# 1. Model Weights (Shared)
model_vol = modal.Volume.from_name("zit-model-vol", create_if_missing=True)
# 2. Results & Job State (Persistent)
results_vol = modal.Volume.from_name("zit-results-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.11.0",
        "torchvision",
        "torchaudio",
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install(
        "transformers>=4.50.0",
        "accelerate",
        "safetensors",
        "Pillow",
        "huggingface_hub",
        "fastapi[standard]",
        "triton",
        "requests",
        "diffusers==0.37.1",
        "optimum",
        "peft",
    )
    .env({"REFRESH_TAG": "2026_v1", "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/torchinductor"})
    .add_local_file("common.py", "/root/common.py")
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
    scaledown_window=300, # Keep warm for 5 minutes
    max_containers=1, # Strict serialization for GPU safety on A10G
)
@modal.concurrent(max_inputs=10)  # Handle bursts but queue efficiently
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
            trust_remote_code=True,
        ).to(self.device)

        # Optimize memory layout for Tensor Cores
        self.pipe.to(memory_format=torch.channels_last)
            

        # A10G Optimization: Transformer compilation is disabled to fix "IndexError: index 10 is out of bounds for dimension 0 with size 10"
        # if hasattr(self.pipe, "transformer"):
        #     print("Compiling transformer (reduce-overhead)...")
        #     self.pipe.transformer = torch.compile(
        #         self.pipe.transformer, 
        #         mode="reduce-overhead", 
        #         fullgraph=False,
        #     )
        
        # Enable VAE slicing and tiling to prevent OOM
        print("Enabling VAE slicing and tiling for A10G...")
        try:
            self.pipe.enable_vae_slicing()
            self.pipe.enable_vae_tiling()
        except AttributeError:
             print("WARNING: Pipeline does not support VAE slicing/tiling. Skipping.")
        except Exception as e:
             print(f"WARNING: Failed to enable VAE optimizations: {e}")
        
        # Note: attention slicing is omitted as SDPA (built-in) handles memory efficiently
        # In PyTorch 2.11, SDPA is exceptionally good on Ampere.
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        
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
        steps: int | None = None,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        webhook_url: str | None = None,
        negative_prompt: str | None = None
    ):
        """
        Runs generation and saves result to volume.
        """
        import torch
        import sys
        import requests
        from common import get_responsive_negative_prompt

        print(f"Starting job {job_id}...")
        self._update_status(job_id, "generating")

        # 0. Handle Steps Defaults & Limits
        if steps is None:
            steps = 8
        
        # Turbo model is optimized for 1-10 steps.
        # CRITICAL FIX: Cap at 9 steps to prevent "IndexError: index 10 is out of bounds for size 10".
        if steps > 9:
            print(f"Capping Turbo steps from {steps} to 9 to prevent crash.")
            steps = 9
            
        print(f"Effective steps for {job_id}: {steps}")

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

        # 5. Final Negative Prompt
        final_negative_prompt = get_responsive_negative_prompt(prompt, negative_prompt)
        print(f"Negative Prompt: {final_negative_prompt}")

        img = None
        try:
            img = self.pipe(
                prompt=prompt,
                negative_prompt=final_negative_prompt,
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


# --- Async API Factory ---

from common import create_fastapi_app

web_app = create_fastapi_app(
    title="Z-Image-Turbo A10G Async API",
    service_cls=ZITServiceA10G,
    results_dir=results_dir,
    results_vol=results_vol
)

@app.function(image=image, volumes={results_dir: results_vol})
@modal.asgi_app()
def fastapi_app():
    return web_app
