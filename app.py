# https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32
# app.py — Modal + H100, Z-Image-Turbo (ZIT) uint4 SDNQ
import modal
from fastapi import FastAPI, Response, BackgroundTasks
from pydantic import BaseModel
import gc
import os
import json
import time

app = modal.App("zit-h100-stable")

# Define Modal Volumes
# 1. Model Weights (Shared)
model_vol = modal.Volume.from_name("zit-model-vol", create_if_missing=True)
# 2. Results & Job State (Persistent)
results_vol = modal.Volume.from_name("zit-results-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git")
    .pip_install(
        "ninja",
        "packaging",
        "setuptools",
    )
    .pip_install(
        "torch==2.5.1",
    )
    .pip_install(
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
    )
    .pip_install(
        "transformers",
        "accelerate",
        "safetensors",
        "xformers",
        "Pillow",
        "huggingface_hub",
        "fastapi[standard]",
        "triton",
        "requests",
        "diffusers==0.36.0",
    )
    .env({"REFRESH_TAG": "flash_attn_283_v4"})
    .add_local_file("common.py", "/root/common.py")
)

GPU = "H100"
MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
MODEL_ID_BASE = "Tongyi-MAI/Z-Image"
# Shared mount point for the volume
MODELS_DIR = "/models"
# Subdirectories within the volume for each model
MODEL_DIR = f"{MODELS_DIR}/turbo"
MODEL_DIR_BASE = f"{MODELS_DIR}/base"
results_dir = "/results"

@app.function(
    image=image,
    volumes={MODELS_DIR: model_vol},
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

@app.function(
    image=image,
    volumes={MODELS_DIR: model_vol},
    timeout=3600,  # 1 hour timeout for download
    secrets=[modal.Secret.from_dict({"HF_TOKEN": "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"})],
)
def download_base_model():
    """Downloads the base model to the Modal Volume."""
    from huggingface_hub import snapshot_download
    import os
    
    print(f"Downloading {MODEL_ID_BASE} to {MODEL_DIR_BASE}...")
    snapshot_download(
        repo_id=MODEL_ID_BASE,
        local_dir=MODEL_DIR_BASE,
        ignore_patterns=["*.git*"],  # Ignore git metadata
        token=os.environ["HF_TOKEN"],
    )
    print("Download complete.")
    model_vol.commit()  # Persist changes to the volume

@app.cls(
    image=image,
    gpu=GPU,
    volumes={MODELS_DIR: model_vol, results_dir: results_vol},  # Mount both volumes
    timeout=1800,  # Increased timeout for compilation and autotuning
    scaledown_window=300, # Keep warm for 5 minutes
    max_containers=1,
)
@modal.concurrent(max_inputs=10)
class ZITService:
    @modal.enter()
    def setup(self):
        import torch
        import os
        from diffusers import DiffusionPipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Optimize for H100 Tensor Cores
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
            attn_implementation="flash_attention_2",
        ).to(self.device)

        from diffusers.utils.import_utils import is_flash_attn_available
        has_fa2 = is_flash_attn_available()
        print(f"Flash Attention 2 Available: {has_fa2}")
        if has_fa2:
            print(json.dumps({"message": "model_loaded", "method": "flash_attention_2"}))
        
        # Optimize memory layout for Tensor Cores
        self.pipe.to(memory_format=torch.channels_last)
            
        # H100 Optimization: torch.compile
        # Stability fix: Set fallback_random for reproducible compile behavior
        torch._inductor.config.fallback_random = True
        
        # TEMPORARILY DISABLED: Investigating IndexError: shape mismatch in transformer
        # if hasattr(self.pipe, "transformer"):
        #     print("Compiling transformer (reduce-overhead)...")
        #     self.pipe.transformer = torch.compile(
        #         self.pipe.transformer, 
        #         mode="reduce-overhead", 
        #         fullgraph=False,
        #     )
        
        if hasattr(self.pipe, "vae"):
             # Compile VAE decode for faster image decoding
             print("Compiling VAE decode...")
            #  self.pipe.vae.decode = torch.compile(
            #      self.pipe.vae.decode, 
            #      mode="reduce-overhead", 
            #      fullgraph=False,
            #  )

        # Warmup to trigger compilation for all common aspect ratios
        # This ensures users don't hit cold-start compilation times for different shapes
        print("Warming up...")
        ratios = [
            (1024, 1024), # 1:1
        ]
        
        for w, h in ratios:
            try:
                print(f"Compiling/Warming up for {w}x{h}...")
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
        print("All warmups complete.")

    def _update_status(self, job_id, status, error=None):
        """Helper to update the job status JSON on the persistent volume."""
        status_data = {"status": status, "updated_at": time.time()}
        if error:
            status_data["error"] = str(error)
        
        path = os.path.join(results_dir, f"{job_id}.json")
        tmp_path = f"{path}.tmp"
        
        with open(tmp_path, "w") as f:
            json.dump(status_data, f)
            f.flush()
            os.fsync(f.fileno())
            
        os.replace(tmp_path, path)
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

        # 2. Dimensions are usually managed by caller/pre-processor, but ensured here
        # (Assuming client sends multiples of 8 or we trust model to handle it, but explicit snap is safer)
        width = (width // 8) * 8
        height = (height // 8) * 8

        # 3. GC
        gc.collect()
        torch.cuda.empty_cache()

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
                for i in range(3):
                    try:
                        requests.post(webhook_url, json={"job_id": job_id, "status": "completed"}, timeout=10)
                        break
                    except Exception as e:
                        print(f"Webhook attempt {i+1} failed for {job_id}: {e}")
                        time.sleep(2 ** i)

        except torch.cuda.OutOfMemoryError as e:
            print(f"CRITICAL: OOM detected. Restarting container... Error: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Generation failed: {e}")
            self._update_status(job_id, "failed", error=str(e))
            if webhook_url:
                 for i in range(3):
                    try:
                        requests.post(webhook_url, json={"job_id": job_id, "status": "failed", "error": str(e)}, timeout=10)
                        break
                    except: 
                        time.sleep(2 ** i)
        finally:
            if img is not None:
                del img
            gc.collect()
            torch.cuda.empty_cache()


@app.cls(
    image=image,
    gpu=GPU,
    volumes={MODELS_DIR: model_vol, results_dir: results_vol},  # Mount base model volume
    timeout=1800,
    scaledown_window=300,
    max_containers=1,
)
@modal.concurrent(max_inputs=10)
class ZITEnhancedService:
    """Service for the Z-Image Base model."""
    @modal.enter()
    def setup(self):
        import torch
        import os
        from diffusers import DiffusionPipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        if not os.path.exists(os.path.join(MODEL_DIR_BASE, "model_index.json")):
            raise FileNotFoundError(f"Model not found at {MODEL_DIR_BASE}. Please run `modal run app.py::download_base_model` first.")

        print(f"Loading base model from {MODEL_DIR_BASE}...")
        self.pipe = DiffusionPipeline.from_pretrained(
            MODEL_DIR_BASE,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            local_files_only=True,
        ).to(self.device)
        
        self.pipe.to(memory_format=torch.channels_last)
        torch._inductor.config.fallback_random = True
        
        # Warmup for base model
        print("Warming up base model...")
        try:
            self.pipe(
                prompt="warmup", 
                num_inference_steps=1,
                width=1024,
                height=1024,
                guidance_scale=0.0
            )
        except Exception as e:
            print(f"⚠️ Base model warmup failed: {e}")
        print("Base model warmup complete.")

    def _update_status(self, job_id, status, error=None):
        """Helper to update status."""
        status_data = {"status": status, "updated_at": time.time()}
        if error:
            status_data["error"] = str(error)
        
        path = os.path.join(results_dir, f"{job_id}.json")
        tmp_path = f"{path}.tmp"
        
        with open(tmp_path, "w") as f:
            json.dump(status_data, f)
            f.flush()
            os.fsync(f.fileno())
            
        os.replace(tmp_path, path)
        results_vol.commit()

    @modal.method()
    def generate(
        self,
        job_id: str,
        prompt: str,
        steps: int = 28, # Recommended for base model
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        webhook_url: str | None = None
    ):
        import torch
        import sys
        import requests

        print(f"Starting base job {job_id}...")
        self._update_status(job_id, "generating")

        width = (width // 8) * 8
        height = (height // 8) * 8

        gc.collect()
        torch.cuda.empty_cache()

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
                guidance_scale=5.0, # Base model typically needs CFG
                generator=gen,
            ).images[0]

            out_path = os.path.join(results_dir, f"{job_id}.png")
            img.save(out_path, format="PNG")
            
            self._update_status(job_id, "completed")
            print(f"Base job {job_id} completed successfully.")

            if webhook_url:
                for i in range(3):
                    try:
                        requests.post(webhook_url, json={"job_id": job_id, "status": "completed"}, timeout=10)
                        break
                    except Exception as e:
                        time.sleep(2 ** i)

        except torch.cuda.OutOfMemoryError as e:
            print(f"CRITICAL: OOM detected. Restarting container... Error: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Base generation failed: {e}")
            self._update_status(job_id, "failed", error=str(e))
            if webhook_url:
                 for i in range(3):
                    try:
                        requests.post(webhook_url, json={"job_id": job_id, "status": "failed", "error": str(e)}, timeout=10)
                        break
                    except: 
                        time.sleep(2 ** i)
        finally:
            if img is not None:
                del img
            gc.collect()
            torch.cuda.empty_cache()


# --- Async API Implementation (Submit & Poll) ---

# --- Async API Implementation (Submit & Poll) ---

from common import create_fastapi_app

web_app = create_fastapi_app(
    title="Z-Image-Turbo H100 Async API", 
    service_cls=ZITService,
    results_dir=results_dir,
    results_vol=results_vol
)

@app.function(image=image, volumes={results_dir: results_vol})
@modal.asgi_app()
def fastapi_app():
    return web_app


web_app_base = create_fastapi_app(
    title="Z-Image Base H100 Async API", 
    service_cls=ZITEnhancedService,
    results_dir=results_dir,
    results_vol=results_vol
)

@app.function(image=image, volumes={results_dir: results_vol})
@modal.asgi_app()
def base_fastapi_app():
    return web_app_base

