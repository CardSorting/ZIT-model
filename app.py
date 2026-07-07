# https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32
# app.py — Modal + RTX6000, Z-Image-Turbo (ZIT) uint4 SDNQ
import modal
from fastapi import FastAPI, Response, BackgroundTasks
from pydantic import BaseModel
import gc
import os
import json
import time

app = modal.App("zit-rtx6000-stable")

# Define Modal Volumes
# 1. Model Weights (Shared)
model_vol = modal.Volume.from_name("zit-model-vol", create_if_missing=True)
# 2. Results & Job State (Persistent)
results_vol = modal.Volume.from_name("zit-results-vol", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0") # Added typical ML apt deps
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
        "optimum", # Modern addition for specialized kernels
        "peft",
    )
    .env({"REFRESH_TAG": "2026_v1", "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/torchinductor"})
    .add_local_file("common.py", "/root/common.py")
)

GPU = "RTX-PRO-6000"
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
        
        # Optimize for RTX 6000 Tensor Cores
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

        # Disable safety checker to prevent silent filtering
        if hasattr(self.pipe, "safety_checker") and self.pipe.safety_checker is not None:
            print("Disabling safety checker...")
            self.pipe.safety_checker = None
            
        # RTX 6000/Ada Lovelace Optimization: PyTorch 2.11 reduce-overhead
        # Stability fix: Set fallback_random for reproducible compile behavior
        torch._inductor.config.fallback_random = True
        # Enable FlexAttention/FlashAttention-4 backend
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        
        # High performance compilation for Ada Lovelace
        # NOTE: Transformer compilation is disabled to fix "IndexError: index 10 is out of bounds for dimension 0 with size 10"
        # This model's SDNQ implementation is incompatible with current inductor optimizations on the transformer block.
        # if hasattr(self.pipe, "transformer"):
        #     print("Compiling transformer (reduce-overhead)...")
        #     self.pipe.transformer = torch.compile(
        #         self.pipe.transformer, 
        #         mode="reduce-overhead", 
        #         fullgraph=False,
        #     )
        
        # VAE Compilation is temporarily disabled for stability during the environment transition.
        # if hasattr(self.pipe, "vae"):
        #      # Compile VAE decode for faster image decoding
        #      print("Compiling VAE decode...")
        #      self.pipe.vae.decode = torch.compile(
        #          self.pipe.vae.decode, 
        #          mode="reduce-overhead", 
        #          fullgraph=False,
        #      )

        # Warmup to trigger compilation for all common aspect ratios
        # This ensures users don't hit cold-start compilation times for different shapes
        print("Warming up for 2026 standards...")
        ratios = [
            (1024, 1024), # 1:1
            (1344, 768),  # 16:9
            (768, 1344),  # 9:16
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

        # 4. Final Negative Prompt
        from common import get_responsive_negative_prompt
        final_negative_prompt = get_responsive_negative_prompt(prompt, negative_prompt)
        print(f"Negative Prompt: {final_negative_prompt}")

        img = None
        try:
            result = self.pipe(
                prompt=prompt,
                negative_prompt=final_negative_prompt,
                num_inference_steps=steps,
                width=width,
                height=height,
                guidance_scale=0.0,
                generator=gen,
                output_type="pil",
            )

            if result is None:
                raise ValueError("Pipeline returned None")
            
            if not hasattr(result, "images") or result.images is None or len(result.images) == 0:
                raise ValueError(f"Pipeline returned invalid result: {result}")

            img = result.images[0]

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
        
        # Disable safety checker to prevent silent filtering
        if hasattr(self.pipe, "safety_checker") and self.pipe.safety_checker is not None:
            print("Disabling base safety checker...")
            self.pipe.safety_checker = None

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
        steps: int | None = None, # Recommended for base model
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        webhook_url: str | None = None,
        negative_prompt: str | None = None
    ):
        import torch
        import sys
        import requests
        from common import get_responsive_negative_prompt

        print(f"Starting base job {job_id}...")
        self._update_status(job_id, "generating")

        # 0. Handle Steps Defaults & Limits
        if steps is None:
            steps = 28
        
        # IMPORTANT: Base model has a hard limit of 28 steps (learned timestep embeddings).
        # Any index >= 29 will cause "index 29 is out of bounds for dimension 0 with size 29".
        if steps > 28:
            print(f"Capping Base steps from {steps} to 28 to prevent crash.")
            steps = 28
            
        print(f"Effective steps for {job_id} (Base): {steps}")

        width = (width // 8) * 8
        height = (height // 8) * 8

        # Calculate Responsive Negative Prompt
        final_negative_prompt = get_responsive_negative_prompt(prompt, negative_prompt)
        print(f"Negative Prompt: {final_negative_prompt}")

        gc.collect()
        torch.cuda.empty_cache()

        gen = torch.Generator(self.device)
        if seed is not None:
            gen.manual_seed(seed)
        else:
            seed = gen.seed()

        img = None
        try:
            result = self.pipe(
                prompt=prompt,
                negative_prompt=final_negative_prompt,
                num_inference_steps=steps,
                width=width,
                height=height,
                guidance_scale=5.0, # Base model typically needs CFG
                generator=gen,
                output_type="pil",
            )

            if result is None:
                raise ValueError("Base pipeline returned None")
            
            if not hasattr(result, "images") or result.images is None or len(result.images) == 0:
                raise ValueError(f"Base pipeline returned invalid result: {result}")

            img = result.images[0]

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
    title="Z-Image-Turbo RTX6000 Async API", 
    service_cls=ZITService,
    results_dir=results_dir,
    results_vol=results_vol
)

@app.function(image=image, volumes={results_dir: results_vol})
@modal.asgi_app()
def fastapi_app():
    return web_app


web_app_base = create_fastapi_app(
    title="Z-Image Base RTX6000 Async API", 
    service_cls=ZITEnhancedService,
    results_dir=results_dir,
    results_vol=results_vol
)

@app.function(image=image, volumes={results_dir: results_vol})
@modal.asgi_app()
def base_fastapi_app():
    return web_app_base

