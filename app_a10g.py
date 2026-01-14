# https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32
# app_a10g.py — Modal + A10G, Z-Image-Turbo (ZIT) uint4 SDNQ
import modal
from fastapi import FastAPI, Response
from pydantic import BaseModel
import gc

app = modal.App("zit-a10g")

# Define a Modal Volume to store the model weights (shared with H100 pipeline)
vol = modal.Volume.from_name("zit-model-vol", create_if_missing=True)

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
    )
    .pip_install("git+https://github.com/huggingface/diffusers.git")
)

GPU = "A10G"
MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
MODEL_DIR = "/model"

@app.function(
    image=image,
    volumes={MODEL_DIR: vol},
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
    vol.commit()  # Persist changes to the volume

@app.cls(
    image=image,
    gpu=GPU,
    volumes={MODEL_DIR: vol},  # Mount the volume
    timeout=1800,
    scaledown_window=300,
    enable_memory_snapshot=False,
    allow_concurrent_inputs=1, # Strict serialization
    max_inputs=50, # Recycle container every 50 requests to clear fragmentation
)
class ZITServiceA10G:
    @modal.enter()
    def setup(self):
        import torch
        import os
        from diffusers import DiffusionPipeline

        # Optimize for VRAM fragmentation (Critical for long-running A10G)
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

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
        self.pipe.enable_vae_slicing()
        self.pipe.enable_vae_tiling()
        
        # Enable xformers memory efficient attention (better than slicing for speed/mem balance)
        try:
            print("Enabling xformers memory efficient attention...")
            self.pipe.enable_xformers_memory_efficient_attention()
        except Exception as e:
            print(f"WARNING: Could not enable xformers: {e}. Falling back to attention slicing.")
            self.pipe.enable_attention_slicing("auto")
        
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

    @modal.method()
    def generate(
        self,
        prompt: str,
        steps: int = 9,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> bytes:
        """
        Returns PNG bytes.
        """
        import io
        import torch
        import sys
        
        # 1. Validate Max Resolution
        MAX_PIXELS = 1536 * 1536 # Approx 2.3MP
        if width * height > MAX_PIXELS:
            raise ValueError(f"Resolution {width}x{height} exceeds maximum allowed pixels.")

        # 2. Snap dimensions to multiples of 8 (prevent padding OOMs)
        width = (width // 8) * 8
        height = (height // 8) * 8

        # 3. Pre-Flight VRAM Safety Check
        # If we are dangerously low on memory before starting, don't even try.
        # Just die and let Modal spawn a fresh, clean container. This is "smoother" than half-generating.
        t_free, t_total = torch.cuda.mem_get_info()
        t_free_gb = t_free / (1024 ** 3)
        if t_free_gb < 4.0: # Conservative 4GB buffer
            print(f"PRE-FLIGHT CHECK FAILED: Only {t_free_gb:.2f}GB VRAM free. Restarting container for stability.")
            sys.exit(1)

        # 4. Aggressive GC before run
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        gen = torch.Generator(self.device)
        if seed is not None:
            gen.manual_seed(seed)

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
        except torch.cuda.OutOfMemoryError as e:
            print(f"CRITICAL: OOM detected. Restarting container... Error: {e}")
            sys.exit(1) # Suicide intent: Restart container
        except Exception as e:
            print(f"Generation failed: {e}")
            raise e
        finally:
            # 5. Cleanup regardless of success/failure
            if img is not None:
                pass 
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        if img is None:
             raise RuntimeError("Image generation failed silently.")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        
        # Free image memory explicitly
        del img
        
        return buf.getvalue()

# Simple CLI entrypoint (local) to test the remote call
@app.local_entrypoint()
def main(
    prompt: str = "neon ramen shop, rain reflections, cinematic lighting, 35mm photo",
    steps: int = 8,
    width: int = 1024,
    height: int = 1024,
    seed: int = 42,
    out: str = "zit-a10g.png",
):
    png_bytes = ZITServiceA10G().generate.remote(
        prompt=prompt, steps=steps, width=width, height=height, seed=seed
    )
    with open(out, "wb") as f:
        f.write(png_bytes)
    print(f"wrote {out}")


class GenerateRequest(BaseModel):
    prompt: str
    steps: int = 9
    width: int | None = None
    height: int | None = None
    aspect_ratio: str | None = None
    seed: int | None = None

web_app = FastAPI()

def get_dimensions(aspect_ratio: str | None, width: int | None, height: int | None) -> tuple[int, int]:
    # Default to 1024x1024 if nothing specified
    if not aspect_ratio and not width and not height:
        return 1024, 1024
        
    # If width/height explicit, use them (defaulting other to 1024 if missing)
    if width or height:
        return width or 1024, height or 1024

    # Map aspect ratios to optimal SDXL dimensions (~1MP)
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

@web_app.post("/generate")
def generate(request: GenerateRequest):
    width, height = get_dimensions(request.aspect_ratio, request.width, request.height)
    
    png_bytes = ZITServiceA10G().generate.remote(
        prompt=request.prompt,
        steps=request.steps,
        width=width,
        height=height,
        seed=request.seed
    )
    return Response(content=png_bytes, media_type="image/png")

@app.function(image=image)
@modal.asgi_app()
def fastapi_app():
    return web_app
