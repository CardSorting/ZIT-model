# https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32
# app.py — Modal + A10 only, Z-Image-Turbo (ZIT) uint4 SDNQ
import modal

app = modal.App("zit-only")

# Define a Modal Volume to store the model weights
vol = modal.Volume.from_name("zit-model-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch",
        "diffusers>=0.30.0",
        "transformers",
        "accelerate",
        "safetensors",
        "xformers",
        "sdnq",
        "Pillow",
        "huggingface_hub",
    )
)

GPU = "A10G"
MODEL_ID = "Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32"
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
    timeout=600,
    container_idle_timeout=300,  # keep warm a bit
)
class ZITService:
    def __enter__(self):
        import torch
        import os
        from diffusers import ZImagePipeline
        from sdnq.loader import apply_sdnq_options_to_model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Check if model exists in volume
        if not os.path.exists(os.path.join(MODEL_DIR, "model_index.json")):
            raise FileNotFoundError(f"Model not found at {MODEL_DIR}. Please run `modal run app.py::download_model` first.")

        print(f"Loading model from {MODEL_DIR}...")
        # Small, quantized ZIT (~3.5GB) model loaded from Volume
        self.pipe = ZImagePipeline.from_pretrained(
            MODEL_DIR,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            local_files_only=True,
        ).to(self.device)

        # Enable SDNQ quantized matmul for speed + lower memory pressure
        if hasattr(self.pipe, "transformer"):
            self.pipe.transformer = apply_sdnq_options_to_model(
                self.pipe.transformer,
                use_quantized_matmul=True,
            )

    @modal.method()
    def generate(
        self,
        prompt: str,
        steps: int = 8,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> bytes:
        """
        Returns PNG bytes.
        Notes:
          - ZIT is a distilled low-step model. 8–10 steps is the point.
          - Negative prompts / CFG are not used like SDXL; keep prompts clean.
        """
        import io
        import torch

        gen = torch.Generator(self.device)
        if seed is not None:
            gen.manual_seed(seed)

        img = self.pipe(
            prompt=prompt,
            num_inference_steps=steps,
            width=width,
            height=height,
            generator=gen,
        ).images[0]

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

# Simple CLI entrypoint (local) to test the remote call
@app.local_entrypoint()
def main(
    prompt: str = "neon ramen shop, rain reflections, cinematic lighting, 35mm photo",
    steps: int = 8,
    width: int = 1024,
    height: int = 1024,
    seed: int = 42,
    out: str = "zit.png",
):
    png_bytes = ZITService().generate.remote(
        prompt=prompt, steps=steps, width=width, height=height, seed=seed
    )
    with open(out, "wb") as f:
        f.write(png_bytes)
    print(f"wrote {out}")
