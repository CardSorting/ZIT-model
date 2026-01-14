# ZIT-model API Documentation

This API provides access to the Z-Image-Turbo (ZIT) image generation model hosted on Modal. It is optimized for H100 GPUs using the `Tongyi-MAI/Z-Image-Turbo` base model and `torch.compile` for high performance.

## Service: `ZITService`

The main entry point is the `ZITService` class.

### Method: `generate`

Generates an image based on the provided prompt.

**Signature:**

```python
def generate(
    self,
    prompt: str,
    steps: int = 8,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
) -> bytes:
```

**Parameters:**

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `prompt` | `str` | *Required* | The text prompt to generate the image from. |
| `steps` | `int` | `9` | Number of inference steps. Recommended: 8-9. |
| `aspect_ratio` | `str` | `None` | Optional aspect ratio (e.g., "16:9", "1:1", "9:16"). Overrides width/height if set. |
| `width` | `int` | `1024` | Width of the generated image. Ignored if `aspect_ratio` is set. |
| `height` | `int` | `1024` | Height of the generated image. Ignored if `aspect_ratio` is set. |
| `seed` | `int \| None` | `None` | Random seed for reproducibility. |

**Supported Aspect Ratios:**
*   `1:1` (1024x1024)
*   `16:9` (1344x768)
*   `9:16` (768x1344)
*   `4:3` (1152x864)
*   `3:4` (864x1152)
*   `21:9` (1536x640)
*   `9:21` (640x1536)

**Returns:**

*   `bytes`: The generated image data in PNG format.

### Usage Example

To use this endpoint, you need the `modal` client installed (`pip install modal`).

```python
import modal

# Connect to the deployed function
f = modal.Function.lookup("zit-h100-stable", "ZITService.generate")

# Call the function remotely
png_bytes = f.remote(
    prompt="cyberpunk city street at night, neon lights, rain",
    steps=8,
    aspect_ratio="21:9"
)

# Save the result
with open("output.png", "wb") as f:
    f.write(png_bytes)
    print("Image saved to output.png")
```

## HTTP API

You can also use the deployed FastAPI endpoint directly via HTTP.

**Endpoint:** `https://mariecoderinc--zit-h100-stable-fastapi-app.modal.run/generate`  
**Method:** `POST`

**Request Body (JSON):**

```json
{
  "prompt": "your prompt here",
  "steps": 8,
  "aspect_ratio": "16:9",
  "seed": 42
}
```

**Curl Example:**

```bash
curl -X POST "https://mariecoderinc--zit-h100-stable-fastapi-app.modal.run/generate" \
     -H "Content-Type: application/json" \
     -d '{"prompt": "cinematic landscape", "aspect_ratio": "21:9"}' \
     --output generated_image.png
```


## Setup & Deployment

1.  **Download Weights**:
    Initialize the Modal Volume with the model weights:
    ```bash
    modal run app.py::download_model
    ```

2.  **Deploy**:
    Deploy the API to Modal:
    ```bash
    modal deploy app.py
    ```

3.  **H100 Optimization**:
    The service is specifically optimized for H100 Tensor Cores with TF32 enabled and utilizes `torch.compile` on the VAE for faster decoding. The first request will trigger compilation; subsequent requests are low-latency.

## A10G Optimization (Cost-Effective & Hardened)

For a lower-cost alternative, use the A10G-optimized pipeline defined in `app_a10g.py`. This pipeline prioritizes **stability** and **memory efficiency** on the 24GB VRAM A10G card.

*   **Endpoint**: `https://mariecoderinc--zit-a10g-fastapi-app.modal.run/generate`
*   **Service Name**: `zit-a10g`
*   **Deployment**:
    ```bash
    modal deploy app_a10g.py
    ```

**Hardening Features:**
1.  **Memory Fragmentation Prevention**: Sets `PYTORCH_ALLOC_CONF=max_split_size_mb:128` to reduce VRAM fragmentation.
2.  **Pre-Flight VRAM Check**: Proactively restarts the container if free VRAM is below **1.5 GB** before a request starts, ensuring no mid-generation crashes.
3.  **OOM "Suicide Switch"**: If an OOM occurs, the process exits immediately (`sys.exit(1)`), forcing Modal to provision a fresh, clean container for the next request.
4.  **Attention Slicing**: Uses `enable_attention_slicing("max")` for minimal peak memory usage.
5.  **Resolution Snapping**: Inputs are snapped to multiples of 8 to prevent padding overhead.
6.  **Deep Cleanup**: Utilizes `torch.cuda.ipc_collect()` for thorough memory reclamation between requests.

