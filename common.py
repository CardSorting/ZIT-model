# common.py - Shared logic for ZIT services
import os
import json
import time
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field
import modal

class GenerateRequest(BaseModel):
    prompt: str
    steps: int | None = Field(None, ge=1, le=50, description="Inference steps")
    width: int | None = Field(None, ge=64, le=2048)
    height: int | None = Field(None, ge=64, le=2048)
    aspect_ratio: str | None = None
    seed: int | None = None
    webhook_url: str | None = None
    negative_prompt: str | None = None

def get_responsive_negative_prompt(positive_prompt: str, user_negative_prompt: str | None = None) -> str:
    """
    Constructs a high-quality negative prompt based on the positive prompt's context.
    """
    # 1. Universal Negatives (Refined Priority - Technical Focus)
    # Priority: Text/Watermarks > Technical Artifacts > Major Deformities
    # Removed subjective terms: dull, lighting, low contrast, messy, amateur, etc.
    universal_negatives = "text, watermark, username, signature, lowres, bad anatomy, bad hands, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, jpeg artifacts, blurry, ugly, deformed, noisy, grainy, glitched, mutated, pixelated, unfocused, compression artifacts, bad aspect ratio"
    
    prompt_lower = positive_prompt.lower()
    style_negatives = []

    # 2. Subject Awareness (Phase 2 - Refined)
    # Human/Portrait triggers
    if any(x in prompt_lower for x in ["girl", "boy", "man", "woman", "person", "portrait", "face", "headshot", "people", "human"]):
        style_negatives.append("bad face, asymmetrical eyes, fused eyes, cross-eyed, bad teeth, bad mouth, mutated hands, fusion, bad proportions")

    # Landscape/Scenery triggers
    if any(x in prompt_lower for x in ["landscape", "scenery", "mountain", "city", "sky", "view", "outdoors", "nature", "forest", "sea", "ocean"]):
        style_negatives.append("blurry foreground, blurry background, unfocused, bokeh")

    # 3. Environmental & Atmospheric Logic (Phase 3 - Softened)
    # Dark/Night triggers
    if any(x in prompt_lower for x in ["night", "dark", "midnight", "evening", "dim", "shadows", "dusk", "noir"]):
        # Removed "sun" to allow sunsets/dusk sun; removed "bright" to allow neon/city lights
        style_negatives.append("overexposed, washed out, flat lighting, daylight")

    # Bright/Day triggers
    if any(x in prompt_lower for x in ["day", "sun", "sunny", "bright", "morning", "noon", "clear sky", "golden hour"]):
        # Removed "shadows" to allow depth; removed "dark" to allow contrast
        style_negatives.append("underexposed, pitch black, night, midnight")

    # Indoor triggers
    if any(x in prompt_lower for x in ["indoor", "room", "house", "apartment", "inside", "bedroom", "kitchen", "bathroom", "living room", "office"]):
        style_negatives.append("outdoor, landscape, grass, trees, sky, nature, exterior")

    # Outdoor triggers
    if any(x in prompt_lower for x in ["outdoor", "park", "forest", "street", "sky", "nature", "beach", "exterior"]):
        style_negatives.append("indoor, room, wall, ceiling, furniture, interior")

    # 4. Contextual Negatives (Style)
    # Anime/Illustration triggers
    if any(x in prompt_lower for x in ["anime", "manga", "illustration", "sketch", "drawing", "cartoon", "comic"]):
         style_negatives.append("photorealistic, realistic, 3d, render, photograph, real life, lowres, bad anatomy")

    # Photorealistic triggers
    if any(x in prompt_lower for x in ["photorealistic", "realistic", "photo", "raw", "8k", "dslr", "cinematic", "photography"]):
         style_negatives.append("anime, cartoon, graphic, text, painting, crayon, graphite, abstract, glitch, deformed, mutated, rendering, cgi, drawing")
         
    # 3D/Render triggers
    if any(x in prompt_lower for x in ["3d", "render", "cgi", "unreal", "blender", "octane"]):
        style_negatives.append("photo, sketch, painting, 2d, anime, flat, low poly, noisy, grainy")

    # Painting/Art triggers
    if any(x in prompt_lower for x in ["oil", "acrylic", "watercolor", "painting", "artstation", "canvas"]):
        style_negatives.append("photo, realistic, 3d, cgi, camera, glitch, deformed")

    # 5. Construct Final Prompt
    parts = []
    if user_negative_prompt:
        parts.append(user_negative_prompt)
    
    parts.append(universal_negatives)
    
    if style_negatives:
        parts.extend(style_negatives)

    return ", ".join(parts)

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

def create_fastapi_app(title: str, service_cls, results_dir: str, results_vol: modal.Volume):
    """
    Creates a FastAPI app wired to the specific service class and results volume.
    """
    web_app = FastAPI(
        title=title,
        description=f"Async Submit & Poll API for {title} (2026 Modernized)",
        version="2.11.0",
    )

    @web_app.get("/health")
    async def health():
        """Health check endpoint for load balancers."""
        return {
            "status": "healthy", 
            "service": title.lower().replace(" ", "-"),
            "env": "production-2026",
            "torch": "2.11.0"
        }

    @web_app.post("/generate")
    async def submit_job(request: GenerateRequest, response: Response):
        import uuid
        
        job_id = str(uuid.uuid4())
        width, height = get_dimensions(request.aspect_ratio, request.width, request.height)
        
        # Initialize status file
        init_status = {"status": "queued", "created_at": time.time()}
        status_path = os.path.join(results_dir, f"{job_id}.json")
        
        # We write status proactively so polling immediately returns 'queued'
        with open(status_path, "w") as f:
            json.dump(init_status, f)
        results_vol.commit() 

        # Spawn background task on GPU
        service_cls().generate.spawn(
            job_id=job_id,
            prompt=request.prompt,
            steps=request.steps,
            width=width,
            height=height,
            seed=request.seed,
            webhook_url=request.webhook_url,
            negative_prompt=request.negative_prompt
        )
        
        response.status_code = 202 # Accepted
        return {"job_id": job_id, "status": "queued"}

    @web_app.get("/result/{job_id}")
    async def get_result(job_id: str):
        """
        Polls for the result.
        """
        results_vol.reload()
        
        status_path = os.path.join(results_dir, f"{job_id}.json")
        if not os.path.exists(status_path):
            return Response(status_code=404, content=json.dumps({"error": "Job not found"}), media_type="application/json")
            
        try:
            with open(status_path, "r") as f:
                status_data = json.load(f)
        except Exception:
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
                
        return status_data

    return web_app
