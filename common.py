# common.py - Shared logic for ZIT services
import os
import json
import time
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field
import modal

class GenerateRequest(BaseModel):
    prompt: str
    steps: int = Field(9, ge=1, le=50, description="Inference steps")
    width: int | None = Field(None, ge=64, le=2048)
    height: int | None = Field(None, ge=64, le=2048)
    aspect_ratio: str | None = None
    seed: int | None = None
    webhook_url: str | None = None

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
        description=f"Async Submit & Poll API for {title}",
        version="2.0.0",
    )

    @web_app.get("/health")
    async def health():
        """Health check endpoint for load balancers."""
        return {"status": "healthy", "service": title.lower().replace(" ", "-")}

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
        # results_vol.commit() 

        # Spawn background task on GPU
        service_cls().generate.spawn(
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
