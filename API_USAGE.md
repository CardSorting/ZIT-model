# Z-Image-Turbo (ZIT) RTX6000 API Usage

Base URL: `https://mariecoderinc--zit-rtx6000-stable-fastapi-app.modal.run`

> [!NOTE]
> The ZIT infrastructure has been migrated to the **NVIDIA RTX Pro 6000** tier. Legacy A10G, H100, and A100 endpoints have been retired.

## Health Check
**Endpoint**: `GET /health`

Returns the service status.

**Example**:
```bash
curl https://mariecoderinc--zit-rtx6000-stable-fastapi-app.modal.run/health
```

**Response**:
```json
{"status": "healthy", "service": "z-image-turbo-rtx6000-async-api"}
```

---

## Submit Generation Job
**Endpoint**: `POST /generate`

Submits a new image generation job. The job is processed asynchronously on an RTX Pro 6000 GPU.

**Parameters (JSON body)**:
- `prompt` (string, required): The text prompt for generation.
- `steps` (integer, optional, default: 8): Number of inference steps (1-9 recommended for Turbo). Steps > 9 are capped.
- `width` (integer, optional): Image width (snapped to multiples of 8).
- `height` (integer, optional): Image height (snapped to multiples of 8).
- `aspect_ratio` (string, optional): Presets like "1:1", "16:9", "9:16", "4:3", "3:4", "21:9", "9:21". Overrides width/height.
- `seed` (integer, optional): Random seed.
- `webhook_url` (string, optional): URL for completion callback.
- `negative_prompt` (string, optional): Custom negative prompt.


**Example**:
```bash
curl -X POST https://mariecoderinc--zit-rtx6000-stable-fastapi-app.modal.run/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Cyberpunk city with neon lights",
    "steps": 8,
    "aspect_ratio": "16:9"
  }'
```

**Response**:
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued"
}
```

---

## Poll for Results
**Endpoint**: `GET /result/{job_id}`

Retrieves the status or the final image of a job.

- If **queued** or **generating**: Returns JSON status.
- If **completed**: Returns the raw PNG image bytes.
- If **failed**: Returns JSON error details.

**Example**:
```bash
curl https://mariecoderinc--zit-rtx6000-stable-fastapi-app.modal.run/result/550e8400-e29b-41d4-a716-446655440000 --output result.png
```

---

# Z-Image (Base) RTX6000 API Usage

Base URL: `https://mariecoderinc--zit-rtx6000-stable-base-fastapi-app.modal.run`

## Health Check
**Endpoint**: `GET /health`

**Example**:
```bash
curl https://mariecoderinc--zit-rtx6000-stable-base-fastapi-app.modal.run/health
```

**Response**:
```json
{"status": "healthy", "service": "z-image-base-rtx6000-async-api"}
```

## Submit Generation Job
**Endpoint**: `POST /generate`

Submits a new image generation job using the high-quality base model.

**Parameters (JSON body)**:
- Same as ZIT RTX6000, but `steps` defaults to **28** (recommended exactly 28).
- **IMPORTANT**: The base model is optimized for exactly 28 steps. Higher values are capped at 28.

**Example**:
```bash
curl -X POST https://mariecoderinc--zit-rtx6000-stable-base-fastapi-app.modal.run/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Hyper-realistic portrait of a cyborg, cinematic lighting",
    "steps": 28
  }'
```

## Poll for Results
**Endpoint**: `GET /result/{job_id}`

Same polling mechanism as ZIT RTX6000 API.
