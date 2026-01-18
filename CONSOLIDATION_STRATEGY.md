# Multi-GPU Deployment Strategy: Shared Library Pattern

This project uses a **Shared Library Pattern** to manage multiple independent Modal deployments (`app.py`, `app_a10g.py`) while eliminating code duplication. 

## Architecture Overview

Instead of a single "Hub" app dispatching to workers, we have **two completely independent apps** that share common infrastructure code.

- **`common.py`**: The "Shared Library".
    - Defines the `GenerateRequest` payload structure.
    - Implements the `create_fastapi_app` factory function which generates the entire FastAPI interface (endpoints, validation, status file management).
- **`app.py`** (H100):
    - Independent Modal App (`zit-h100-stable`).
    - Imports `create_fastapi_app` from `common.py`.
    - Wires it to the H100 `ZITService` class.
- **`app_a10g.py`** (A10G):
    - Independent Modal App (`zit-a10g`).
    - Imports `create_fastapi_app` from `common.py`.
    - Wires it to the A10G `ZITServiceA10G` class.

## File Responsibilities

| File | Responsibility |
|------|----------------|
| **`common.py`** | **Logic Core**. Contains Pydantic models, helper utils, and the FastAPI route definitions. |
| **`app.py`** | **H100 Deployment**. Defines the H100-optimized class and infrastructure (Image, Volumes). |
| **`app_a10g.py`** | **A10G Deployment**. Defines the A10G-optimized class and infrastructure (Image, Volumes). |

## How to Add New Hardware

To add a new accelerator (e.g., `L4`):

1.  **Create `app_l4.py`**.
2.  **Define Infrastructure**: Copy the `app = modal.App(...)`, `image`, and `volume` definitions.
3.  **Define Service**: Create `class ZITServiceL4` with L4-specific optimizations.
4.  **Wire API**:
    ```python
    from common import create_fastapi_app
    web_app = create_fastapi_app("ZIT L4", ZITServiceL4, results_dir, results_vol)
    ```
5.  **Deploy**: `modal serve app_l4.py`.

## API Usage

Both apps expose the **identical API surface**, just hosted at different URLs.

### Submit Job

**Endpoint**: `POST /generate`

**Payload**:
```json
{
  "prompt": "A futuristic city with flying cars",
  "steps": 20,
  "width": 1024,
  "height": 1024
}
```

### Response
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued"
}
```
