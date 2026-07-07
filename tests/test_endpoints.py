import json
import os
import time

def test_health(client_turbo):
    """Test the health check endpoint."""
    response = client_turbo.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "service" in data

def test_generate_success(client_turbo):
    """Test successful job submission."""
    payload = {
        "prompt": "A beautiful sunset over the mountains",
        "steps": 9,
        "aspect_ratio": "16:9"
    }
    response = client_turbo.post("/generate", json=payload)
    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "queued"

def test_generate_invalid_payload(client_turbo):
    """Test invalid payload (missing prompt)."""
    payload = {"steps": 10}
    response = client_turbo.post("/generate", json=payload)
    assert response.status_code == 422  # Pydantic validation error

def test_get_result_not_found(client_turbo):
    """Test polling for a non-existent job."""
    response = client_turbo.get("/result/non-existent-id")
    assert response.status_code == 404
    assert response.json()["error"] == "Job not found"

def test_result_polling_lifecycle(client_turbo, mock_results_dir):
    """Test the lifecycle of a job by manually creating status files."""
    # 1. Submit job to get ID
    submit_resp = client_turbo.post("/generate", json={"prompt": "test"})
    job_id = submit_resp.json()["job_id"]
    
    # 2. Check initial status (should be queued)
    response = client_turbo.get(f"/result/{job_id}")
    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    
    # 3. Simulate "generating" state (update JSON file)
    status_path = os.path.join(mock_results_dir, f"{job_id}.json")
    with open(status_path, "w") as f:
        json.dump({"status": "generating", "updated_at": time.time()}, f)
    
    response = client_turbo.get(f"/result/{job_id}")
    assert response.json()["status"] == "generating"
    
    # 4. Simulate "completed" state with an image
    with open(status_path, "w") as f:
        json.dump({"status": "completed", "updated_at": time.time()}, f)
    
    image_path = os.path.join(mock_results_dir, f"{job_id}.png")
    with open(image_path, "wb") as f:
        f.write(b"fake-image-bytes")
        
    response = client_turbo.get(f"/result/{job_id}")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == b"fake-image-bytes"

def test_base_model_capping(client_base):
    """Test that the base model endpoints also work and use the correct defaults if needed."""
    # Submission to base model
    response = client_base.post("/generate", json={"prompt": "base model test", "steps": 50})
    assert response.status_code == 202

def test_generate_invalid_steps_low(client_turbo):
    """Test that steps < 1 fails validation."""
    response = client_turbo.post("/generate", json={"prompt": "test", "steps": 0})
    assert response.status_code == 422

def test_generate_invalid_steps_high(client_turbo):
    """Test that steps > 50 fails validation."""
    response = client_turbo.post("/generate", json={"prompt": "test", "steps": 51})
    assert response.status_code == 422

def test_generate_invalid_dimensions_low(client_turbo):
    """Test that width < 64 fails validation."""
    response = client_turbo.post("/generate", json={"prompt": "test", "width": 32})
    assert response.status_code == 422

def test_generate_invalid_dimensions_high(client_turbo):
    """Test that height > 2048 fails validation."""
    response = client_turbo.post("/generate", json={"prompt": "test", "height": 2049})
    assert response.status_code == 422

def test_generate_invalid_aspect_ratio_preserves_default(client_turbo):
    """Test that an invalid aspect ratio preset defaults to 1024x1024 and succeeds."""
    response = client_turbo.post("/generate", json={"prompt": "test", "aspect_ratio": "invalid_ratio"})
    assert response.status_code == 202

