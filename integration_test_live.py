import random
import time
import requests
import os

# Default URLs from API_USAGE.md
TURBO_URL = "https://mariecoderinc--zit-rtx6000-stable-fastapi-app.modal.run"
BASE_URL = "https://mariecoderinc--zit-rtx6000-stable-base-fastapi-app.modal.run"

def run_generation_job(api_url: str, prompt: str, aspect_ratio: str, steps: int | None, output_filename: str):
    print(f"\n--- Starting Job: {output_filename} ---")
    print(f"Endpoint: {api_url}")
    print(f"Prompt: '{prompt}'")
    print(f"Aspect Ratio: {aspect_ratio}, Steps: {steps}")
    
    # 1. Submit Job
    payload = {
        "prompt": prompt,
        "aspect_ratio": aspect_ratio
    }
    if steps is not None:
        payload["steps"] = steps
        
    resp = requests.post(f"{api_url}/generate", json=payload)
    print(f"Submit Response: {resp.status_code} - {resp.json()}")
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    # 2. Poll for result
    print(f"Polling for job {job_id}...")
    max_attempts = 18 # 3 minutes at 10s intervals
    for i in range(max_attempts):
        resp = requests.get(f"{api_url}/result/{job_id}")
        
        if resp.headers.get("Content-Type") == "image/png":
            print(f"Success! Saved image to {output_filename}")
            with open(output_filename, "wb") as f:
                f.write(resp.content)
            return True
        
        status_data = resp.json()
        status = status_data.get("status")
        print(f"Attempt {i+1}: Status is {status}")
        
        if status == "failed":
            print(f"Job failed: {status_data.get('error')}")
            return False
            
        time.sleep(10)
        
    print("Timed out waiting for generation.")
    return False

def test_live_apis():
    # 1. Health Checks
    print("Checking Turbo health...")
    turbo_health = requests.get(f"{TURBO_URL}/health")
    print(f"Turbo Health: {turbo_health.status_code} - {turbo_health.json()}")
    assert turbo_health.status_code == 200

    print("Checking Base health...")
    base_health = requests.get(f"{BASE_URL}/health")
    print(f"Base Health: {base_health.status_code} - {base_health.json()}")
    assert base_health.status_code == 200

    # 2. Run test cases for different configurations and models
    test_cases = [
        {
            "api_url": TURBO_URL,
            "prompt": "Close up portrait of a cyberpunk girl with glowing neon hair, anime style",
            "aspect_ratio": "1:1",
            "steps": 8,
            "output_filename": "test_result_turbo_portrait.png"
        },
        {
            "api_url": TURBO_URL,
            "prompt": "Epic landscape of a futuristic city built into canyon walls, golden hour, wide shot",
            "aspect_ratio": "16:9",
            "steps": 8,
            "output_filename": "test_result_turbo_landscape.png"
        },
        {
            "api_url": BASE_URL,
            "prompt": "Watercolor painting of a magical forest with glowing butterflies and ancient trees",
            "aspect_ratio": "4:3",
            "steps": 28,
            "output_filename": "test_result_base_art.png"
        }
    ]

    for tc in test_cases:
        success = run_generation_job(
            api_url=tc["api_url"],
            prompt=tc["prompt"],
            aspect_ratio=tc["aspect_ratio"],
            steps=tc["steps"],
            output_filename=tc["output_filename"]
        )
        if not success:
            raise RuntimeError(f"Failed to generate {tc['output_filename']}")

if __name__ == "__main__":
    try:
        test_live_apis()
        print("\nAll integration test cases ran successfully!")
    except Exception as e:
        print(f"\nTest suite failed with error: {e}")
