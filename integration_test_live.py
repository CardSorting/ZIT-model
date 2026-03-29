import random
import time
import requests
import os

# Default URLs from API_USAGE.md
TURBO_URL = "https://mariecoderinc--zit-h100-stable-fastapi-app.modal.run"
BASE_URL = "https://mariecoderinc--zit-h100-stable-base-fastapi-app.modal.run"

# Allow override via environment variables
URL = os.getenv("API_URL", TURBO_URL)

def test_live_api():
    print(f"Testing Live API at: {URL}")
    
    # 1. Health Check
    print("Checking health...")
    resp = requests.get(f"{URL}/health")
    print(f"Health Response: {resp.status_code} - {resp.json()}")
    assert resp.status_code == 200

    # 2. Submit Job
    print("Submitting job...")
    payload = {
        "prompt": f"A cute robot holding a sign saying 'TEST-{random.randint(100, 999)}'",
        "steps": 9,
        "aspect_ratio": "1:1"
    }
    resp = requests.post(f"{URL}/generate", json=payload)
    print(f"Submit Response: {resp.status_code} - {resp.json()}")
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    # 3. Poll for result
    print(f"Polling for job {job_id}...")
    max_attempts = 12 # 2 minutes at 10s intervals
    for i in range(max_attempts):
        resp = requests.get(f"{URL}/result/{job_id}")
        
        if resp.headers.get("Content-Type") == "image/png":
            print("Success! Image received.")
            with open("test_result.png", "wb") as f:
                f.write(resp.content)
            print("Saved as test_result.png")
            return
        
        status_data = resp.json()
        status = status_data.get("status")
        print(f"Attempt {i+1}: Status is {status}")
        
        if status == "failed":
            print(f"Job failed: {status_data.get('error')}")
            break
            
        time.sleep(10)

    print("Timed out or failed.")

if __name__ == "__main__":
    try:
        test_live_api()
    except Exception as e:
        print(f"Test failed with error: {e}")
