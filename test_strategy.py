import requests
import time
import json
import sys

# Base Endpoint URL
BASE_URL = "https://mariecoderinc--zit-h100-stable-base-fastapi-app.modal.run"

def submit_job(prompt, steps=28):
    url = f"{BASE_URL}/generate"
    payload = {
        "prompt": prompt,
        "steps": steps
    }
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Error submitting job: {e}")
        return None

def poll_job(job_id, filename):
    url = f"{BASE_URL}/result/{job_id}"
    print(f"Polling job {job_id}...", end="", flush=True)
    
    while True:
        try:
            response = requests.get(url)
            if response.status_code == 200:
                # Check content type
                msg_type = response.headers.get("content-type", "")
                if "image" in msg_type:
                    print(f"\n[SUCCESS] Image received for {job_id}. Type: {msg_type}, Size: {len(response.content)} bytes")
                    with open(filename, "wb") as f:
                        f.write(response.content)
                    print(f"Image saved to {filename}")
                    return True
                else:
                    data = response.json()
                    status = data.get("status", "unknown")
                    if status == "failed":
                        print(f"\n[FAILED] Job {job_id} failed: {data.get('error')}")
                        return False
                    elif status == "completed":
                         # Should have returned image bytes if completed logic in endpoint is consistent with simple GET,
                         # but common.py returns bytes if status is completed.
                         # Let's handle the case where it returns JSON saying completed but no image (error case in logic)
                         if "error" in data:
                             print(f"\n[FAILED] Job {job_id} completed but error: {data.get('error')}")
                             return False
            # Still working
            print(".", end="", flush=True)
            time.sleep(2)
        except Exception as e:
            print(f"\nError polling job: {e}")
            return False

def main():
    test_cases = [
        "A cute anime girl in a sunny garden", # Triggers: Anime + Portrait + Outdoor + Day
        "Photorealistic cyberpunk city at night with neon lights", # Triggers: Photo + Landscape + Night
        "3d render of a modern isometric kitchen", # Triggers: 3D + Indoor
    ]

    for i, prompt in enumerate(test_cases):
        print(f"\n\n--- Test Case {i+1}: {prompt} ---")
        data = submit_job(prompt)
        if data and "job_id" in data:
            job_id = data["job_id"]
            print(f"Job ID: {job_id}")
            filename = f"result_test_{i+1}.png"
            poll_job(job_id, filename)
        else:
            print("Failed to submit job.")

if __name__ == "__main__":
    main()
