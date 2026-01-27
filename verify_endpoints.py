import requests
import time
import os

ENDPOINTS = {
    "H100": "https://mariecoderinc--zit-h100-stable-fastapi-app.modal.run",
    "A10G": "https://mariecoderinc--zit-a10g-fastapi-app.modal.run"
}

def test_endpoint(name, base_url):
    print(f"\n--- Testing {name} Endpoint ---")
    generate_url = f"{base_url}/generate"
    payload = {
        "prompt": "A futuristic city with flying cars, neon lights, 8k resolution, detailed",
        "steps": 4, # Fast test
        "width": 1024,
        "height": 1024
    }
    
    try:
        print(f"Submitting job to {generate_url}...")
        resp = requests.post(generate_url, json=payload, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        job_id = data["job_id"]
        print(f"Job submitted: {job_id}")
    except Exception as e:
        print(f"❌ Submission failed: {e}")
        return

    # Poll
    poll_url = f"{base_url}/result/{job_id}"
    start_time = time.time()
    while time.time() - start_time < 300: # 5 min timeout
        try:
            r = requests.get(poll_url, timeout=10)
            if r.status_code == 200:
                if r.headers.get("content-type") == "image/png":
                    filename = f"verify_{name}_{job_id}.png"
                    with open(filename, "wb") as f:
                        f.write(r.content)
                    print(f"✅ Success! Image saved to {filename}")
                    return
                else:
                    status = r.json()
                    print(f"Status: {status.get('status')}...")
                    if status.get("status") == "failed":
                        print(f"❌ Job failed: {status.get('error')}")
                        return
            else:
                print(f"Polling error: {r.status_code}")
                
            time.sleep(5)
        except Exception as e:
            print(f"Polling exception: {e}")
            time.sleep(5)

    print("❌ Timeout waiting for result.")

if __name__ == "__main__":
    for name, url in ENDPOINTS.items():
        test_endpoint(name, url)
