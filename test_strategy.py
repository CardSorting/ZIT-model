import requests
import time
import json
import os
import argparse
from concurrent.futures import ThreadPoolExecutor

# Endpoints
ENDPOINTS = {
    "h100-turbo": "https://mariecoderinc--zit-h100-stable-fastapi-app.modal.run",
    "h100-base": "https://mariecoderinc--zit-h100-stable-base-fastapi-app.modal.run",
    "a10g-turbo": "https://mariecoderinc--zit-a10g-fastapi-app.modal.run"
}

# New Test Cases targeting different responsive negative prompt triggers
TEST_CASES = [
    {
        "name": "Portrait_Anime_Day",
        "prompt": "A beautiful anime girl with blue hair in a field of flowers, sunny day, high quality",
        "params": {"steps": 8, "aspect_ratio": "1:1"}
    },
    {
        "name": "Landscape_Cyberpunk_Night",
        "prompt": "Cinematic photorealistic cyberpunk city street at night, neon lights, rain, 8k dslr",
        "params": {"steps": 10, "aspect_ratio": "16:9"}
    },
    {
        "name": "Interior_3D_Kitchen",
        "prompt": "3d render of a luxury modern minimalist kitchen, morning light, isometric view, octane render",
        "params": {"steps": 9, "aspect_ratio": "4:3"}
    },
    {
        "name": "Portrait_Realistic_Dusk",
        "prompt": "Close up portrait of an old man with a beard, dramatic lighting at dusk, highly detailed, realistic skin texture",
        "params": {"steps": 8, "aspect_ratio": "3:4"}
    },
    {
        "name": "Landscape_Nature_Ocean",
        "prompt": "Oil painting of a stormy ocean with huge waves crashing against cliffs, dark moody sky, expressionist style",
        "params": {"steps": 9, "aspect_ratio": "21:9"}
    }
]

def submit_job(base_url, prompt, params):
    url = f"{base_url}/generate"
    payload = {"prompt": prompt, **params}
    try:
        response = requests.post(url, json=payload, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"  [ERROR] Submission failed: {e}")
        return None

def poll_job(base_url, job_id, save_path):
    url = f"{base_url}/result/{job_id}"
    start_time = time.time()
    
    while time.time() - start_time < 300:  # 5 minute timeout
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                if "image" in response.headers.get("content-type", ""):
                    with open(save_path, "wb") as f:
                        f.write(response.content)
                    return True, time.time() - start_time
                else:
                    data = response.json()
                    status = data.get("status")
                    if status == "failed":
                        return False, data.get("error", "Unknown error")
            elif response.status_code == 404:
                return False, "Job not found"
            
            time.sleep(2)
        except Exception as e:
            print(f"  [ERROR] Polling failed: {e}")
            return False, str(e)
            
    return False, "Timed out"

def run_test(target, test_case):
    base_url = ENDPOINTS.get(target)
    if not base_url:
        print(f"Invalid target: {target}")
        return
    
    name = test_case["name"]
    prompt = test_case["prompt"]
    params = test_case["params"]
    
    # Adjust steps for base model if needed (default is 28)
    if target == "h100-base":
        params["steps"] = 28

    print(f"\n[STARTING] {name} on {target}")
    print(f"  Prompt: {prompt}")
    
    data = submit_job(base_url, prompt, params)
    if not data or "job_id" not in data:
        print(f"  [FAILED] Could not get job_id")
        return

    job_id = data["job_id"]
    print(f"  Job ID: {job_id}")
    
    filename = f"test_{target}_{name}.png"
    success, result = poll_job(base_url, job_id, filename)
    
    if success:
        print(f"  [SUCCESS] {name} completed in {result:.1f}s. Saved to {filename}")
    else:
        print(f"  [FAILED] {name}: {result}")

def main():
    parser = argparse.ArgumentParser(description="Test ZIT Deployment")
    parser.add_argument("--target", choices=list(ENDPOINTS.keys()) + ["all"], default="h100-turbo", help="Target model/GPU")
    parser.add_argument("--concurrent", action="store_true", help="Run tests concurrently")
    args = parser.parse_args()

    targets = [args.target] if args.target != "all" else list(ENDPOINTS.keys())
    
    for target in targets:
        print(f"\n{'='*20} Testing {target} {'='*20}")
        if args.concurrent:
            with ThreadPoolExecutor(max_workers=3) as executor:
                for case in TEST_CASES:
                    executor.submit(run_test, target, case)
        else:
            for case in TEST_CASES:
                run_test(target, case)

if __name__ == "__main__":
    main()
