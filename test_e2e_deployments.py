import unittest
import requests
import time

class TestZITDeployments(unittest.TestCase):
    H100_TURBO_URL = "https://mariecoderinc--zit-h100-stable-fastapi-app.modal.run"
    A10G_TURBO_URL = "https://mariecoderinc--zit-a10g-fastapi-app.modal.run"
    H100_BASE_URL  = "https://mariecoderinc--zit-h100-stable-base-fastapi-app.modal.run"

    def _wait_for_job(self, base_url, job_id, timeout=300):
        start_time = time.time()
        poll_url = f"{base_url}/result/{job_id}"
        
        while time.time() - start_time < timeout:
            response = requests.get(poll_url)
            
            # If completed, the endpoint returns the raw image
            if response.status_code == 200 and response.headers.get("content-type") == "image/png":
                return True, response.content
            
            # If not completed, it returns JSON status
            if response.status_code == 200:
                try:
                    data = response.json()
                    status = data.get("status")
                    if status == "failed":
                        return False, data.get("error", "Unknown error")
                except ValueError:
                    pass # Not JSON, might be a transient state or weird response
            elif response.status_code != 404: # 404 usually means job state not yet written to volume
                print(f"Unexpected status code: {response.status_code}")
            
            time.sleep(3)
            
        return False, "Timeout"

    def _run_e2e_test(self, base_url, payload, name):
        # 1. Health check
        print(f"\n[{name}] Running Health Check...")
        health_res = requests.get(f"{base_url}/health")
        self.assertEqual(health_res.status_code, 200, f"Health check failed for {name}")
        self.assertEqual(health_res.json().get("status"), "healthy")

        # 2. Submit Job
        print(f"[{name}] Submitting Job with prompt: '{payload['prompt']}'")
        gen_res = requests.post(f"{base_url}/generate", json=payload)
        self.assertEqual(gen_res.status_code, 202, f"Generation submission failed for {name}")
        
        job_id = gen_res.json().get("job_id")
        self.assertIsNotNone(job_id, "Job ID not returned")
        print(f"[{name}] Job ID: {job_id}")

        # 3. Poll for result
        print(f"[{name}] Polling for completion...")
        success, result = self._wait_for_job(base_url, job_id)
        
        self.assertTrue(success, f"Job failed for {name}: {result}")
        self.assertGreater(len(result), 0, "Returned image is empty")

        # Save the image to disk to visually verify later
        filename = f"test_artifact_{name}_{job_id}.png"
        with open(filename, "wb") as f:
            f.write(result)
        print(f"[{name}] ✅ Successfully generated and saved {filename}")

    def test_1_h100_turbo_endpoint(self):
        payload = {
            "prompt": "A majestic lion standing on a cliff, photorealistic, 8k resolution, highly detailed",
            "steps": 4,
            "width": 1024,
            "height": 1024,
            "seed": 42
        }
        self._run_e2e_test(self.H100_TURBO_URL, payload, "h100_turbo")

    def test_2_a10g_turbo_endpoint(self):
        payload = {
            "prompt": "A neon lit cyberpunk city street, raining, reflections, 8k resolution",
            "steps": 4,
            "width": 1024,
            "height": 1024,
            "seed": 1337
        }
        self._run_e2e_test(self.A10G_TURBO_URL, payload, "a10g_turbo")

    def test_3_h100_base_endpoint(self):
        # Base model requires more steps typically
        payload = {
            "prompt": "An oil painting of a cozy cottage in autumn woods, beautiful lighting",
            "steps": 20, 
            "width": 1024,
            "height": 1024,
            "seed": 999
        }
        self._run_e2e_test(self.H100_BASE_URL, payload, "h100_base")

if __name__ == "__main__":
    unittest.main(verbosity=2)
