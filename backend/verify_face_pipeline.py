"""Comprehensive verification script for face-aligned pipeline on live server."""
import json
import time
from pathlib import Path
import requests

def main():
    time.sleep(1)
    base_url = "http://127.0.0.1:5000"

    print("=== 1. HEALTH CHECK ===")
    r_health = requests.get(f"{base_url}/health")
    print("Health:", r_health.status_code, r_health.json())

    print("\n=== 2. TEST USER PHOTO (WhatsApp Image) ===")
    user_img = Path("backend/debug_uploads/20261123_234713_162262_WhatsApp Image 2026-11-23 at 10.37.40 PM.jpeg")
    with open(user_img, "rb") as f:
        r_user = requests.post(f"{base_url}/detect", files={"image": (user_img.name, f, "image/jpeg")})
    print("Status:", r_user.status_code)
    user_data = r_user.json()
    print("Result:", user_data.get("result"))
    print("Confidence:", user_data.get("confidence"))
    print("Real Prob:", user_data.get("real_probability"), "%")
    print("Fake Prob:", user_data.get("fake_probability"), "%")
    print("Debug info:", json.dumps(user_data.get("debug_info"), indent=2))

    print("\n=== 3. TEST REAL SAMPLES ===")
    real_samples = list(Path("backend/DF-DATASET/Cleaned/Real").glob("*.jpg"))[:5]
    for p in real_samples:
        with open(p, "rb") as f:
            r = requests.post(f"{base_url}/detect", files={"image": (p.name, f, "image/jpeg")})
            d = r.json()
            strat = d.get("debug_info", {}).get("crop_strategy")
            print(f"{p.name:18s} -> {d.get('result'):5s} | Real={d.get('real_probability'):6.2f}% | Fake={d.get('fake_probability'):6.2f}% | Strat={strat}")

    print("\n=== 4. TEST FAKE SAMPLES ===")
    fake_samples = list(Path("backend/DF-DATASET/Cleaned/Fake").glob("*.jpg"))[:5]
    for p in fake_samples:
        with open(p, "rb") as f:
            r = requests.post(f"{base_url}/detect", files={"image": (p.name, f, "image/jpeg")})
            d = r.json()
            strat = d.get("debug_info", {}).get("crop_strategy")
            print(f"{p.name:18s} -> {d.get('result'):5s} | Real={d.get('real_probability'):6.2f}% | Fake={d.get('fake_probability'):6.2f}% | Strat={strat}")

if __name__ == "__main__":
    main()
