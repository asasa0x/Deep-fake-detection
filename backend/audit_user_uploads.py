import sys
from pathlib import Path
import json

base_dir = Path("backend")
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))

import detector

det = detector.get_detector()
uploads_dir = base_dir / "debug_uploads"

print("="*75)
print("AUDITING USER UPLOADED IMAGES IN backend/debug_uploads")
print("="*75)

results = []
for p in sorted(uploads_dir.iterdir()):
    if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
        # Skip files that start with latest_upload to avoid duplicates
        if p.name.startswith("latest_upload"):
            continue
        try:
            res = det.predict(p)
            dbg = res.get("debug_info", {})
            results.append({
                "filename": p.name,
                "result": res["result"],
                "confidence": res["confidence"],
                "fake_prob": res["fake_probability"],
                "real_prob": res["real_probability"],
                "faces_count": dbg.get("faces_count", 0),
                "crop_strategy": dbg.get("crop_strategy", "direct"),
                "faces": res.get("faces", [])
            })
            print(f"[{res['result']:<9}] {p.name[:45]:<45} | Fake: {res['fake_probability']:5.1f}% | Real: {res['real_probability']:5.1f}% | Faces: {dbg.get('faces_count', 0)}")
        except Exception as e:
            print(f"[ERROR] {p.name}: {e}")

# Summary of user uploads
print("\n"+"="*75)
print(f"Total uploads analyzed: {len(results)}")
real_count = sum(1 for r in results if r["result"] == "REAL")
fake_count = sum(1 for r in results if r["result"] == "FAKE")
unc_count = sum(1 for r in results if r["result"] == "UNCERTAIN")
print(f"Classified as REAL     : {real_count}")
print(f"Classified as FAKE     : {fake_count}")
print(f"Classified as UNCERTAIN: {unc_count}")

# Check any uploads with 'fake' in filename that were classified as REAL (User False Negatives!)
user_fn = [r for r in results if "fake" in r["filename"].lower() and r["result"] == "REAL"]
print(f"\nUser Uploads with 'fake' in filename classified as REAL (Potential False Negatives): {len(user_fn)}")
for u in user_fn:
    print(f"  -> File: {u['filename']}")
    print(f"     Result: {u['result']}, Fake Prob: {u['fake_prob']}%, Real Prob: {u['real_prob']}%")
    print(f"     Faces Count: {u['faces_count']}, Crop Strategy: {u['crop_strategy']}")
    if u['faces']:
        for i, fc in enumerate(u['faces']):
            print(f"       Face #{i+1}: Result={fc.get('result')}, FakeProb={fc.get('fake_probability')}%, Box={fc.get('box')}")
