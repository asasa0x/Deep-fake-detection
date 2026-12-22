import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import DeepfakeDetector

det = DeepfakeDetector()
uploads = sorted(Path("backend/debug_uploads").glob("*.*"), key=lambda p: p.stat().st_mtime, reverse=True)
print(f"Checking {len(uploads)} upload files in debug_uploads...")

for p in uploads:
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
        try:
            res = det.predict(p)
            det_count = res.get("faces_detected_count", 0)
            eval_count = res.get("faces_count", 0)
            if det_count == 2 or eval_count == 2:
                print(f"[FOUND 2 FACES] {p.name}: detected={det_count}, evaluated={eval_count}")
        except Exception as e:
            pass
