"""
Phase 1: Batched Tensor Inference Verification & Benchmarking Script
DeepFake Image Detection FYP

Tests:
1. Exact numerical parity: Sequential vs. Batched forward passes for batches of N = [1, 2, 5, 10]
2. np.allclose with atol=1e-5
3. Maximum absolute difference between sequential and batched logits
4. Exact match of Softmax probabilities
5. Consistency of REAL / FAKE / UNCERTAIN verdict assignments
6. Latency measurements (mean ± std over runs)
7. Peak memory measurements via tracemalloc
"""

import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import DeepfakeDetector, get_detector, FAKE_THRESHOLD, REAL_THRESHOLD
import config

def generate_sample_crops(n_crops: int, base_image_path: Path = None):
    crops = []
    if base_image_path and base_image_path.exists():
        img = Image.open(base_image_path).convert("RGB")
        # Resize to standard face crop
        crop = img.resize((224, 224))
        for _ in range(n_crops):
            crops.append(crop.copy())
    else:
        # Generate synthetic realistic test crops with deterministic variation
        for i in range(n_crops):
            arr = np.full((224, 224, 3), (120 + i * 10) % 255, dtype=np.uint8)
            # Add facial-like patterns
            arr[60:120, 70:150] = (200 - i * 5) % 255
            crops.append(Image.fromarray(arr))
    return crops

def run_benchmarks():
    print("=" * 70)
    print("PHASE 1: BATCHED TENSOR INFERENCE BENCHMARK & NUMERICAL PARITY AUDIT")
    print("=" * 70)

    detector = DeepfakeDetector()
    model = detector.model
    device = detector.device
    transform = detector.transform
    model.eval()

    print(f"Device: {device}")
    print(f"Model Checkpoint: {detector.model_path}")
    print(f"Custom Trained: {detector.is_custom_trained}")
    print(f"Thresholds: FAKE >= {FAKE_THRESHOLD}, REAL <= {REAL_THRESHOLD}")

    # Check for test images
    sample_img_dir = Path("backend/test_data")
    sample_files = list(sample_img_dir.glob("*.jpg")) + list(sample_img_dir.glob("*.png")) if sample_img_dir.exists() else []
    base_img = sample_files[0] if sample_files else None

    batch_sizes = [1, 2, 5, 10]
    results = {}

    for n in batch_sizes:
        print(f"\n--- Testing Batch Size N = {n} ---")
        crops = generate_sample_crops(n, base_img)

        # 1. Prepare transformed tensors
        tensors = [transform(c) for c in crops]

        # 2. Sequential Inference
        tracemalloc.start()
        seq_start = time.perf_counter()
        seq_logits_list = []
        with torch.no_grad():
            for t in tensors:
                out = model(t.unsqueeze(0).to(device))
                seq_logits_list.append(out.cpu().numpy()[0])
        seq_time_ms = (time.perf_counter() - seq_start) * 1000.0
        seq_current, seq_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        seq_logits = np.array(seq_logits_list)

        # 3. Batched Inference
        tracemalloc.start()
        batch_start = time.perf_counter()
        batch_tensor = torch.stack(tensors, dim=0).to(device)
        with torch.no_grad():
            batch_out = model(batch_tensor)
            batch_logits = batch_out.cpu().numpy()
        batch_time_ms = (time.perf_counter() - batch_start) * 1000.0
        batch_current, batch_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 4. Parity Calculations
        is_close = np.allclose(seq_logits, batch_logits, atol=1e-5, rtol=1e-5)
        max_abs_diff = float(np.max(np.abs(seq_logits - batch_logits)))
        mean_abs_diff = float(np.mean(np.abs(seq_logits - batch_logits)))

        # 5. Probabilities and Classification Parity
        seq_probs = [detector.logits_to_probabilities(lg) for lg in seq_logits]
        batch_probs = [detector.logits_to_probabilities(lg) for lg in batch_logits]
        prob_max_diff = float(np.max(np.abs(np.array(seq_probs) - np.array(batch_probs))))

        seq_classes = [detector.classify_probabilities(p[0], p[1])["result"] for p in seq_probs]
        batch_classes = [detector.classify_probabilities(p[0], p[1])["result"] for p in batch_probs]
        classes_identical = (seq_classes == batch_classes)

        # 6. Timed Averaging (10 repetitions)
        reps = 10
        seq_times = []
        batch_times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            with torch.no_grad():
                for t in tensors:
                    _ = model(t.unsqueeze(0).to(device))
            seq_times.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(torch.stack(tensors, dim=0).to(device))
            batch_times.append((time.perf_counter() - t0) * 1000.0)

        mean_seq_ms = np.mean(seq_times)
        std_seq_ms = np.std(seq_times)
        mean_batch_ms = np.mean(batch_times)
        std_batch_ms = np.std(batch_times)
        speedup = mean_seq_ms / mean_batch_ms if mean_batch_ms > 0 else 1.0

        results[n] = {
            "allclose_1e-5": is_close,
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "prob_max_diff": prob_max_diff,
            "classes_match": classes_identical,
            "seq_classes": seq_classes,
            "batch_classes": batch_classes,
            "seq_mean_ms": mean_seq_ms,
            "seq_std_ms": std_seq_ms,
            "batch_mean_ms": mean_batch_ms,
            "batch_std_ms": std_batch_ms,
            "speedup": speedup,
            "seq_peak_ram_kb": seq_peak / 1024.0,
            "batch_peak_ram_kb": batch_peak / 1024.0,
        }

        print(f"  np.allclose(atol=1e-5): {is_close}")
        print(f"  Max Absolute Logit Diff: {max_abs_diff:.8e}")
        print(f"  Max Absolute Prob Diff:  {prob_max_diff:.8e}")
        print(f"  Classification Identical: {classes_identical} -> {batch_classes[:3]}{'...' if n > 3 else ''}")
        print(f"  Sequential Latency: {mean_seq_ms:.2f} ± {std_seq_ms:.2f} ms")
        print(f"  Batched Latency:    {mean_batch_ms:.2f} ± {std_batch_ms:.2f} ms")
        print(f"  Speedup:            {speedup:.2f}x")
        print(f"  Peak RAM (Seq):     {seq_peak / 1024.0:.1f} KB")
        print(f"  Peak RAM (Batch):   {batch_peak / 1024.0:.1f} KB")

    print("\n" + "=" * 70)
    print("ALL BATCH SIZES BENCHMARK COMPLETE")
    print("=" * 70)
    return results

if __name__ == "__main__":
    res = run_benchmarks()
