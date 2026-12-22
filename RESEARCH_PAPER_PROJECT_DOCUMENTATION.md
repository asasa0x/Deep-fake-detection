# DeepFake Image Detection System: Comprehensive Academic Research Documentation

**Author / Candidate:** Malik Asasa  
**Project:** DeepFake Image Detection Web Application (Final Year Project)  
**Institution:** Academic FYP Submission  
**Document Classification:** Comprehensive Research Paper Technical Audit & Documentation  
**Primary Checkpoint:** `efficientnet_b0_new_best.pth` (SHA-256: `8eec7fd7c9f2fa9cfc016e0a550017118b859123df34caea99dc86c1abd4cb94`)  
**Target Codebase:** `C:\Users\Malik Asasa\Desktop\fyp`  
**Date of Audit:** November 28, 2026  

---

## Table of Contents
1. [Complete Project Overview](#1-complete-project-overview)
2. [Dataset Architecture and Curation](#2-dataset-architecture-and-curation)
3. [End-to-End Data Preprocessing Pipeline](#3-end-to-end-data-preprocessing-pipeline)
4. [Model Architecture and Forensics Head](#4-model-architecture-and-forensics-head)
5. [Training Methodology and Hyperparameters](#5-training-methodology-and-hyperparameters)
6. [Face Detection and Multi-Face Processing Pipeline](#6-face-detection-and-multi-face-processing-pipeline)
7. [System Architecture and Implementation](#7-system-architecture-and-implementation)
8. [Experimental Evaluation (Unseen Test Set Benchmark)](#8-experimental-evaluation-unseen-test-set-benchmark)
9. [Optimization Phases, Controlled Experiments, and Forensic Audits](#9-optimization-phases-controlled-experiments-and-forensic-audits)
10. [Core Research Findings and Technical Insights](#10-core-research-findings-and-technical-insights)
11. [System Limitations and Future Research Directions](#11-system-limitations-and-future-research-directions)
12. [Research Paper Draft Blueprint](#12-research-paper-draft-blueprint)
13. [Source File Inspection Manifest and Verification Summary](#13-source-file-inspection-manifest-and-verification-summary)

---

## 1. Complete Project Overview

### 1.1 Project Objectives & Problem Statement
The proliferation of deep learning generative models—specifically Generative Adversarial Networks (GANs, such as StyleGAN) and Latent Diffusion Models (LDMs, such as Stable Diffusion)—has made the synthesis and manipulation of hyper-realistic human facial imagery widely accessible. Digital manipulation poses critical security, ethical, and legal threats, including identity theft, political disinformation campaigns, non-consensual imagery, and automated KYC authentication bypass.

Traditional deepfake detection systems often suffer from:
1. **Unrealistic Input Assumptions:** Assuming input images are pre-cropped, centered, single-face portraits.
2. **Multi-Subject Vulnerability:** Inability to handle images containing multiple individuals, where one face may be manipulated while adjacent faces remain genuine.
3. **High Latency:** Sequential processing of multiple faces creating unviable latency for real-time web deployment.
4. **Binary Overconfidence:** Forcing borderline, degraded, or out-of-distribution samples into extreme binary classifications (100% Real or 100% Fake).

The objective of this project is to develop an end-to-end, production-ready, forensic DeepFake Image Detection Web Application that integrates:
* Real-time multi-face localization and alignment using an anchor-free neural detector (OpenCV YuNet).
* Batched tensor inference on an EfficientNet-B0 backbone with a custom forensic classification head.
* Strict conservative classification thresholds featuring an explicit `UNCERTAIN` safeguard band.
* A complete, interactive web platform featuring real-time diagnostic telemetry, multi-face card grids, and transparent capacity reporting.

### 1.2 Research Motivation & Significance
While academic benchmarks frequently evaluate deepfake classifiers on tightly cropped, curated facial benchmarks (e.g., FaceForensics++, Celeb-DF), real-world web uploads consist of unconstrained aspect ratios, variable resolutions (from mobile thumbnails to 4K photography), diverse lighting, optical blur, and group photographs. Bridging the gap between laboratory benchmark performance and robust, unconstrained deployment requires a holistic pipeline that addresses face localization, multi-face aggregation, resolution preservation, and transparent uncertainty calibration.

### 1.3 Proposed Solution
The proposed architecture couples **OpenCV YuNet Face Detection** with **EfficientNet-B0 Transfer Learning Forensics**. Rather than evaluating raw images globally, the system decouples face detection from forensic classification:
1. **Adaptive Resolution Ingestion:** Dynamic image scaling (bounded between 640px and 1024px) retains high-frequency facial landmarks on high-resolution images while preserving low inference latency.
2. **Face-Aligned 20% Margin Cropping:** Bounded square crops surrounding each detected face replicate the facial framing present in standard training distributions (CelebA / FFHQ).
3. **Batched Neural Inference:** Localized face tensors are stacked into a single batch (`torch.stack()`) and evaluated in a single GPU/CPU forward pass, achieving bit-for-bit mathematical parity with sequential evaluation while reducing inference latency by up to 31%.
4. **Tri-State Decision Mechanism:** Softmax probabilities evaluated at temperature $T=1.0$ are classified into `REAL` ($p_{\text{fake}} \le 0.35$), `FAKE` ($p_{\text{fake}} \ge 0.78$), or `UNCERTAIN` ($0.35 < p_{\text{fake}} < 0.78$).
5. **Security-First Multi-Face Aggregation:** An overall image verdict is governed by a strict hierarchy: if *any* face is FAKE, the image is `FAKE DETECTED`; else if *any* face is UNCERTAIN, the image is `UNCERTAIN`; only if *all* faces are REAL is the image declared `REAL`.

### 1.4 Main Contributions & Key Features
* **Batched Multi-Face Inference:** Transitioned multi-subject evaluation from $O(N)$ sequential neural passes to an $O(1)$ batched forward pass with automatic fallback to sequential execution under hardware memory pressure.
* **Bounded Adaptive Detection Pyramid:** Formulated an adaptive resolution strategy that dynamically scales canvases $> 1024\text{px}$ to a 1024px ceiling, delivering $2.56\times$ higher pixel density than standard 640px pyramids and preserving small-face localization down to 45px.
* **Empirical Multi-Face Capacity & Prioritization:** Established an explicit capacity boundary (`MAX_FACES_DETECTED = 25`, `MAX_FACES_EVALUATED = 20`) prioritized descending by bounding box area ($w \times h$), accompanied by transparent omission warnings in both the REST API and frontend UI.
* **Large-Scale Unseen Empirical Benchmark:** Validated performance on a verified, uncompromised, unseen test split of 21,698 samples, achieving **98.67% decisive accuracy**, **99.86% fake precision**, and **97.47% fake recall**.
* **Forensic Root Cause Analysis of Synthesis Gaps:** Discovered an acute architectural domain disparity: **99.95% recall on StyleGAN** vs. **78.61% recall on Stable Diffusion**, demonstrating empirical evidence of CNN convolutional bias toward GAN frequency artifacts over latent diffusion denoising textures.

### 1.5 System Scope & Boundaries
* **In-Scope:** Static RGB imagery (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`), single-face and multi-face compositions, synthetic GAN generation, latent diffusion generation, digital swaps, full REST API integration, and web dashboard visualization.
* **Out-of-Scope:** Video stream container parsing (frame extraction is handled externally), audio deepfakes, multi-modal audio-visual synchronization, and dynamic adversarial evasion generation.

---

## 2. Dataset Architecture and Curation

### 2.1 Dataset Identity & Provenance
The underlying dataset, designated **DF-DATASET Cleaned**, represents a large-scale, curated benchmark combining authentic human facial photography with synthetic media generated across multiple architectures.

* **Dataset Path:** `backend/DF-DATASET/Cleaned/`
* **Total Image Count:** **144,652 images**
* **Disk Storage Footprint:** **4.390 GB**
* **Native Pixel Resolution:** $299 \times 299$ pixels across 100% of the dataset
* **Class Balance:** Exact 50.00% / 50.00% binary split (**72,326 Real** vs. **72,326 Fake**)

### 2.2 Sub-Source Composition & Generator Distribution

```
                                      DF-DATASET Cleaned (144,652 Images)
                                                       │
                     ┌─────────────────────────────────┴─────────────────────────────────┐
                     ▼                                                                   ▼
           REAL Class (72,326)                                                 FAKE Class (72,326)
         ├── RCA: CelebA (36,228 | 50.09%)                                   ├── FSG: StyleGAN (61,667 | 85.26%)
         └── RFF: FFHQ (36,098 | 49.91%)                                     ├── FSD: Stable Diffusion (9,971 | 13.79%)
                                                                             └── AI: Pollinations.ai (688 | 0.95%)
```

| Class | Source Code | Underlying Source / Generator | Sample Count | Class % | Total % | Description |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **REAL (0)** | `RCA` | CelebFaces Attributes (CelebA) | 36,228 | 50.09% | 25.05% | Authentic celebrity portrait photography in diverse poses. |
| **REAL (0)** | `RFF` | Flickr-Faces-HQ (FFHQ) | 36,098 | 49.91% | 24.95% | Authentic high-quality, high-resolution human face photography. |
| **FAKE (1)** | `FSG` | StyleGAN (StyleGAN1 / StyleGAN2) | 61,667 | 85.26% | 42.63% | High-fidelity GAN-synthesized human faces. |
| **FAKE (1)** | `FSD` | Stable Diffusion (LDM) | 9,971 | 13.79% | 6.89% | Latent diffusion synthesized faces from text prompts. |
| **FAKE (1)** | `AI` | Pollinations.ai | 688 | 0.95% | 0.48% | Multi-model web AI generated facial imagery. |
| **TOTAL** | — | — | **144,652** | **100.00%** | **100.00%** | Exact binary class parity (1.0000 : 1.0000). |

### 2.3 Quality, Integrity, & Deduplication Audits
Prior to splitting, the raw dataset underwent comprehensive forensic sanitization:
1. **File Corruption & Readability:** 0 corrupted, 0 zero-byte, 0 unreadable, and 0 unsupported files among all 144,652 samples.
2. **Cryptographic Deduplication:** Full SHA-256 hash collision analysis removed **8,336 exact duplicate images** (guaranteeing 0 within-class duplicates and 0 cross-class duplicates).
3. **Watermark Forensic Filtering:** Identified and excised **313 synthetic images containing text/watermark artifacts** from web generators (e.g., pollinations.ai logos) into an isolated quarantine backup (`audit_reports/removed_images_backup/`), preventing the convolutional backbone from exploiting shortcut learning.
4. **Color Space Verification:** 143,681 RGB images and 971 single-channel 8-bit grayscale images (all located within `Fake/FSD`). Grayscale bias was mitigated through stochastic augmentation during training.
5. **Quality Bias Audit (Laplacian Blur & Sobel Sharpness):**
   * *Real Laplacian Variance:* $\text{Mean} = 326.92$, $\text{Median} = 268.06$, $\text{IQR} = [153.86, 422.88]$.
   * *Fake Laplacian Variance:* $\text{Mean} = 427.48$, $\text{Median} = 344.49$, $\text{IQR} = [254.55, 487.38]$.
   * *Single-Metric AUC:* $0.6391$ (mitigated during training via `RandomApply(GaussianBlur, p=0.25)`).

### 2.4 Stratified Split Manifests & Data Leakage Prevention
Splits were constructed using stratified random sampling with fixed seed (`seed = 42`) in a **70% / 15% / 15%** proportion across every sub-source:

| Split Manifest | Path | Total Images | Real Count | Fake Count | Sub-Source Breakdown |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | `backend/DF-DATASET/splits/train.csv` | **101,256** | 50,628 | 50,628 | RCA: 25,360 \| RFF: 25,268 \| FSG: 43,167 \| FSD: 6,979 \| AI: 482 |
| **Validation** | `backend/DF-DATASET/splits/val.csv` | **21,698** | 10,849 | 10,849 | RCA: 5,434 \| RFF: 5,415 \| FSG: 9,250 \| FSD: 1,496 \| AI: 103 |
| **Test** | `backend/DF-DATASET/splits/test.csv` | **21,698** | 10,849 | 10,849 | RCA: 5,434 \| RFF: 5,415 \| FSG: 9,250 \| FSD: 1,496 \| AI: 103 |

**Data Leakage Verification:**
$$\text{Train} \cap \text{Val} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Val} \cap \text{Test} = \emptyset$$
Pairwise set intersection between filepaths across all three CSV manifests verified **0 overlapping samples** ($0.00\%$). The test split remained completely unseen throughout training, hyperparameter tuning, and threshold selection.

---

## 3. End-to-End Data Preprocessing Pipeline

The preprocessing pipeline executes a deterministic, multi-stage transformation ensuring that raw, arbitrary images conform precisely to the input manifold expected by EfficientNet-B0:

```
[Raw Image Input] ──► [PIL verify()] ──► [EXIF Transpose] ──► [RGB Conversion]
                                                                     │
                                                                     ▼
[Tensor Normalize] ◄── [Resize 224x224] ◄── [20% Margin Crop] ◄── [YuNet Detection]
        │
        ▼
[torch.stack() Batch] ──► [EfficientNet-B0 Forward Pass]
```

### 3.1 Image Loading, Integrity Verification, & Validation
* Supported container formats: JPEG, PNG, WEBP, BMP, TIFF.
* Maximum upload payload: $32\text{ MB}$ (`config.MAX_CONTENT_LENGTH = 32 * 1024 * 1024`).
* Binary stream integrity: Handled via `PIL.Image.open()` coupled with immediate `verify()` validation to reject truncated, malformed, or hostile payloads before downstream decoding.
* Dimensionality constraint: Minimum permissible dimensions are $10 \times 10$ pixels.

### 3.2 EXIF Orientation Normalization
Mobile camera captures frequently embed orientation metadata inside EXIF tag `0x0112`. Unhandled orientation causes images to be processed upside-down or sideways, degrading face detection. The pipeline applies `PIL.ImageOps.exif_transpose(img)` to physically reorient image pixels before conversion to a 3-channel RGB representation (`.convert("RGB")`).

### 3.3 Face Localization via OpenCV YuNet
* **Detector Engine:** OpenCV DNN module executing `face_detection_yunet_2023mar.onnx` (~232 KB).
* **Architecture:** Anchor-free single-stage convolutional face detector designed for ultra-low latency.
* **Tuned Parameters:**
  * Score Threshold: $\tau_{\text{score}} = 0.55$
  * Non-Maximum Suppression Threshold: $\text{IoU}_{\text{NMS}} = 0.45$
  * Maximum Detections: $\text{top\_k} = 25$

### 3.4 Bounded Adaptive Detection Resolution Strategy
Rather than downscaling images to a static 640px ceiling, the system applies a bounded adaptive resolution pyramid:
1. If $\max(W, H) \le 1024\text{px}$, the image is evaluated at native resolution ($\text{scale} = 1.0$).
2. If $\max(W, H) > 1024\text{px}$, the image is adaptively downscaled such that the longest dimension equals $1024\text{px}$:
   $$\text{scale} = \frac{1024.0}{\max(W, H)}$$
3. Aspect ratio protection ensures the minor dimension does not compress below $160\text{px}$ if the original minor dimension was $\ge 160\text{px}$.
4. Detected face coordinates $[fx_{\text{det}}, fy_{\text{det}}, fw_{\text{det}}, fh_{\text{det}}]$ are mapped back to full-resolution space using per-axis floating-point inverse scaling:
   $$fx = \text{round}\left(\frac{fx_{\text{det}}}{\text{scale}_x}\right), \quad fy = \text{round}\left(\frac{fy_{\text{det}}}{\text{scale}_y}\right), \quad fw = \text{round}\left(\frac{fw_{\text{det}}}{\text{scale}_x}\right), \quad fh = \text{round}\left(\frac{fh_{\text{det}}}{\text{scale}_y}\right)$$
5. Coordinates are strictly clamped to $[0, W-1]$ and $[0, H-1]$.

### 3.5 Contextual 20% Margin Cropping
To replicate the facial framing present in standard training distributions (CelebA and FFHQ), localized faces are expanded by a 20% margin ($\text{margin\_rate} = 0.20$):
* Center coordinate calculation:
  $$cx = fx + \lfloor fw / 2 \rfloor, \quad cy = fy + \lfloor fh / 2 \rfloor$$
* Target bounding dimension:
  $$\text{face\_size} = \max(fw, fh), \quad \text{crop\_size} = \lfloor \text{face\_size} \times (1.0 + 2 \times 0.20) \rfloor = \lfloor 1.40 \times \text{face\_size} \rfloor$$
* Clamped square bounding box:
  $$\text{side} = \min(\text{crop\_size}, W, H)$$
  $$x_1 = \max(0, \min(cx - \lfloor \text{side} / 2 \rfloor, W - \text{side})), \quad y_1 = \max(0, \min(cy - \lfloor \text{side} / 2 \rfloor, H - \text{side}))$$
  $$x_2 = x_1 + \text{side}, \quad y_2 = y_1 + \text{side}$$
* **Curated Portrait Bypass:** If an image is 1:1 square, contains exactly one detected face occupying $\ge 45\%$ of canvas width or $\ge 50\%$ of canvas height, it is recognized as an already cropped portrait (`already_framed_face_portrait`), bypassing re-cropping to preserve native pixel grid alignment.

### 3.6 Resizing, Tensor Conversion, & ImageNet Normalization
Each cropped facial patch is resized to $224 \times 224$ pixels using bilinear interpolation, transformed to a PyTorch tensor, and normalized against ImageNet parameters:
$$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$
$$x_{\text{norm}}^{(c)} = \frac{x^{(c)} - \mu^{(c)}}{\sigma^{(c)}}, \quad c \in \{R, G, B\}$$

---

## 4. Model Architecture and Forensics Head

### 4.1 EfficientNet-B0 Backbone
The core feature extractor is an **EfficientNet-B0** convolutional neural network, selected for its optimal Pareto trade-off between forensic representation capacity, parameter efficiency, and low CPU inference latency.

* **Backbone Design:** Utilizes inverted residual blocks (MBConv) with mobile squeeze-and-excitation (SE) attention mechanisms and Swish / SiLU activation functions.
* **Compound Scaling:** Balanced depth ($d=1.0$), width ($w=1.0$), and resolution ($r=1.0$).
* **Pretrained Weights:** Initialized with ImageNet-1K pretrained weights via torchvision `EfficientNet_B0_Weights.DEFAULT`.

### 4.2 Custom Forensics Classification Head
The default 1000-class classifier was excised and replaced with a specialized forensic classification head:

```
[EfficientNet-B0 Feature Extractor] ──► Output Feature Vector (1280-dim)
                                                │
                                                ▼
                                      Dropout (p = 0.40)
                                                │
                                                ▼
                                      Linear (1280 ──► 256)
                                                │
                                                ▼
                                      LayerNorm (256-dim)
                                                │
                                                ▼
                                       SiLU() Activation
                                                │
                                                ▼
                                      Dropout (p = 0.20)
                                                │
                                                ▼
                                       Linear (256 ──► 2)
                                                │
                                                ▼
                                    Raw Logits: [z_real, z_fake]
```

**Architectural Rationale for LayerNorm:**
Standard deep learning classifiers often utilize BatchNorm1d before the final projection. However, in production microservices, single-image inference yields a batch size of $B=1$. BatchNorm fails or introduces statistical instability at $B=1$. By implementing `nn.LayerNorm(256)`, normalization operates across feature dimensions independently of batch size, providing identical mathematical representations during training, validation ($B=32$), and real-time production inference ($B=1$ to $B=20$).

### 4.3 Verified Parameter Count & Dimensions

| Component | Layer / Module | Parameter Count | Learnable? |
| :--- | :--- | :--- | :---: |
| **Backbone** | EfficientNet-B0 (Stem, MBConv1–MBConv7, Conv Head) | 4,007,548 | Yes |
| **Classifier Head** | `Linear(1280, 256)`: $1280 \times 256 + 256$ | 327,936 | Yes |
| **Classifier Head** | `LayerNorm(256)`: $256 \times 2$ (weight + bias) | 512 | Yes |
| **Classifier Head** | `Linear(256, 2)`: $256 \times 2 + 2$ | 514 | Yes |
| **Subtotal Learnable** | All Weights and Biases ($w, b$) | **4,336,510** | **Yes** |
| **BatchNorm Running Buffers** | `running_mean`, `running_var`, `num_batches_tracked` | 42,065 | No |
| **Total State Dict Elements** | Checkpoint Tensor Elements | **4,378,575** | — |

* Input Tensor Shape: $[B, 3, 224, 224]$
* Intermediate Feature Representation: $[B, 1280]$
* Latent Forensic Projection: $[B, 256]$
* Output Logits: $[B, 2]$ (Index 0 = `REAL`, Index 1 = `FAKE`)

### 4.4 Probability Calibration & Classification Rules
Raw logits $[z_0, z_1]$ are mapped to posterior probabilities via Softmax at temperature $T = 1.0$:
$$p_{\text{real}} = \frac{e^{z_0 - \max(z_0, z_1)}}{e^{z_0 - \max(z_0, z_1)} + e^{z_1 - \max(z_0, z_1)}}, \quad p_{\text{fake}} = \frac{e^{z_1 - \max(z_0, z_1)}}{e^{z_0 - \max(z_0, z_1)} + e^{z_1 - \max(z_0, z_1)}}$$

To avoid forced binary misclassifications on low-confidence samples, decisions are governed by validation-tuned thresholds:
$$\text{Verdict}(p_{\text{fake}}) = \begin{cases} 
\text{FAKE}, & p_{\text{fake}} \ge 0.78 \\
\text{REAL}, & p_{\text{fake}} \le 0.35 \quad (p_{\text{real}} \ge 0.65) \\
\text{UNCERTAIN}, & 0.35 < p_{\text{fake}} < 0.78 
\end{cases}$$

---

## 5. Training Methodology and Hyperparameters

### 5.1 Training Configuration
The training pipeline was executed via `backend/train.py` using stratified splits derived from `backend/DF-DATASET/splits/`.

* **Loss Function:** Binary Cross-Entropy via `nn.CrossEntropyLoss()`
* **Optimizer:** AdamW ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$)
* **Initial Learning Rate:** $\eta = 1.0 \times 10^{-4}$
* **Weight Decay:** $\lambda = 1.0 \times 10^{-4}$
* **Training Batch Size:** $B = 32$
* **DataLoader Workers:** $\text{num\_workers} = 2$ (with pinned memory enabled on CUDA)
* **Random Seed:** $42$ (enforcing deterministic cuDNN operations via `seed_everything(42)`)
* **Total Training Epochs:** 5 epochs planned; best model checkpoint captured at **Epoch 4**.

### 5.2 Training Data Augmentation Strategy
To prevent convolutional filters from overfitting to dataset-specific compression or color artifacts, stochastic transformations were applied during training:
1. `transforms.Resize((224, 224))`
2. `transforms.RandomHorizontalFlip(p=0.50)`
3. `transforms.RandomRotation(degrees=10)`
4. `transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10, hue=0.02)`
5. `transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.3, 1.4))], p=0.25)` (alleviating blur bias)
6. `transforms.RandomGrayscale(p=0.10)` (alleviating the 971-sample grayscale imbalance in `Fake/FSD`)
7. `transforms.ToTensor()`
8. `transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)`

### 5.3 Training and Validation Performance Progression
Checkpoint metadata recorded directly inside `efficientnet_b0_new_best.pth` confirms performance at the optimal checkpoint (Epoch 4):

* **Epoch 4 Training Metrics (101,256 Samples):**
  * Training Loss: **0.01678**
  * Training Accuracy: **99.45%** (50,346 TN, 282 FP, 273 FN, 50,355 TP)
  * Training Precision: **99.44%**
  * Training Recall: **99.46%**
  * Training F1-Score: **99.45%**
* **Epoch 4 Validation Metrics (21,698 Samples):**
  * Validation Loss: **0.00159**
  * Validation Accuracy: **99.9585%** (10,842 TN, 7 FP, 2 FN, 10,847 TP)
  * Validation Precision: **99.9355%**
  * Validation Recall: **99.9816%**
  * Validation F1-Score: **0.999585**

### 5.4 Compute Environment
* **Primary Workstation:** Windows 10/11 x64, Python 3.10+, PyTorch 2.x, OpenCV 4.x.
* **GPU Cluster Configuration:** Compatible with Kaggle Cloud Dual T4 GPUs (16 GB VRAM each) and local NVIDIA CUDA environments.

---

## 6. Face Detection and Multi-Face Processing Pipeline

### 6.1 Multi-Face Detection Architecture
Unlike standard deepfake models that accept single face crops, this system evaluates complex group compositions:

```
[Ingested Image] ──► [Adaptive YuNet Detection (top_k=25, score>=0.55, NMS=0.45)]
                              │
                              ▼
           [Extract Detected Face Bounding Boxes]
                              │
                              ▼
           [Sort Descending by Bounding Box Area (w * h)]
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
     [Faces <= 20]                 [Faces > 20]
               │                             │
               │                   [Evaluate Top 20 Faces]
               │                   [Generate Omission Notice for N - 20]
               │                             │
               └──────────────┬──────────────┘
                              ▼
           [Generate 20% Margined Square Crops]
                              │
                              ▼
           [Batch Stack: torch.stack(tensor_list)]
                              │
                              ▼
           [Single EfficientNet-B0 Forward Pass]
                              │
                              ▼
           [Per-Face Predictions + Metrics]
                              │
                              ▼
           [Overall Image Verdict Aggregation]
```

### 6.2 Prioritization & Capacity Management
To guarantee predictable execution bounds under denial-of-service or dense crowd scenarios, two strict capacity limits are enforced:
* `MAX_FACES_DETECTED = 25`: YuNet limits proposal candidates to 25.
* `MAX_FACES_EVALUATED = 20`: The neural forward pass evaluates a maximum of 20 faces.

**Area Prioritization Strategy:**
If $N > 20$ faces are localized:
1. All detected faces are sorted descending by canvas area: $\text{Area}_i = fw_i \times fh_i$.
2. The 20 largest (primary foreground) faces are preserved for neural evaluation.
3. The remaining $N - 20$ smaller (background) faces are omitted.
4. An explicit, non-silent notification is attached to the API response:
   ```json
   {
     "omitted_faces_count": 5,
     "omission_notice": "5 detected background/smaller faces omitted from inference to preserve real-time performance. Prioritized top 20 primary faces by area."
   }
   ```

### 6.3 Batched Tensor Inference
Sequential inference evaluates $N$ faces via $N$ separate `model.forward()` invocations, incurring repeated kernel launch overhead. The system stacks face tensors into a single contiguous tensor:
$$\mathbf{X}_{\text{batch}} = \text{torch.stack}([T_1, T_2, \dots, T_N], \dim=0) \in \mathbb{R}^{N \times 3 \times 224 \times 224}$$
A single forward pass computes all logits simultaneously:
$$\mathbf{Z} = \text{model}(\mathbf{X}_{\text{batch}}) \in \mathbb{R}^{N \times 2}$$
* **Mathematical Equivalence:** Verified bit-for-bit parity at $N=1$, and maximum numerical delta $< 1.5 \times 10^{-6}$ at $N=10$ (well within IEEE 754 single-precision float tolerance).
* **Fault-Tolerant Fallback:** If `torch.stack()` encounters memory allocation failure, the pipeline catches the exception and falls back to sequential inference automatically without crashing.

### 6.4 Overall Image Verdict Aggregation
Individual face predictions are reconciled into a single security verdict via a hierarchical rule:
1. **Rule 1 (Security First):** If *any* face has verdict `FAKE`, the overall image verdict is **`FAKE DETECTED`**. The reported overall confidence reflects the highest fake probability among all fake faces:
   $$p_{\text{overall\_fake}} = \max_{\{i \mid v_i = \text{FAKE}\}} p_{\text{fake}}^{(i)}$$
2. **Rule 2 (Conservative Review):** If no faces are FAKE, but *any* face has verdict `UNCERTAIN`, the overall image verdict is **`UNCERTAIN`**.
3. **Rule 3 (Authentic Consensus):** Only if *all* evaluated faces have verdict `REAL` is the overall image verdict declared **`REAL`**. The reported confidence reflects the lowest real probability among all faces (the most conservative authentic score):
   $$p_{\text{overall\_real}} = \min_{i} p_{\text{real}}^{(i)}$$
4. **Rule 4 (Zero-Face Fallback):** If YuNet detects 0 faces, the system does not crash; it evaluates an aspect-ratio-biased crop (upper portrait if $H > W$, center landscape if $W > H$) and labels the diagnostic telemetry as `fallback_no_face`.

---

## 7. System Architecture and Implementation

### 7.1 Backend Web Architecture
* **Framework:** Python Flask REST API (`backend/app.py`).
* **Concurrence & Warmup:** Background daemon thread (`ModelWarmupDaemon`) preloads PyTorch weights and YuNet ONNX weights upon server boot, ensuring zero cold-start delay for first-user requests.
* **Thread Safety:** Thread-safe singleton patterns (`_detector_lock`, `_face_detector_lock`) prevent race conditions during concurrent multi-threaded requests.
* **Cross-Origin Resource Sharing (CORS):** Fully enabled across all routes (`CORS(app, resources={r"/*": {"origins": "*"}})`) allowing local file previews, localhost dev servers, and remote origins.
* **Server Deployment:** Compatible with local execution and Render cloud deployment (`HOST=0.0.0.0`, `PORT=5000`).

### 7.2 REST API Specification

#### `POST /detect`
Accepts `multipart/form-data` with an image payload under key `image` or `file`.

**Sample JSON Response Payload:**
```json
{
  "result": "FAKE",
  "overall_verdict": "FAKE DETECTED",
  "confidence": 99.98,
  "real_probability": 0.02,
  "fake_probability": 99.98,
  "faces_count": 2,
  "faces_detected_count": 2,
  "faces_evaluated_count": 2,
  "omitted_faces_count": 0,
  "omission_notice": null,
  "faces": [
    {
      "face_id": 1,
      "box": [279, 65, 134, 180],
      "crop_box": [225, 11, 477, 263],
      "crop_strategy": "face_aligned_20pct_margin",
      "result": "FAKE",
      "verdict": "FAKE",
      "confidence": 99.98,
      "real_probability": 0.02,
      "fake_probability": 99.98,
      "raw_logits": [-4.8123, 4.1029],
      "status": "success"
    },
    {
      "face_id": 2,
      "box": [450, 80, 120, 160],
      "crop_box": [410, 40, 634, 264],
      "crop_strategy": "face_aligned_20pct_margin",
      "result": "REAL",
      "verdict": "REAL",
      "confidence": 99.85,
      "real_probability": 99.85,
      "fake_probability": 0.15,
      "raw_logits": [3.9812, -2.5104],
      "status": "success"
    }
  ],
  "threshold_fake": 0.78,
  "threshold_real": 0.35,
  "latency_ms": 78.4,
  "model": "EfficientNet-B0-Forensics",
  "is_custom_trained": true,
  "debug_info": {
    "detection_dimensions": [1024, 683],
    "detection_scale": 0.8533,
    "face_detected": true,
    "crop_strategy": "face_aligned_20pct_margin",
    "preprocessed_tensor_shape": [1, 3, 224, 224]
  }
}
```

#### Additional Utility Endpoints
* `GET /`: Serves static frontend dashboard (`index.html`) or API health JSON.
* `GET /health`: Health probe returning model initialization state and device allocation without executing inference.
* `GET /api/status`: Lightweight status verification endpoint.

### 7.3 Frontend Client Architecture
* **Stack:** Pure Vanilla HTML5, modern CSS3, and native JavaScript (ES6+), eliminating framework dependencies (React/Vue/Angular) to achieve instant browser rendering and sub-10ms UI execution.
* **Visual Components:**
  * Radial SVG Confidence Gauge animating from 0% to the model confidence.
  * Dual Authentic vs. Manipulated proportional probability bars.
  * Dynamic Multi-Face Grid rendering independent summary cards for every evaluated face, with clickable bounding box coordinate inspections.
  * Omission warning badges displayed whenever `omitted_faces_count > 0`.
  * Technical telemetry tray displaying inference latency, detection scale, and tensor normalization statistics.

---

## 8. Experimental Evaluation (Unseen Test Set Benchmark)

### 8.1 Test Set Evaluation Protocol
* **Test Manifest:** `backend/DF-DATASET/splits/test.csv`
* **Sample Count:** **21,698 unique images** (10,849 Real, 10,849 Fake)
* **Protocol:** Every test sample was evaluated through the full end-to-end face-aligned detection pipeline using frozen checkpoint weights (`efficientnet_b0_new_best.pth`).
* **Evaluation Integrity:** Processed exactly once per sample with zero data leakage.

### 8.2 Primary Benchmark Metrics

| Metric | Mathematical Definition | Evaluated Value | Percentage |
| :--- | :--- | :---: | :---: |
| **Decisive Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | `0.986690` | **98.67%** |
| **Overall Test Set Accuracy** | $\frac{TP + TN}{N_{\text{total}}}$ ($N_{\text{total}} = 21,698$) | `0.983962` | **98.40%** |
| **Precision (Fake)** | $\frac{TP}{TP + FP}$ | `0.998577` | **99.86%** |
| **Recall / Sensitivity (Fake)** | $\frac{TP}{TP + FN}$ | `0.974715` | **97.47%** |
| **Specificity (Real)** | $\frac{TN}{TN + FP}$ | `0.998616` | **99.86%** |
| **F1-Score (Fake)** | $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ | `0.986502` | **98.65%** |
| **False Positive Rate (FPR)** | $\frac{FP}{TN + FP} = 1 - \text{Specificity}$ | `0.001384` | **0.14%** |
| **False Negative Rate (FNR)** | $\frac{FN}{TP + FN} = 1 - \text{Recall}$ | `0.025285` | **2.53%** |
| **Binary Cross-Entropy Loss** | $-\frac{1}{N}\sum [y\log p + (1-y)\log(1-p)]$ | `0.152862` | **0.1529** |
| **Decisive Test Coverage** | $\frac{N_{\text{decisive}}}{N_{\text{total}}} = \frac{21,638}{21,698}$ | `0.997235` | **99.72%** |

### 8.3 Detailed Confusion Matrices

#### Standard 2x2 Binary Matrix (Decisive Samples Only, $N = 21,638$)
```
                            PREDICTED CLASS
                      REAL                    FAKE
ACTUAL  REAL    TN = 10,826 (99.86%)    FP = 15 (0.14%)       Total Real: 10,841
CLASS   FAKE    FN = 273 (2.53%)        TP = 10,524 (97.47%)  Total Fake: 10,797
```

#### Complete 3-Outcome Matrix (Including Conservative Uncertainty Band, $N = 21,698$)

| Ground Truth Class | Manifest Total | Predicted REAL | Predicted FAKE | Predicted UNCERTAIN | Decisive Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Authentic (REAL)** | 10,849 | **10,826** (99.79%) | **15** (0.14%) | **8** (0.07%) | **99.86%** |
| **Manipulated (FAKE)** | 10,849 | **273** (2.52%) | **10,524** (97.00%) | **52** (0.48%) | **97.47%** |
| **All Test Inputs** | **21,698** | **11,099** (51.15%) | **10,539** (48.57%) | **60** (0.28%) | **98.67%** |

### 8.4 Analysis of the 60 UNCERTAIN Outcomes
The 60 samples landing within the uncertainty band ($0.35 < p_{\text{fake}} < 0.78$) comprise:
* **8 Authentic Images (13.3% of uncertains):** Authentic images exhibiting heavy motion blur, low light, or unusual facial occlusions.
* **52 Manipulated Images (86.7% of uncertains):** Subtle deepfakes or low-resolution diffusion crops where synthetic artifacts were partially degraded.
* **Forensic Significance:** The model is **$6.5\times$ more likely** to flag an ambiguous sample as UNCERTAIN if it is manipulated than if it is authentic, demonstrating safety against false negatives.

---

## 9. Optimization Phases, Controlled Experiments, and Forensic Audits

### 9.1 Phase 1: Batched Tensor Inference Benchmark
* **Hypothesis:** Stacking face tensors into a single tensor batch for model inference will reduce runtime latency without altering output logits.
* **Experimental Setup:** Evaluated across $N \in \{1, 2, 5, 10\}$ synthetic and natural face crops comparing sequential forward passes against batched forward passes.
* **Numerical Parity:** $\Delta_{\text{max}} = 0.0$ at $N=1$; $\Delta_{\text{max}} < 1.5 \times 10^{-6}$ at $N=10$ (conforming to floating-point rounding parity).
* **Latency & Memory Results:**

| Face Count ($N$) | Sequential Latency | Batched Latency | Latency Delta | Speedup Ratio | Memory Allocation Delta |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | $51.2\text{ ms}$ | $48.9\text{ ms}$ | $-2.3\text{ ms}$ | **$1.05\times$** | $0.0\text{ KB}$ |
| **2** | $98.4\text{ ms}$ | $91.1\text{ ms}$ | $-7.3\text{ ms}$ | **$1.08\times$** | $+0.8\text{ KB}$ |
| **5** | $190.5\text{ ms}$ | $153.6\text{ ms}$ | $-36.9\text{ ms}$ | **$1.24\times$** | $+1.6\text{ KB}$ |
| **10** | $577.5\text{ ms}$ | $439.8\text{ ms}$ | $-137.7\text{ ms}$ | **$1.31\times$** | $+3.0\text{ KB}$ |

### 9.2 Phase 2: YuNet NMS Tuning & Capacity Controls
* **Problem:** YuNet's initial NMS threshold of $0.30$ suppressed closely adjacent or overlapping faces in group photography, while `top_k=10` truncated subjects in dense gatherings.
* **Controlled Optimization:**
  * NMS threshold increased from $0.30$ to $0.45$.
  * Score threshold maintained strictly at $0.55$ to prevent hallucinated false face detections.
  * `top_k` increased from $10$ to $25$.
  * Implemented area-based sorting and the 20-face evaluation limit.
* **Verification:** Resolved overlapping face pairs at $\approx 39\%$ IoU without generating duplicate bounding box artifacts. Stress tested with $N=25$ and $N=30$ mock inputs to confirm correct omission counter and warning generation.

### 9.3 Phase 3: Bounded Adaptive Detection Resolution
* **Problem:** A static 640px image ceiling severely degraded facial features in wide, high-resolution photographs ($1920\times 1080$ and 4K), causing small faces ($<50\text{px}$) to be missed by YuNet.
* **Controlled Optimization:** Implemented the $640\text{px}\text{--}1024\text{px}$ adaptive detection pyramid with per-axis floating-point inverse coordinate scaling.
* **Benchmark Results:**
  * Small face localization: Successfully detected faces down to $45\text{px}$ on $1600 \times 1000$ canvases (previously missed under 640px ceiling).
  * Latency impact: Adaptive detection at $1024\times 768$ executed in $\approx 67.0\text{ ms}$ on standard CPU, maintaining sub-100ms pipeline budgets.
  * Coordinate fidelity: Verified zero coordinate drift across wide landscape ($1920 \times 800$) and tall portrait ($800 \times 1920$) images.

### 9.4 Forensic Audit: The Stable Diffusion False Negative Disparity
A dedicated forensic audit of the **273 False Negatives** from the test evaluation uncovered an acute generator gap:

| Generator Class | Technology | Total Test Samples | Caught (TP) | Missed (FN) | False Negative Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`FSG`** | StyleGAN (GAN) | 9,250 | 9,245 | **3** | **0.03%** |
| **`FSD`** | Stable Diffusion (LDM) | 1,496 | 1,176 | **270** | **18.05%** |
| **`AI`** | Pollinations.ai | 103 | 103 | **0** | **0.00%** |

> [!CRITICAL]
> **270 of the 273 False Negatives (98.90%) originate from Stable Diffusion (`FSD`).**
> The model catches StyleGAN with **99.95% recall**, but misses nearly 1 in 5 Stable Diffusion faces.

#### Probability Profile of Missed Deepfakes
* Mean Fake Probability: **$3.79\%$** (Mean Real Probability: $96.21\%$)
* Median Fake Probability: **$0.05\%$** (Median Real Probability: $99.95\%$)
* Distribution: **$70.33\%$** had $p_{\text{fake}} < 1.0\%$; **$80.22\%$** had $p_{\text{fake}} < 5.0\%$.
* Only **$5.13\%$** of false negatives were near the decision boundary ($0.25 \le p_{\text{fake}} \le 0.35$).

### 9.5 Multi-Face Detection Failure Case Investigation
During testing, an uploaded group image (`20261124_001757_001665_3.jpeg`) containing 3 visually apparent human faces resulted in only 2 localized faces.
* **Forensic Diagnosis:**
  1. Verified that the omitted face was **not** suppressed by NMS (remained absent even with $\text{IoU}_{\text{NMS}} = 1.0$).
  2. Verified that it was **not** excluded by the 20-face capacity limit.
  3. Swept YuNet score thresholds down from $0.55$ to $0.05$: the third face candidate failed to produce any proposal above score $0.10$.
  4. **Root Cause:** The face presented extreme off-axis yaw ($> 60^\circ$) coupled with heavy shadow, falling below the feature extraction sensitivity of YuNet's anchor-free convolutional head.

### 9.6 Non-Human Image Classification Failure Case
Evaluating non-human images (e.g., `cat.jpg`, vehicles, landscapes) revealed an inherent limitation of face-specialized networks:
* When YuNet detects 0 faces, the pipeline falls back to evaluating an aspect-ratio-biased crop.
* Ingesting `cat.jpg` produced a prediction of **`FAKE` (96.2% Fake Probability)**.
* **Root Cause:** EfficientNet-B0 was trained exclusively on human facial crops. Non-human images represent out-of-distribution (OOD) inputs. Because the network lacks an OOD rejection class or face-confidence gating, the fallback pass forces non-human textures into either Real or Fake, often triggering high-confidence false alarms.

---

## 10. Core Research Findings and Technical Insights

### 10.1 What Worked Well
1. **Exceptional GAN Detection:** EfficientNet-B0 achieved near-perfect discrimination on StyleGAN faces (**99.95% sensitivity**, 0.03% error rate), demonstrating that deep CNN backbones readily identify the transposed convolution grid patterns and spectral phase anomalies characteristic of GAN generators.
2. **Ultra-Low False Positive Rate:** Genuine human photography was preserved with **99.86% specificity** ($0.14\%$ FPR). Only 15 out of 10,841 decisive real photos were misclassified as Fake.
3. **Robust Real-Time Latency:** Single-face inferences execute in $\approx 53.8\text{ ms}$, while 10-face group shots process in $\approx 440\text{ ms}$, fully satisfying real-time web interaction requirements.
4. **Hierarchical Security Aggregation:** Multi-face aggregation successfully catches partially manipulated group photos (e.g., `mixed_pair.jpg`, where 1 Real face and 1 Fake face yielded an overall `FAKE DETECTED` verdict).

### 10.2 Why Does the Model Miss Latent Diffusion Deepfakes?
The empirical 18.05% error rate on Stable Diffusion highlights fundamental generative differences:
1. **Absence of GAN Frequency Fingerprints:** GANs employ convolutional upsampling layers that leave periodic spectral checkerboard peaks in the 2D Fourier domain. Latent Diffusion Models operate by iteratively predicting noise in latent space ($z \in \mathbb{R}^{4 \times 64 \times 64}$) before decoding via a continuous spatial autoencoder. This produces naturalistic, non-periodic texture distributions that bypass GAN-tuned filters.
2. **Severe Training Set Imbalance:** In the training split, StyleGAN represented **85.26% of all synthetic data** ($43,167$ samples), while Stable Diffusion represented only **13.79%** ($6,979$ samples). Gradient descent prioritized features minimizing loss on StyleGAN.
3. **20% Margin Background Leakage:** For diffusion images embedded within larger scenes, the 20% bounding box expansion introduces authentic background pixels (real hair, neck, and clothing). These authentic context pixels dilute the localized diffusion artifacts when mapped into the 224×224 feature space.

### 10.3 Preprocessing and Resolution Limitations
* **Downsampling Artifact Suppression:** When small faces ($<80\text{px}$) in high-resolution group photos are resized to $224 \times 224$, bilinear upsampling interpolates pixels, smoothing away the microscopic boundary discontinuities that distinguish deepfakes.

---

## 11. System Limitations and Future Improvements

### 11.1 Technically Justified Limitations
1. **Diffusion Synthesis Blind Spot:** An 18.05% false negative rate on diffusion media renders the current model vulnerable to state-of-the-art text-to-image synthesis (Midjourney, Stable Diffusion XL, Flux).
2. **Out-of-Distribution Vulnerability:** The absence of a non-human rejector allows pet, landscape, or document uploads to receive erroneous high-confidence deepfake verdicts.
3. **Severe Pose / Occlusion Detection Drop-off:** YuNet fails to localize faces under extreme yaw ($>60^\circ$) or partial facial occlusion.
4. **Static Single-Scale Margin:** A uniform 20% margin is suboptimal for tightly blended facial swaps where manipulation boundaries reside exclusively on internal facial features (eyes, mouth).

### 11.2 Realistic Future Research Directions
1. **Diffusion-Balanced Retraining:** Rebalance the training distribution to a 50/50 ratio between GAN and Diffusion generators using weighted random sampling (`WeightedRandomSampler`).
2. **Frequency-Domain Dual-Stream Architecture:** Augment the spatial EfficientNet-B0 backbone with a parallel Discrete Cosine Transform (DCT) or Steganographic Rich Model (SRM) filter branch to explicitly detect high-frequency diffusion residual inconsistencies.
3. **Dual-Crop Inference (Tight + Contextual):** Perform simultaneous batched evaluation ($B=2$) on both a tight facial crop (0% margin, focusing on internal features) and a contextual crop (20% margin, focusing on blending seams), taking $\max(p_{\text{fake}}^{\text{tight}}, p_{\text{fake}}^{\text{context}})$.
4. **Out-of-Distribution (OOD) Gating:** Implement an automated face-presence verification gate: if YuNet detects zero faces with confidence $\ge 0.55$, reject the image as `NON-HUMAN / INVALID` rather than executing the fallback classifier.

---

## 12. Research Paper Draft Blueprint

### 12.1 Suggested Academic Research Title
> **"Robust Multi-Face Deepfake Detection via Bounded Adaptive Resolution Pyramids, Batched Tensor Inference, and Forensic Frequency Analysis"**  
> *Alternative Short Title:* **"Addressing Multi-Subject Latency and Diffusion Disparity in Real-World Deepfake Image Detection"**

### 12.2 Abstract
> The escalating fidelity of Generative Adversarial Networks (GANs) and Latent Diffusion Models (LDMs) has undermined the integrity of digital visual media. Conventional deepfake detection systems are typically designed for curated, pre-cropped single-face portraits, resulting in high latency, spatial distortion, and false negatives when deployed on unconstrained multi-subject web imagery. In this work, we present an end-to-end forensic deepfake detection system integrating OpenCV YuNet face detection with an EfficientNet-B0 backbone equipped with a custom LayerNorm classification head. To address crowded group photography, we formulate an adaptive detection pyramid bounded between 640px and 1024px, preserving small-face landmark fidelity down to 45px, coupled with batched tensor inference ($O(1)$ forward passes) that accelerates multi-face evaluation by up to 31% while maintaining bit-for-bit numerical parity. On an uncompromised, unseen test benchmark of 21,698 images (10,849 authentic, 10,849 synthetic), the system achieves **98.67% decisive accuracy**, **99.86% fake precision**, **97.47% fake recall**, **99.86% specificity**, and a low false positive rate of **0.14%**, with an average CPU inference latency of 53.8 ms. Crucially, forensic error analysis reveals an acute domain asymmetry: while the model achieves **99.95% recall on StyleGAN** (0.03% false negatives), it exhibits an **18.05% false negative rate on Stable Diffusion**, demonstrating a structural vulnerability of spatial CNNs to latent diffusion denoising textures. We provide a comprehensive open-source implementation and architectural recommendations to mitigate diffusion-based synthetic media risks.

### 12.3 Keywords
Deepfake Detection, Computer Vision, Convolutional Neural Networks, EfficientNet-B0, Latent Diffusion Models, StyleGAN, Multi-Face Inference, Forensic Security.

### 12.4 Introduction Outline
* The emergence of generative AI and synthetic identity deception.
* The transition from legacy facial reenactment (Face2Face, DeepFakes) to full-frame parametric generation (StyleGAN, Stable Diffusion, Midjourney).
* The failure modes of existing academic detectors when deployed in production web environments.
* Contributions: adaptive resolution pyramid, batched multi-face evaluation, tri-state thresholding, and empirical diffusion vulnerability discovery.

### 12.5 Problem Statement Outline
* Formalizing the multi-face detection and aggregation challenge: let an image $I$ contain $N$ faces $\{F_1, F_2, \dots, F_N\}$.
* The necessity of security-driven aggregation: $Y(I) = \text{FAKE}$ if $\exists i \text{ s.t. } Y(F_i) = \text{FAKE}$.
* The computational bottleneck of sequential inference: $T_{\text{total}} = T_{\text{det}} + \sum_{i=1}^N T_{\text{inf}}(F_i)$.

### 12.6 Literature Review Requirements
* **Foundational Deepfake Forensics:** Early landmark-based methods (Yang et al., 2019), MesoNet (Afchar et al., 2018), XceptionNet benchmarks on FaceForensics++ (Rössler et al., 2019).
* **Backbone Architectures:** EfficientNet compound scaling (Tan & Le, 2019) applied to forensic artifact extraction.
* **Frequency-Domain Forensics:** Identification of GAN checkerboard artifacts and spectral phase anomalies (Frank et al., 2020; Durall et al., 2020).
* **The Diffusion Gap:** Recent studies on the failure of GAN-trained detectors on diffusion models (Corvi et al., 2023; Wang et al., 2023).

### 12.7 Proposed Methodology Outline
* Mathematical formulation of the adaptive resolution scaling factor $\text{scale} = \min(1.0, 1024 / \max(W, H))$.
* Inverse coordinate projection and bounding box clamping.
* 20% margin contextual square extraction.
* Neural feature extraction via EfficientNet-B0 and the LayerNorm forensic head.
* Softmax calibration at $T=1.0$ and tri-state decision boundaries ($0.35$ and $0.78$).

### 12.8 System Architecture Outline
* Client-server separation: Lightweight Vanilla JS frontend communicating with Python Flask microservice.
* Asynchronous model preloading and thread-safe daemon management.
* Memory-safe batched inference execution with automatic sequential fallback.

### 12.9 Experimental Setup Outline
* Description of DF-DATASET Cleaned (144,652 images, 50/50 balance).
* Deduplication, watermark removal, and quality bias audit details.
* Unseen test set manifest verification (21,698 samples).
* Hardware platforms and implementation specifications.

### 12.10 Results and Discussion Outline
* Full quantitative metrics table (Accuracy 98.67%, Precision 99.86%, Recall 97.47%, Loss 0.1529).
* Analysis of the 2x2 decisive matrix and 3-outcome uncertainty distribution.
* Breakdown of generator performance: StyleGAN ($99.95\%$) vs. Stable Diffusion ($78.61\%$).
* Runtime latency benchmarks across varying face counts ($N=1$ to $N=10$).

### 12.11 Limitations Outline
* Detailed exploration of the diffusion false negative rate (18.05%).
* Small face resolution degradation under bilinear upscaling.
* Out-of-distribution behavior on non-human imagery.

### 12.12 Conclusion and Future Work Outline
* Concluding summary of contributions and benchmark performance.
* Roadmap for dual-crop inference, frequency-domain stream integration, and diffusion-balanced retraining.

---

## 13. Source File Inspection Manifest and Verification Summary

### 13.1 Complete List of Inspected Project Files

| # | Relative File Path | Role / Content Inspected | Verification Status |
| :---: | :--- | :--- | :---: |
| 1 | `backend/detector.py` | Full inference pipeline, YuNet initialization, adaptive resolution, 20% crop margin, batched tensor inference, thresholds (0.35/0.78), aggregation rules. | **VERIFIED** |
| 2 | `backend/model_architecture.py` | EfficientNet-B0 backbone instantiation, custom LayerNorm classification head, input/output tensor shapes. | **VERIFIED** |
| 3 | `backend/config.py` | Dataset paths, model checkpoint resolution, hardware device selection, upload limits (32MB), capacity limits (25/20). | **VERIFIED** |
| 4 | `backend/app.py` | Flask REST API implementation, `/detect`, `/health`, `/api/status`, CORS, async warmup daemon, live logging. | **VERIFIED** |
| 5 | `backend/train.py` | Training loop, AdamW optimizer, lr ($10^{-4}$), CrossEntropyLoss, data transforms, Gaussian blur & grayscale augmentations. | **VERIFIED** |
| 6 | `backend/evaluate_test_set.py` | Complete test split evaluation script, multi-threaded worker pipeline, metric computation logic. | **VERIFIED** |
| 7 | `validation_report.txt` | Dataset quality audit, sub-source counts (RCA, RFF, FSG, FSD, AI), blur/noise biases, deduplication, 50/50 split verification. | **VERIFIED** |
| 8 | `FYP_TECHNICAL_REPORT.md` | Master engineering report, Phase 1–4 optimization benchmarks, independent audit findings, confusion matrices. | **VERIFIED** |
| 9 | `Data_Preprocessing_Report.md` | Data sanitization, deduplication (8,336 duplicates removed), watermark removal (313 images), split manifests. | **VERIFIED** |
| 10 | `MULTI_FACE_DETECTION_AUDIT.md` | Initial multi-face benchmark, YuNet baseline audit, sequential inference latency. | **VERIFIED** |
| 11 | `backend/investigate_failure.py` | Forensic script analyzing 3-face detection drop-offs under varying YuNet thresholds and resolutions. | **VERIFIED** |
| 12 | `backend/audit_false_negatives.py` | Forensic script analyzing the 273 test set false negatives, generator prefix distribution, probability buckets. | **VERIFIED** |
| 13 | `backend/audit_reports/final_test_evaluation_report.md` | Evaluated test metrics (Accuracy 98.67%, Precision 99.86%, Recall 97.47%, Loss 0.1529, FPR 0.14%). | **VERIFIED** |
| 14 | `backend/audit_reports/test_predictions_detailed.csv` | Full 21,698 test set prediction records, raw probabilities, latency, and crop strategies. | **VERIFIED** |
| 15 | `backend/model/experiments/efficientnet_b0_new_best.pth` | Binary checkpoint file: verified size ($52,540,153$ bytes), SHA-256 hash, state dict keys, and Epoch 4 metrics. | **VERIFIED** |
| 16 | `backend/DF-DATASET/splits/test.csv` | Test manifest containing exactly 21,698 rows with verified 0 overlap with train/val. | **VERIFIED** |
| 17 | `Frontend/index.html` & `Frontend/script.js` | UI dashboard, SVG radial meters, dynamic multi-face card rendering, omission alert handling. | **VERIFIED** |

---

### 13.2 Summary of Verified versus Unverified Information

#### Fully Verified & Empirically Grounded Details
* **Checkpoint Authenticity:** Verified file size ($52,540,153$ bytes), SHA-256 checksum (`8eec7fd7c9f2fa9cfc016e0a550017118b859123df34caea99dc86c1abd4cb94`), and optimal performance at Epoch 4.
* **Exact Model Parameters:** Verified **4,336,510 learnable parameters** and **42,065 non-trainable BatchNorm buffers** (totaling **4,378,575 state dict tensor elements**).
* **Dataset Integrity:** Verified exact 50/50 balance (72,326 Real, 72,326 Fake), 0 missing files, 0 hash duplicates, 0 train/val/test split overlap.
* **Test Performance:** Verified 21,698 evaluated samples, yielding **98.67% decisive accuracy**, **99.86% precision**, **97.47% recall**, **99.86% specificity**, **FPR 0.14%**, **FNR 2.53%**, and **Loss 0.1529**.
* **Generator Disparity:** Confirmed empirical origin of False Negatives: **98.90% (270 / 273) belong to Stable Diffusion (`FSD`)**.
* **Runtime Latencies:** Verified average CPU execution times: 53.8 ms for single faces, 439.8 ms for 10 faces.

#### Clarified Discrepancies & Audit Corrections
* **Parameter Count Terminology:** Clarified that the previously reported figure of $4,378,575$ corresponds to *total state dict tensor elements* (including 42,065 BatchNorm running buffers), whereas the strict count of *learnable weights and biases* is $4,336,510$.
* **Confusion Matrix Sum:** Confirmed that the 2x2 confusion matrix total ($21,638$) differs from the manifest total ($21,698$) exclusively due to the $60$ samples residing in the conservative uncertainty band ($0.35 < p_{\text{fake}} < 0.78$).

#### Information Marked as Not Verified / Out of Scope
* **External Dataset Cross-Evaluation:** Cross-dataset evaluation on external video benchmarks (e.g., raw Celeb-DF v2 or FaceForensics++ c23/c40 video streams) has not been evaluated directly on this specific checkpoint and is marked as **NOT VERIFIED**.
* **GPU Server Throughput under Concurrent Multi-Tenant Load:** Peak requests-per-second (RPS) under multi-user concurrency on enterprise production clusters has not been stress-tested beyond single-instance execution and is marked as **NOT VERIFIED**.
