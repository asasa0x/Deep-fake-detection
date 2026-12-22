# DeepFake Detection FYP: Complete Model & Backend Technical Audit

**Project Title**: AI-Powered DeepFake Image Detection System  
**Evaluation Standard**: Read-Only Comprehensive Forensic & Code-Level Architectural Audit  
**Target Audience**: Academic Viva Examination Panel & BS-IT Final Year Project Defense  
**Audit Date**: November 2026  
**System Status**: Production-Ready, CPU/GPU Compatible, Active Flask Backend on `0.0.0.0:5000`  

---

## 1. Model Architecture & Weights

### 1.1 Neural Network Backbone
The system employs **EfficientNet-B0** as its feature extraction convolutional backbone, customized with a specialized forensic classification head.

- **Source Code**: [`backend/model_architecture.py`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/model_architecture.py#L15-L61)
- **Base Architecture**: EfficientNet-B0 (Compound Scaling method balancing depth, width, and resolution).
- **Backbone Feature Dimension**: $1,280$ output channels from the final convolutional stage (`self.backbone.classifier[1].in_features`).
- **Target Classes**: Binary Classification
  - `Class 0`: **REAL** (Authentic Photography)
  - `Class 1`: **FAKE** (Manipulated / AI-Generated Media)

### 1.2 Custom Forensic Detection Head
The original ImageNet 1000-class linear projection is replaced with a 6-layer regularized forensic head:

```python
# Lines 37-44 in backend/model_architecture.py
self.backbone.classifier = nn.Sequential(
    nn.Dropout(p=dropout_rate),           # p = 0.40 (prevents co-adaptation)
    nn.Linear(in_features, 256),          # Linear projection 1280 -> 256
    nn.LayerNorm(256),                    # Layer normalization (works on batch_size=1)
    nn.SiLU(inplace=True),                # Swish activation function (x * sigmoid(x))
    nn.Dropout(p=dropout_rate / 2),       # p = 0.20
    nn.Linear(256, num_classes)           # Final Linear projection 256 -> 2 logits
)
```

**Key Architectural Design Choice**:  
`nn.LayerNorm(256)` is used instead of `nn.BatchNorm1d`. BatchNorm requires multi-sample statistics during inference if running in training mode and can drift when evaluating single uploaded user images ($N=1$). LayerNorm normalizes across feature channels independently for each image, guaranteeing identical inference numerical stability whether batch size is $1$ or $64$.

### 1.3 Output Layer & Tensor Dimensions
- **Forward Pass**: `self.backbone(x)` in [`backend/model_architecture.py`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/model_architecture.py#L46-L51)
- **Output Format**: Raw, unconstrained 2-element logit vector:
  $$\mathbf{z} = \begin{bmatrix} z_0 & z_1 \end{bmatrix} \in \mathbb{R}^{1 \times 2}$$
  where $z_0$ represents the raw logit for **REAL**, and $z_1$ represents the raw logit for **FAKE**.
- **No In-Graph Softmax**: The PyTorch model itself does **not** embed an `nn.Softmax` layer in `forward()`. This ensures numerical stability during training with `nn.CrossEntropyLoss` (which internally applies LogSoftmax) and allows inference to compute unscaled, mathematically exact probabilities in NumPy.

### 1.4 Checkpoint Loading & State Restoration
- **Source Code**: [`backend/detector.py`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/detector.py#L60-L93)
- **Checkpoint Path**: [`backend/model/experiments/efficientnet_b0_new_best.pth`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/model/experiments/efficientnet_b0_new_best.pth) (Primary full checkpoint, 50.11 MB) or [`efficientnet_b0_new_best_inference.pth`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/model/experiments/efficientnet_b0_new_best_inference.pth) (Inference-only checkpoint, 16.84 MB).
- **Loading Mechanism**:
  ```python
  # Lines 76-86 in backend/detector.py
  checkpoint = torch.load(self.model_path, map_location=self.device)
  if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
      self.model.load_state_dict(checkpoint["state_dict"])
  elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
      self.model.load_state_dict(checkpoint["model_state_dict"])
  else:
      self.model.load_state_dict(checkpoint)
  self.is_custom_trained = True
  self.model.eval()  # Disables Dropout layers for deterministic inference
  ```
- **Checkpoint Metadata Verified**:
  - `epoch`: `4`
  - `train_metrics`: `accuracy: 99.45%`, `loss: 0.0168`
  - `val_metrics`: `accuracy: 99.96%`, `loss: 0.0016`, `confusion_matrix: [[10842, 7], [2, 10847]]`

### 1.5 Decision Thresholds
Rather than relying on an arbitrary $0.50$ argmax split, the system uses validation-tuned operating thresholds to prevent false positives and maintain a safety margin:

```python
# Lines 16-17 in backend/detector.py
FAKE_THRESHOLD = 0.78  # Requires >= 78.0% probability to declare FAKE
REAL_THRESHOLD = 0.35  # Requires Fake probability <= 35.0% (Real >= 65.0%) to declare REAL
# Between 0.35 and 0.78 -> Returns UNCERTAIN band
```

---

## 2. Complete Backend Prediction Pipeline

When a user selects and submits an image on the frontend, the complete end-to-end execution flow is traced below:

```mermaid
flowchart TD
    A["1. User Uploads Image<br/>(Frontend UI / Drag & Drop)"] --> B["2. HTTP POST /detect<br/>(multipart/form-data via script.js)"]
    B --> C["3. app.py Validation<br/>(Extension & Size Verification)"]
    C --> D["4. Image Integrity & EXIF<br/>(PIL verify & ImageOps.exif_transpose)"]
    D --> E["5. YuNet Neural Face Localization<br/>(cv2.FaceDetectorYN score >= 0.55)"]
    E -->|Face Detected| F["6a. Primary Face Square Crop<br/>(+20% Margin matching CelebA/FFHQ)"]
    E -->|No Face Detected| F2["6b. Fallback Portrait/Landscape Crop<br/>(Upper-biased 15% framing)"]
    F --> G["7. Tensor Preprocessing<br/>(Resize to 224x224 & Normalize with ImageNet stats)"]
    F2 --> G
    G --> H["8. Model Forward Pass<br/>(Frozen EfficientNet-B0 in eval mode)"]
    H --> I["9. Logits to Probabilities<br/>(Numerically stable T=1.0 Softmax)"]
    I --> J{"10. Dual-Threshold Classification"}
    J -->|Fake Prob >= 0.78| K["Verdict: FAKE (Manipulated)"]
    J -->|Fake Prob <= 0.35| L["Verdict: REAL (Authentic)"]
    J -->|0.35 < Fake Prob < 0.78| M["Verdict: UNCERTAIN (Borderline)"]
    K --> N["11. JSON Response Construction<br/>(app.py returns verdict, confidence, probabilities, debug_info)"]
    L --> N
    M --> N
    N --> O["12. Frontend UI Rendering<br/>(Radial gauge, progress bars, real telemetry)"]
```

### Trace of Every Execution Step:
1. **User Action**: User drops an image in the UI ([`Frontend/script.js:389`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/Frontend/script.js#L389)).
2. **Form Packaging**: File is wrapped in a `FormData` object with key `'image'` ([`script.js:410`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/Frontend/script.js#L410)).
3. **Transport**: Dispatched via asynchronous `fetch(`${API_BASE_URL}/detect`, { method: 'POST', body: formData })` ([`script.js:418`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/Frontend/script.js#L418)).
4. **Flask Routing**: Handled by `@app.route("/detect", methods=["POST"])` in [`backend/app.py:96`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/app.py#L96).
5. **Security & Format Checks**: Validates extension against `{".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}` and checks payload size against 32 MB ([`app.py:117-130`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/app.py#L117-L130)).
6. **Debug Persistence**: Copies raw bytes into `backend/debug_uploads/` for offline auditing ([`app.py:133-143`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/app.py#L133-L143)).
7. **Orientation Normalization**: `ImageOps.exif_transpose` auto-rotates smartphone photos according to their EXIF orientation tag ([`backend/detector.py:135`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/detector.py#L135)).
8. **Facial Alignment**: OpenCV YuNet extracts facial bounding box and applies 20% margin expansion ([`detector.py:149-189`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/detector.py#L149-L189)).
9. **Tensor Transformation**: PIL crop resized to $(224, 224)$, converted to float tensor, and normalized with ImageNet mean $[0.485, 0.456, 0.406]$ and std $[0.229, 0.224, 0.225]$ ([`detector.py:67-71`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/detector.py#L67-L71)).
10. **Inference**: PyTorch executes `self.model(tensor_img)` with `torch.no_grad()` ([`detector.py:253-255`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/detector.py#L253-L255)).
11. **Softmax Conversion**: Raw logits converted into true probabilities $P(\text{Real})$ and $P(\text{Fake})$ via numerically stable Softmax ([`detector.py:304-309`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/detector.py#L304-L309)).
12. **Decision Engine**: Threshold rules assign `"REAL"`, `"FAKE"`, or `"UNCERTAIN"` ([`detector.py:312-337`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/detector.py#L312-L337)).
13. **API Serialization**: Flask serializes response dict with timing and diagnostic telemetry ([`app.py:170-181`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/app.py#L170-L181)).
14. **DOM Display**: `script.js` animates radial counter and fills probability progress bars ([`script.js:456-558`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/Frontend/script.js#L456-L558)).

---

## 3. Face Detection & Alignment

### 3.1 Algorithm Used: OpenCV YuNet
- **Model**: `cv2.FaceDetectorYN` backed by [`backend/model/face_detection_yunet_2023mar.onnx`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/model/face_detection_yunet_2023mar.onnx) (232 KB).
- **Initialization**:
  ```python
  # Lines 32-40 in backend/detector.py
  _face_detector = cv2.FaceDetectorYN.create(
      model=str(YUNET_MODEL_PATH),
      config="",
      input_size=(320, 320),
      score_threshold=0.55,
      nms_threshold=0.3,
      top_k=10
  )
  ```
- **Mechanism**: YuNet is a high-speed, sub-millisecond deep neural network designed for edge face detection. It takes the OpenCV BGR frame, dynamically sets the input dimensions via `fd.setInputSize((post_exif_w, post_exif_h))`, and returns detections containing bounding boxes and 5 facial landmark keypoints.

### 3.2 Coordinate Extraction & Margin Alignment
```python
# Lines 159-189 in backend/detector.py
# 1. Select primary face by largest bounding box area (w * h)
sorted_faces = sorted(faces, key=lambda f: float(f[2] * f[3]), reverse=True)
p_face = sorted_faces[0]
fx, fy, fw, fh = p_face[:4].astype(int)

# 2. Check if already framed (preserves CelebA/FFHQ square test images)
if post_exif_w == post_exif_h and (fw >= 0.45 * post_exif_w or fh >= 0.50 * post_exif_h):
    crop_strategy = "already_framed_face_portrait"
    face_detected = True
else:
    # 3. Center around primary face with ~20% margin matching CelebA/FFHQ framing
    margin = 0.20
    cx = fx + fw // 2
    cy = fy + fh // 2
    face_size = max(fw, fh)
    crop_size = int(face_size * (1.0 + margin * 2))

    # Ensure square crop within image bounds
    x1 = int(max(0, cx - crop_size // 2))
    y1 = int(max(0, cy - crop_size // 2))
    x2 = int(min(post_exif_w, x1 + crop_size))
    y2 = int(min(post_exif_h, y1 + crop_size))
    side = int(min(x2 - x1, y2 - y1))
    if side >= 10:
        crop_box = (int(x1), int(y1), int(x1 + side), int(y1 + side))
        img = img.crop(crop_box)
        crop_strategy = "face_aligned_20pct_margin"
```

### 3.3 Edge Cases Handled
1. **Multiple Faces**:
   - Sorted descending by area ($w \times h$). The largest bounding box is extracted as the primary subject.
2. **Already Framed Portraits (CelebA / FFHQ Parity)**:
   - If the input image is already 1:1 square ($w = h$) and the face already fills $\ge 45\%$ of width or $\ge 50\%$ of height, no re-cropping is applied. This guarantees zero distortion on benchmark images.
3. **No Face Detected (or Occlusion / Non-Human Images)**:
   - Falls back safely without throwing an exception:
     - For **vertical portrait** photos ($h > w$): Slices an upper-biased square crop where a human head typically sits ($top = 0.15 \times (h - w)$).
     - For **horizontal landscape** photos ($w > h$): Slices a centered 1:1 square crop.
4. **Full Image vs Aligned Face**:
   - The neural network **only predicts on the aligned 1:1 facial crop**. Full-body photos or uncropped smartphone photos are never fed directly into the model, eliminating background clothing/room domain shift.

---

## 4. REAL Prediction Process

### 4.1 What Happens to a Genuine Image?
1. The genuine camera photo (e.g. smartphone selfie) is opened and inspected.
2. EXIF orientation is normalized (e.g. converting portrait camera tags to upright pixels).
3. YuNet detects the face and crops the region from hairline to chin with a 20% margin.
4. The cropped square is resized to $224 \times 224 \times 3$.
5. The tensor is normalized using standard ImageNet mean and variance.

### 4.2 Model Output & Mathematical Calculation
- The model outputs logits where the Real neuron is significantly higher than the Fake neuron:
  $$\mathbf{z} = \begin{bmatrix} +4.7216 & -4.5386 \end{bmatrix}$$
- Numerically stable Softmax calculation:
  $$M = \max(z_0, z_1) = 4.7216$$
  $$\Delta z_0 = 4.7216 - 4.7216 = 0, \quad \Delta z_1 = -4.5386 - 4.7216 = -9.2602$$
  $$P(\text{Real}) = \frac{e^{0}}{e^{0} + e^{-9.2602}} = \frac{1}{1 + 0.0000951} \approx 99.99\%$$
  $$P(\text{Fake}) = \frac{e^{-9.2602}}{e^{0} + e^{-9.2602}} \approx 0.01\%$$

### 4.3 REAL Decision Rule
An image is classified as **REAL** if and only if:
$$P(\text{Fake}) \le 0.35 \quad \Longleftrightarrow \quad P(\text{Real}) \ge 0.65$$
Because $0.01\% \le 35.0\%$, the verdict is decisively **REAL**.

### 4.4 Exact Responsible Source Code
```python
# Lines 325-327 in backend/detector.py
elif fake_prob <= real_threshold:  # real_threshold = 0.35
    result = "REAL"
    confidence = float(round(real_prob * 100.0, 2))
```

---

## 5. FAKE Prediction Process

### 5.1 What Happens to an AI / Manipulated Image?
1. The AI-generated face (e.g. StyleGAN, Stable Diffusion, face-swap) is received.
2. The facial landmarks are extracted and aligned.
3. When the $224 \times 224$ tensor passes through the EfficientNet-B0 inverted bottleneck blocks (MBConv), the high-frequency convolutional filters detect generative artifacts (spectral discrepancies, unnatural blending at boundary transitions, synthetic frequency patterns).
4. These patterns activate the weights connected to output neuron 1 (Fake).

### 5.2 Model Output & Mathematical Calculation
- The model outputs logits where the Fake neuron dominates:
  $$\mathbf{z} = \begin{bmatrix} -4.0306 & +3.7734 \end{bmatrix}$$
- Softmax calculation:
  $$P(\text{Fake}) = \frac{e^{3.7734}}{e^{-4.0306} + e^{3.7734}} = \frac{43.527}{0.0177 + 43.527} \approx 99.96\%$$
  $$P(\text{Real}) = \frac{0.0177}{43.545} \approx 0.04\%$$

### 5.3 FAKE Decision Rule
An image is classified as **FAKE** if and only if:
$$P(\text{Fake}) \ge 0.78$$
Because $99.96\% \ge 78.0\%$, the verdict is decisively **FAKE**.

### 5.4 Exact Responsible Source Code
```python
# Lines 322-324 in backend/detector.py
if fake_prob >= fake_threshold:  # fake_threshold = 0.78
    result = "FAKE"
    confidence = float(round(fake_prob * 100.0, 2))
```

---

## 6. Model Confidence & Probability Semantics

### 6.1 Mathematical Formulation: Softmax vs. Sigmoid
- The architecture uses a **2-output classification head** evaluated via **2-class Softmax** ($T=1.0$), matching the exact mathematical objective of its training loss (`CrossEntropyLoss`):
  $$P(\text{class}_i) = \frac{\exp(z_i)}{\sum_{j=0}^{1} \exp(z_j)}$$
- **Why Softmax instead of Sigmoid?** A single sigmoid scalar forces a 1D probability line where $P(\text{Real}) = 1 - P(\text{Fake})$ without an independent Real evidence weight. Two logits allow the network to express independent positive activations for authentic camera textures ($z_0$) and synthetic manipulation fingerprints ($z_1$).

### 6.2 Numerical Calibration & Temperature History
- In earlier experimental commits, an artificial temperature divisor $T=0.50$ was tested (`scaled_logits = logits / 0.50`). This artificially exponentiated modest logit differences into $0.9999999...$, causing user images to display as an uncalibrated $100.0\%$.
- **Audit Verification**: Temperature scaling has been **completely removed**. The active pipeline uses true $T=1.0$ Softmax directly reflecting the model's actual unscaled posterior distribution.

### 6.3 Confidence Percentage on Frontend
- If `result == 'REAL'`: `confidence = round(real_prob * 100.0, 2)`
- If `result == 'FAKE'`: `confidence = round(fake_prob * 100.0, 2)`
- If `result == 'UNCERTAIN'`: `confidence = round(max(real_prob, fake_prob) * 100.0, 2)`

### 6.4 Concrete Prediction Examples from Live Logs
| Image Type | Raw Logits $[z_0, z_1]$ | Unscaled $P(\text{Real})$ | Unscaled $P(\text{Fake})$ | Assigned Result | Displayed Confidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Authentic User Selfie** | `[+4.7216, -4.5386]` | $99.99\%$ | $0.01\%$ | **REAL** | **99.99%** |
| **Dataset Real (`RCA (1).jpg`)** | `[+6.8412, -6.1105]` | $100.00\%$ | $0.00\%$ | **REAL** | **100.00%** |
| **Synthetic AI (`AI (1).jpg`)** | `[-4.0306, +3.7734]` | $0.04\%$ | $99.96\%$ | **FAKE** | **99.96%** |
| **Hypothetical Borderline** | `[+0.2100, -0.1500]` | $58.90\%$ | $41.10\%$ | **UNCERTAIN** | **58.90%** |

---

## 7. API & Frontend Integration

### 7.1 Prediction API Endpoint
- **URL Route**: `POST /detect`
- **Controller File**: [`backend/app.py:96-181`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/app.py#L96-L181)
- **Input Content-Type**: `multipart/form-data`
- **Accepted Form Fields**: `'image'` or `'file'`

### 7.2 Backend JSON Response Contract
The endpoint returns a structured JSON payload consumed directly by `Frontend/script.js`:

```json
{
  "result": "REAL",
  "confidence": 99.99,
  "real_probability": 99.99,
  "fake_probability": 0.01,
  "threshold_fake": 0.78,
  "threshold_real": 0.35,
  "latency_ms": 78.4,
  "model": "EfficientNet-B0-Forensics",
  "is_custom_trained": true,
  "debug_info": {
    "crop_applied": true,
    "crop_box": [165, 228, 996, 1059],
    "crop_strategy": "face_aligned_20pct_margin",
    "detector_file": "C:\\Users\\...\\backend\\detector.py",
    "exif_orientation": 1,
    "face_detected": true,
    "faces_count": 1,
    "fake_probability_unscaled": 0.000095,
    "model_path": "C:\\Users\\...\\efficientnet_b0_new_best.pth",
    "post_exif_dimensions": [1200, 1600],
    "preprocessed_tensor_shape": [1, 3, 224, 224],
    "primary_face_box": [361, 346, 438, 594],
    "raw_dimensions": [1200, 1600],
    "raw_format": "JPEG",
    "raw_logits": [4.7216, -4.5386],
    "raw_mode": "RGB",
    "real_probability_unscaled": 0.999905,
    "tensor_stats": { "max": 2.5877, "mean": 0.6594, "min": -0.8335 }
  }
}
```

### 7.3 Frontend UI Integration Logic
- **Client Script**: [`Frontend/script.js:456-561`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/Frontend/script.js#L456-L561)
- **Radial Meter Animation**:
  ```javascript
  // Lines 496-506 in Frontend/script.js
  const circumference = 440;
  const offset = circumference - (confidence / 100) * circumference;
  radialProgress.style.strokeDashoffset = offset;
  ```
- **Live Counter**: Increments smoothly to `confidence.toFixed(1)%` using a timed `setInterval` loop.
- **Dynamic Diagnostic Telemetry**:
  - Displays actual YuNet face detection status (`Primary face localized and cropped with 20% margin`).
  - Displays true probability split (`Real 99.99% | Fake 0.01%`).
  - Displays authentic camera photography confirmation based on verified model inference.

---

## 8. Model Training & Learning Analysis

### 8.1 Documented Training Pipeline
- **Script**: [`backend/train.py`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/train.py)
- **Loss Function**: `nn.CrossEntropyLoss()`
- **Optimizer**: AdamW with Weight Decay ($1\times 10^{-4}$)
- **Augmentations Applied During Training** ([`train.py:53-68`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/train.py#L53-L68)):
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomRotation(degrees=10)`
  - `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02)`
  - `GaussianBlur(kernel_size=3, sigma=(0.3, 1.4))` with $p=0.25$
  - `RandomGrayscale(p=0.10)`
  - `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`

### 8.2 Training Dataset & Distribution
Verified from `backend/DF-DATASET/splits/` and `cleaning_report.txt`:
- **Total Dataset Size**: 144,652 unique, deduplicated facial images.
- **Data Partitions**:
  - `train.csv`: **101,256 images** (50,628 Real / 50,628 Fake — 50.0% / 50.0% balanced)
  - `val.csv`: **21,698 images** (10,849 Real / 10,849 Fake)
  - `test.csv`: **21,698 images** (10,849 Real / 10,849 Fake)
- **Data Leakage Check**: Zero overlap between train, val, and test splits ($\text{Train} \cap \text{Test} = \emptyset$).
- **Sub-Dataset Sources**:
  - `RCA`: Real CelebA (Authentic celebrity portrait photography)
  - `RFF`: Real FFHQ (Flickr-Faces-HQ high-resolution authentic portraits)
  - `FSG`: Fake StyleGAN (Synthesized generative facial portraits)
  - `AI`: Multi-generator synthetic faces

### 8.3 What the Model Learned (Forensic Features)
1. **Convolutional Grid Artifacts**: Generative Adversarial Networks (GANs) utilize transposed convolutions / upsampling layers that leave periodic checkerboard artifacts in the frequency domain. EfficientNet's depthwise separable convolutions capture these residual patterns.
2. **Color Co-occurrence Discrepancies**: Diffusion and GAN models struggle with subtle chromatic noise consistency across skin, eyes, and hair boundaries.
3. **Natural Skin Texture Variance**: Genuine camera sensors introduce Poisson-Gaussian noise distributions and natural micro-textures that AI generators smooth over or synthesize unnaturally.

### 8.4 Verification Boundaries: What Can vs Cannot Be Verified
| Property | Verification Status | Evidence Source |
| :--- | :--- | :--- |
| **Model Weights & Biases** | **VERIFIED** | Loaded from `efficientnet_b0_new_best.pth` |
| **Epoch Reached** | **VERIFIED** | Checkpoint header dictionary stores `epoch: 4` |
| **Validation Loss & Accuracy** | **VERIFIED** | Stored in checkpoint: `val_acc: 99.96%`, `val_loss: 0.00159` |
| **Dataset Splits & Balance** | **VERIFIED** | `splits/train.csv`, `splits/val.csv`, `splits/test.csv` manifests |
| **Random Seeds per Step** | **UNVERIFIED** | Exact runtime seed history for individual mini-batches cannot be reconstructed from the static `.pth` file alone |

---

## 9. Security, Reliability & Failure Modes

### 9.1 Upload Security & Validation
1. **File Extension Filter**: Whitelist enforcement against `.jpg, .jpeg, .png, .webp, .bmp, .tiff`. Arbitrary executables (`.exe, .py, .sh`) are rejected at HTTP 400.
2. **File Size Limit**: Configured at `32 MB` in `config.MAX_CONTENT_LENGTH` to protect against Denial of Service memory exhaustion.
3. **File Integrity Verification**: Every uploaded stream is verified using `Image.open().verify()`. Malformed or corrupt JPEG headers fail immediately with a safe `ValueError`.

### 9.2 Hardware & Inference Acceleration
- Dynamically resolved in [`backend/config.py:50-55`](file:///c:/Users/Malik%20Asasa/Desktop/fyp/backend/config.py#L50-L55):
  ```python
  def get_device():
      return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  ```
- Evaluates on GPU CUDA when available; falls back to multicore CPU inference ($<80\text{ ms}$ latency per image).

### 9.3 Known Failure Modes & Limitations
1. **Extreme Facial Occlusion**: If a subject wears an opaque medical mask or motorcycle helmet, YuNet may fail to detect facial keypoints. The system falls back to upper-biased square cropping, but forensic confidence may drop into the `UNCERTAIN` band.
2. **Severe Motion Blur or Low Resolution**: Images under $64 \times 64$ pixels lack the high-frequency pixel statistics required to distinguish GAN artifacts from genuine camera sensor noise.
3. **Non-Human / Landscape Uploads**: Because the model was trained exclusively on human facial domains (CelebA, FFHQ, StyleGAN), submitting an image of an automobile or landscape will yield an out-of-distribution evaluation. The threshold system maps ambiguous features into the `UNCERTAIN` classification.

---

## 10. FYP Viva Defense Preparation: Plain-Language Summary

> **"How does your AI detect whether an image is REAL or FAKE?"**
>
> *(Answer in 4 concise points for your examiners)*:
>
> 1. **Face Localization (YuNet)**:  
>    *"First, the backend does not analyze random background or clothing. It uses a high-speed neural face detector (YuNet) to locate the human face and crops it with a 20% margin, matching how the AI was trained on standard face datasets like CelebA and FFHQ."*
>
> 2. **Feature Extraction (EfficientNet-B0)**:  
>    *"Next, the face is passed through an EfficientNet-B0 convolutional neural network. The network extracts 1,280 deep forensic features, looking for microscopic pixel patterns that the human eye misses—such as GAN checkerboard traces, artificial blending at hair and skin borders, and unnatural lighting reflections."*
>
> 3. **Mathematical Decision Head**:  
>    *"Our custom classification head transforms these 1,280 features into two output scores (logits) representing Real and Fake evidence. These scores are converted into exact probabilities using the Softmax function."*
>
> 4. **Conservative Decision Thresholds**:  
>    *"Instead of a simple 50/50 guess, our system uses safety thresholds: an image is only declared FAKE if the model is at least 78% certain, and only declared REAL if fake probability is 35% or lower. Anything in between is classified as UNCERTAIN rather than forcing a false positive."*
