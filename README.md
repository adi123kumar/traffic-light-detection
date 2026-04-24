# 🚦 Traffic Light Detection & Classification

A two-stage computer vision pipeline that **detects** traffic lights in images and **classifies** their state (red, yellow, green, or off). Built using YOLOv11 for detection and two separate classifiers (ResNet-18 and YOLO-cls) for comparison.

---

## 📌 Pipeline Overview

```
Input Image
    │
    ▼
┌─────────────────────────┐
│  Stage 1: Detection     │  ← YOLOv11s (best.pt)
│  Locates traffic lights │    Trained on manually labelled data
│  → Bounding boxes       │    using Label Studio
└─────────────────────────┘
    │
    │  Crop each detected region
    ▼
┌─────────────────────────┐
│  Stage 2: Classification│  ← ResNet-18  (classifier_best.pth)
│  Classifies light state │     OR
│  → red / yellow /       │  ← YOLO-cls   (yolo_classifier.pt)
│     green / no_light    │
└─────────────────────────┘
    │
    ▼
Output image with coloured
bounding boxes + labels
```

---

## 🗂️ Project Structure

```
task2/
│
├── notebooks/
│   ├── light_dection.ipynb      # Stage 1: Train YOLOv11 detector
│   ├── classifier.ipynb         # Stage 2a: Train ResNet-18 classifier
│   └── yoloclassifier.ipynb     # Stage 2b: Train YOLO-cls classifier
│
├── dataset/                     # Detection dataset (YOLO format)
│   ├── train/
│   │   ├── images/              # Raw training images
│   │   └── labels/              # YOLO bounding box labels (.txt)
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── dataset.yaml             # YOLO dataset config
│
├── classifier_dataset/          # Classification dataset (cropped lights)
│   ├── train/
│   │   ├── red/
│   │   ├── yellow/
│   │   ├── green/
│   │   └── no_light_detected/
│   └── val/
│       ├── red/
│       ├── yellow/
│       ├── green/
│       └── no_light_detected/
│
├── detector/
│   ├── best.pt                  # Trained YOLO detector weights
│   ├── classifier_best.pth      # Trained ResNet-18 weights
│   └── yolo_classifier.pt       # Trained YOLO-cls weights
│
├── inference.ipynb              # Run pipeline with YOLO classifier
├── inference2.ipynb             # Run pipeline with ResNet-18 classifier
│
└── test2/                       # Sample test images & outputs
    ├── download1.jpg
    ├── download1_output.jpg      # YOLO-cls result
    ├── download1resnetoutput.jpg # ResNet-18 result
    └── ...
```

---

## 🏗️ Stage 1 — Traffic Light Detection

**Model:** YOLOv11s  
**Framework:** Ultralytics  
**Dataset:** Custom — images manually labelled using **[Label Studio](https://labelstud.io/)**

Every bounding box in the detection dataset was drawn and labelled by hand using Label Studio, an open-source data annotation tool. Labels were exported in YOLO format (normalized `x_center y_center width height` per line).

| Parameter | Value |
|-----------|-------|
| Base model | `yolo11s.pt` |
| Epochs | 40 |
| Image size | 960 px |
| Batch size | 8 |
| Classes | `traffic_light` |

After training, detected bounding boxes were cropped from the original images using a custom script that converts YOLO normalized coordinates back to pixel coordinates. These crops formed the classification dataset.

---

## 🏗️ Stage 2 — Light State Classification

4 classes: **red**, **yellow**, **green**, **no\_light\_detected**

### Option A — ResNet-18 (PyTorch)

Fine-tuned a pretrained ResNet-18 with the final FC layer replaced to output 4 classes.

| Parameter | Value |
|-----------|-------|
| Base model | ResNet-18 (ImageNet pretrained) |
| Epochs | 30 |
| Image size | 224 × 224 |
| Batch size | 8 |
| Optimizer | Adam (lr = 0.0001) |
| Loss | CrossEntropyLoss |
| Augmentation | RandomHorizontalFlip, RandomRotation(10°) |

Best model saved based on highest validation accuracy (ties broken by lowest validation loss).

### Option B — YOLO Classification (Ultralytics)

Used the built-in Ultralytics classification mode as an alternative approach.

| Parameter | Value |
|-----------|-------|
| Base model | `yolo26n-cls.pt` |
| Epochs | 60 |
| Image size | 640 px |

---

## 🔁 Inference

Two inference notebooks are provided, each pairing the same YOLO detector with a different classifier:

**`inference.ipynb`** → YOLO detector + YOLO classifier  
**`inference2.ipynb`** → YOLO detector + ResNet-18 classifier

Both notebooks:
1. Run the YOLO detector on an input image
2. Filter detections below a confidence threshold of **0.4**
3. Crop each detected bounding box
4. Pass the crop to the classifier
5. Draw a coloured bounding box on the original image:
   - 🟩 Green → `(0, 255, 0)`
   - 🟨 Yellow → `(0, 255, 255)`
   - 🟥 Red → `(0, 0, 255)`
   - 🟪 No light → `(203, 192, 255)`
6. Save the annotated image

**Example usage (inference2.ipynb):**
```python
image_path = "test2/download4.jpg"
# Output saved as: test2/download4resnetoutput.jpg
```

---

## 📊 Results

### Stage 1 — YOLO Detector (best.pt)

Trained on **41 images** with manually annotated bounding boxes (Label Studio). Evaluated on **10 validation images**.

| Metric | Value |
|--------|-------|
| Precision | 0.832 |
| Recall | 0.663 |
| mAP@50 | 0.741 |
| mAP@50-95 | 0.434 |
| Training time | ~0.037 hours (Tesla T4) |

> Note: Due to the small validation set (10 images / 15 instances), per-epoch metrics show high variance. The best checkpoint was selected based on mAP@50.

### Stage 2 — ResNet-18 Classifier (classifier_best.pth)

| Metric | Value |
|--------|-------|
| Best Val Accuracy | 100% |
| Best Val Loss | 0.0192 |
| Epochs | 30 |

> Note: The validation set for the classifier is small, so the 100% accuracy reflects the limited scale of evaluation rather than a definitive benchmark. End-to-end inference on held-out test images (see `test2/`) confirms the pipeline works correctly in practice.

---

## ⚙️ Setup

```bash
pip install ultralytics torch torchvision opencv-python matplotlib pillow
```

Make sure the following model files are present in the `detector/` folder:
- `best.pt` — YOLO detector
- `classifier_best.pth` — ResNet-18 classifier
- `yolo_classifier.pt` — YOLO-cls classifier

---

## 📁 Notes

- All notebooks were developed and run on **Google Colab**
- The detection dataset was **manually annotated** using Label Studio
- The classification dataset was generated programmatically by cropping YOLO detections from training images
- Model weight files (`.pt`, `.pth`) are excluded from version control due to size — download links or instructions can be added here

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) | Object detection & classification |
| [PyTorch](https://pytorch.org/) | ResNet-18 training |
| [Label Studio](https://labelstud.io/) | Manual data annotation |
| [OpenCV](https://opencv.org/) | Image processing & output rendering |
| [Google Colab](https://colab.research.google.com/) | Training environment |
