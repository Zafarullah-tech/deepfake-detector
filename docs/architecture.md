# System Architecture

This document describes the end-to-end architecture of the **Deepfake Face Detection** system (`deepfake-detector`), covering ingestion, preprocessing, spatial and temporal modeling, explainability, and serving.

## End-to-End Pipeline

```mermaid
flowchart LR
    A["Input Media (Image / Video)"] --> B{"Media Type?"}
    B -- Video --> C["FrameSampler (30 uniform frames)"]
    B -- Image --> D["RGB Image Array"]
    C --> E["FaceExtractor (MTCNN / MediaPipe / OpenCV)"]
    D --> E
    E --> F["Preprocess & Normalize (224x224 or 299x299, ImageNet stats)"]
    F --> G["Spatial CNN Backbone (EfficientNet-B0 or Xception)"]
    G --> H{"Temporal Mode?"}
    H -- Spatial Only --> I["Logit Aggregation & Temperature Scaling"]
    H -- "+GRU / +LSTM" --> J["TemporalModel (GRU / LSTM Sequence Head)"]
    J --> I
    G --> K["GradCAM (Last Conv2d Hooks)"]
    I --> L["Verdict (REAL / FAKE) + Confidence"]
    K --> M["Heatmap Overlays (Per-Crop / Top-k Frames)"]
```

## Module Breakdown

### 1. Configuration & Runtime (`src/utils/`)
- **`config.py`**: Loads YAML configuration (`configs/default.yaml`, `configs/cross_dataset.yaml`), detects runtime environment (`local`, `colab`, `kaggle`), honors `DFD_DATA_ROOT`, and applies CLI `--set key=value` overrides.
- **`seed.py`**: Deterministic seeding across Python `random`, NumPy, PyTorch CPU/CUDA, and DataLoader workers (`seed_worker`).
- **`checkpoint.py`**: Atomic checkpoint saving (`.tmp` rename) and loading with automatic stripping of profiling keys (`total_ops`, `total_params` from `thop`).
- **`device.py`**: Automatic device selection (`cuda` -> `mps` -> `cpu` fallback).

### 2. Data Pipeline (`src/data/`)
- **`frame_sampler.py`**: Uses OpenCV (`cv2.VideoCapture`) to extract `K` evenly spaced RGB frames (`frames_per_video: 30` by default) with a configurable `seek_window` (default `5`) around unreadable frames.
- **`face_extractor.py`**: Detects the largest face above `min_confidence` (`0.90`) and `min_face_size` (`60` px), expands the bounding box by `face_margin` (`0.25` on each side -> 1.5x box), clamps to frame boundaries, and saves `299x299` JPEG crops (`quality=95`). Supports `mtcnn`, `mediapipe`, `opencv` (Haar cascade fallback), and `fullframe`.
- **`split.py`**: Implements `create_video_level_splits()` (70% train / 15% val / 15% test) stratified by `(method, label)` and strictly grouped by `video_id`, followed by `verify_no_leakage()` assertions.
- **`transforms.py`**: Albumentations pipelines applying realistic deepfake robustness augmentations during training (`HorizontalFlip`, `ImageCompression` JPEG quality 40-90, `GaussianBlur`, `ColorJitter`, `Affine`, `Downscale`) and deterministic `Resize` + ImageNet `Normalize` for validation/test.
- **`datasets.py` & `dataloaders.py`**: `FrameDataset` `(3, H, W)` for spatial CNN training and `VideoDataset` `(T, 3, H, W)` for temporal sequence training, with `WeightedRandomSampler` and `pos_weight` computation to counteract class imbalance.

### 3. Model Architectures (`src/models/`)

| Component | File | Backbone / Layers | Input Shape | Feature Dim | Output |
|---|---|---|---|---|---|
| `DeepfakeCNN` | `src/models/cnn.py` | `timm` `efficientnet_b0` | `(B, 3, 224, 224)` | `1280` | `(B,)` logit |
| `DeepfakeCNN` | `src/models/cnn.py` | `timm` `legacy_xception` | `(B, 3, 299, 299)` | `2048` | `(B,)` logit |
| `TemporalModel` | `src/models/temporal.py` | Spatial CNN + `GRU` / `LSTM` | `(B, T, 3, H, W)` or `(B, T, D)` | `128` / `256` hidden | `(B,)` logit |

- **Two-Stage Fine-Tuning (`src/training/trainer.py`)**:
  - **Stage 1** (`stage1_epochs: 3`): Freeze spatial backbone parameters and train only the `Dropout(0.3) -> Linear(D, 1)` classification head.
  - **Stage 2**: Unfreeze full network and fine-tune end-to-end at reduced learning rate (`stage2_lr: 1e-5`) with cosine annealing, gradient norm clipping (`1.0`), mixed precision (`torch.cuda.amp`), and early stopping on `val_auc`.

### 4. Explainability (`src/explainability/gradcam.py`)
- Registers forward activation and full backward gradient hooks on the final `Conv2d` layer of the CNN (`_find_last_conv_layer`).
- Computes global-average-pooled gradient weights over spatial dimensions, ReLU-filters the weighted activations, bilinearly upsamples to crop dimensions, and overlays a `COLORMAP_JET` heatmap.
- For videos, `generate_frame_heatmaps` extracts heatmaps for the `top_k` highest-probability frames plus a video-wide mean CAM.

### 5. Inference & Web Application (`src/inference/`, `app/`)
- **`DeepfakePredictor`** (`src/inference/predictor.py`): Loads the requested checkpoint (`efficientnet_b0`, `xception`, `+gru`, `+lstm`), detects faces via cached `MTCNN` (with configurable full-frame fallback for pre-cropped images), runs calibrated inference, and produces verdicts, per-frame probabilities, and Grad-CAM overlays.
- **Streamlit UI** (`app/main.py` & `app/components/`): Dark-navy & electric-cyan dashboard featuring **Analyze**, **Model Insights**, **Batch** (multi-file CSV export), and **About** tabs.
