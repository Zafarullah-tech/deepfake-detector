# Deepfake Face Detection in Images and Videos

![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c?logo=pytorch&logoColor=white)
![CI](https://img.shields.io/badge/CI-lint%20%26%20pytest-2ea44f?logo=githubactions&logoColor=white)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)
![Linter: ruff](https://img.shields.io/badge/linter-ruff-D7FF64.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**CS380 Artificial Neural Networks & Deep Learning — NUTECH Islamabad**

An end-to-end, modular deep learning pipeline and interactive SaaS-style Streamlit web application for detecting face manipulations in images and videos. The system combines `MTCNN` face extraction, spatial CNN backbones (`EfficientNet-B0` and `Xception`), optional temporal sequence modeling (`GRU` / `LSTM`), calibrated confidence scoring, and `Grad-CAM` visual explainability.

---

## Demo Preview

> **[Demo GIF Placeholder]**
> Record or export a walkthrough GIF of the Streamlit dashboard (`Analyze`, `Model Insights`, and `Batch` tabs) and place it at `docs/assets/demo.gif`, then uncomment:
>
> `![Deepfake Detector Demo](docs/assets/demo.gif)`

---

## Project Overview

With the rapid proliferation of generative face synthesis (`StyleGAN`, diffusion models) and neural face-swapping (`Deepfakes`, `FaceSwap`, `Face2Face`, `NeuralTextures`), distinguishing authentic faces from manipulated media requires both fine-grained spatial inspection and temporal consistency analysis.

This project implements:
1. **Leakage-Free Data Engineering**: Video-level stratified splits (70% train / 15% val / 15% test) with automated `verify_no_leakage()` assertions, uniform video frame sampling, and multi-backend face extraction (`MTCNN`, `MediaPipe`, `OpenCV Haar`).
2. **Spatial & Temporal Deep Learning**: Two-stage fine-tuned `EfficientNet-B0` and `Xception` backbones paired with a bidirectional `GRU`/`LSTM` temporal head (`TemporalModel`) for video clips.
3. **Explainable & Calibrated Inference**: Per-frame probability timelines, Youden's J optimal threshold calibration, temperature scaling, and `Grad-CAM` heatmap overlays highlighting manipulated facial regions.
4. **Production Tooling**: Streamlit interactive web UI, YAML-driven configuration with Colab/Kaggle runtime detection, `pytest` coverage suite, `ruff` + `black` + `pre-commit` hooks, and GitHub Actions CI.

---

## Architecture

```mermaid
flowchart TD
    A["Input Image or Video"] --> B{"Media Type"}
    B -- Image --> C["RGB Frame"]
    B -- Video --> D["FrameSampler (30 uniform frames)"]
    C --> E["FaceExtractor (MTCNN + 25% margin)"]
    D --> E
    E --> F["Resize & ImageNet Normalize (224x224 / 299x299)"]
    F --> G["Spatial CNN (EfficientNet-B0 / Xception)"]
    G --> H{"Temporal Head?"}
    H -- "Spatial Only" --> I["Logit Aggregation & Temperature Scaling"]
    H -- "+GRU / +LSTM" --> J["TemporalModel (RNN over Frame Embeddings)"]
    J --> I
    G --> K["GradCAM (Final Conv2d Hook)"]
    I --> L["Verdict (REAL / FAKE) + Confidence + Per-Frame Chart"]
    K --> M["Grad-CAM Heatmap Overlays"]
```

Detailed system design documentation is available in [`docs/architecture.md`](docs/architecture.md).

---

## Repository Structure

```text
deepfake-detector/
├── .github/workflows/ci.yml   # GitHub Actions: Ruff + Black + Pytest with coverage
├── app/                       # Streamlit web dashboard (dark navy + electric cyan theme)
│   ├── main.py                # App entrypoint
│   ├── utils.py               # Cached predictor loader & report export helpers
│   ├── styles.css             # Custom SaaS styling
│   └── components/            # Modular UI tabs (analyze, model_insights, batch, about, sidebar, header)
├── configs/
│   ├── default.yaml           # Unified training, data, augmentation & inference config
│   └── cross_dataset.yaml     # External dataset benchmark config (Celeb-DF, DFDC)
├── docs/                      # Architecture, dataset protocol, experiments, model card & reproducibility
├── scripts/                   # CLI scripts for preprocessing, training, evaluation & comparison
├── src/                       # Core Python package
│   ├── data/                  # FrameSampler, FaceExtractor, splitting, Albumentations transforms, datasets
│   ├── models/                # DeepfakeCNN (EfficientNet-B0, Xception) & TemporalModel (GRU, LSTM)
│   ├── training/              # Trainer (AMP, focal/BCE loss, early stopping, two-stage fine-tuning)
│   ├── evaluation/            # Binary metrics, Youden threshold, ROC/CM plots, FLOPs/latency profiler
│   ├── explainability/        # Grad-CAM implementation & top-k video frame heatmaps
│   ├── inference/             # DeepfakePredictor API
│   └── utils/                 # YAML config loader, deterministic seeding, logging, atomic checkpoints
├── tests/                     # Pytest test suite (unit, leakage, edge-case & 3-file smoke tests)
├── CHANGELOG.md
├── CONTRIBUTING.md
├── Makefile
├── pyproject.toml             # Black, Ruff, Pytest & Coverage configuration
└── requirements.txt
```

---

## Installation

### 1. Local Setup (Windows / Linux / macOS)

```bash
git clone https://github.com/<your-org>/deepfake-detector.git
cd deepfake-detector

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .\.venv\Scripts\Activate.ps1   # Windows PowerShell

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install facenet-pytorch --no-deps

# Optional: install git pre-commit hooks
pre-commit install
```

Or using `Makefile`:

```bash
make setup
```

### 2. Google Colab / Kaggle GPU Setup

PyTorch is preinstalled on Colab and Kaggle. Install the remaining packages cleanly:

```bash
pip install timm>=0.9.16 albumentations>=1.4.0 grad-cam>=1.5.0 PyYAML tqdm thop
pip install facenet-pytorch --no-deps
```

`src/utils/config.py` automatically detects Colab (`/content/drive/MyDrive/deepfake/...`) and Kaggle (`/kaggle/input`, `/kaggle/working/...`) paths from `configs/default.yaml`. You can also override the data root via `DFD_DATA_ROOT`.

---

## Usage

### Launch the Streamlit Web App

```bash
streamlit run app/main.py
# Or on Windows with venv:
.\.venv\Scripts\streamlit.exe run app/main.py
```

Open `http://localhost:8501` to upload images/videos, switch between `efficientnet_b0`, `xception`, `efficientnet_b0+gru`, and `xception+gru`, tune the detection threshold, inspect Grad-CAM heatmaps, run batch CSV exports, and view Model Insights.

### CLI Scripts Reference

Every pipeline stage has a dedicated CLI script under `scripts/`:

#### 1. `scripts/preprocess.py` — Extract Faces & Create Leakage-Free Splits
Extracts sampled frames, crops faces with `MTCNN`/`MediaPipe`/`OpenCV`, applies stratified 70/15/15 video-level splits, and saves `data/processed/metadata.csv`:
```bash
python scripts/preprocess.py --config configs/default.yaml
python scripts/preprocess.py --config configs/default.yaml --max-videos-per-class 200 --num-workers 4
```

#### 2. `scripts/visualize_dataset.py` — Dataset Diagnostics & Grids
Generates `outputs/figures/real_vs_fake_grid.png` and `outputs/figures/dataset_balance.png`:
```bash
python scripts/visualize_dataset.py --config configs/default.yaml
```

#### 3. `scripts/save_augmented_batch.py` — Inspect Training Augmentations
Saves a 4x4 grid of augmented training crops to `outputs/figures/augmented_batch.png`:
```bash
python scripts/save_augmented_batch.py --config configs/default.yaml
```

#### 4. `scripts/train_cnn.py` — Train Spatial CNNs (EfficientNet-B0 / Xception)
Trains a spatial backbone with two-stage fine-tuning, mixed precision, and early stopping on `val_auc`:
```bash
# Lightweight EfficientNet-B0 (224x224)
python scripts/train_cnn.py --model efficientnet_b0 --config configs/default.yaml

# Heavyweight Xception (299x299)
python scripts/train_cnn.py --model xception --config configs/default.yaml --epochs 20 --batch-size 16
```

#### 5. `scripts/evaluate.py` — Evaluate Checkpoint & Calibrate Threshold
Evaluates a checkpoint on the test split, finds optimal Youden's J threshold, breaks down accuracy by manipulation method, and plots ROC & confusion matrix figures:
```bash
python scripts/evaluate.py --model efficientnet_b0 --checkpoint outputs/checkpoints/efficientnet_b0_best.pt --split test
python scripts/evaluate.py --model xception --checkpoint outputs/checkpoints/xception_best.pt --split test
```

#### 6. `scripts/evaluate_cross.py` — Cross-Dataset Generalization Benchmark
Evaluates a trained checkpoint on external datasets defined in `configs/cross_dataset.yaml` (e.g., `Celeb-DF`, `DFDC`):
```bash
python scripts/evaluate_cross.py --checkpoint outputs/checkpoints/xception_best.pt --model xception --config configs/cross_dataset.yaml
```

#### 7. `scripts/compare_models.py` — Model Comparison & Profiling
Profiles parameter counts, GFLOPs, checkpoint size, and CPU/GPU latency (`ms/frame`, `FPS`), saving `outputs/reports/model_comparison.{csv,md}` and `outputs/figures/model_comparison_bar_chart.png`:
```bash
python scripts/compare_models.py --config configs/default.yaml
```

### Python Inference API (`DeepfakePredictor`)

```python
from src.inference.predictor import DeepfakePredictor

predictor = DeepfakePredictor(config_path="configs/default.yaml", model_name="xception")

# Single image inference
img_report = predictor.predict_image("path/to/face.jpg")
print(img_report["verdict"], img_report["fake_probability"], img_report["inference_time_ms"])

# Video inference (returns per-frame scores + top-k Grad-CAM heatmaps)
vid_report = predictor.predict_video("path/to/clip.mp4", num_frames=30, top_k=5)
print(vid_report["verdict"], len(vid_report["per_frame_probs"]))
```

---

## Development, Testing & CI

```bash
# Run full pytest suite with terminal & XML coverage reporting
pytest tests/ -v --cov=src --cov-report=term-missing

# Static linting and formatting checks (enforced on every push via GitHub Actions)
ruff check src app scripts tests
black --check src app scripts tests
```

---

## Results Summary

### Model Compute Profile & Local Benchmark (`outputs/reports/model_comparison.csv`)

Measured locally on CPU (`rvf140k` 60-image verification subset: 42 train / 9 val / 9 test):

| Model | Input Size | Params (M) | FLOPs (G) | Checkpoint (MB) | CPU Latency (ms/frame) | Throughput (FPS) | Observed Local Metrics |
|---|---|---|---|---|---|---|---|
| `EfficientNet-B0` | `224x224` | `4.01` | `0.44` | `16.0` | `48.86` | `20.5` | Test AUC `0.60`, Acc `55.56%` (`tau=0.50`) / `66.67%` (`tau=0.4942`) on 9-sample test set |
| `Xception` | `299x299` | `20.81` | `9.39` | `83.2` | `228.58` | `4.4` | Best Val AUC `0.80` (4 epochs, CPU) |
| `EfficientNet-B0 + GRU` | `T x 224x224` | `~4.6` | — | — | — | — | Sequence inference ready (`TemporalModel`) |

> [!NOTE]
> Full-dataset training on FaceForensics++ (`c23`, 20+ epochs on GPU) and cross-dataset evaluation on Celeb-DF-v2 are tracked in [`docs/experiments.md`](docs/experiments.md).

---

## Documentation Index

- [`docs/architecture.md`](docs/architecture.md) — End-to-end architecture, data flow, and module design
- [`docs/dataset.md`](docs/dataset.md) — Dataset layout, preprocessing, metadata schema, and zero-leakage guarantees
- [`docs/deployment.md`](docs/deployment.md) — Docker, Hugging Face Spaces, Streamlit Cloud, Render, CPU tuning & post-deploy checklist
- [`docs/experiments.md`](docs/experiments.md) — Training runs, metrics, and cross-dataset evaluation protocol
- [`docs/model_card.md`](docs/model_card.md) — Intended use, known failure modes, and bias analysis
- [`docs/reproducibility.md`](docs/reproducibility.md) — Reproducibility checklist (seeds, package versions, exact commands)
- [`CHANGELOG.md`](CHANGELOG.md) — Versioned project history

---

## Limitations

- **Cross-Dataset Generalization**: Deepfake detectors trained on specific manipulation methods degrade when evaluated on unseen synthesis algorithms (e.g., diffusion generators or unseen datasets).
- **Compression & Mobile Post-Processing**: Low-bitrate social media compression, heavy Gaussian blur, or smartphone beauty filters can mask manipulation traces or trigger false positives on authentic media.
- **Subset Calibration**: Models trained only on small CPU subsets produce low-margin probabilities near `0.50` and require full GPU training for calibrated confidence separation.
- **Probabilistic Output**: Predictions indicate statistical similarity to training artifacts and are **not** deterministic or legal proof of authenticity.

---

## Ethics and Responsible Use

- **Authorized Content Only**: Analyze only media you own or have explicit permission to inspect.
- **No Defamation or Harassment**: Never use model outputs to falsely accuse, harass, or defame individuals.
- **Human-in-the-Loop**: Treat verdicts and Grad-CAM heatmaps as assistive forensic signals requiring corroboration from provenance metadata and domain experts.
- **Privacy**: Files uploaded via the Streamlit interface are processed in temporary session storage and are not permanently stored or logged externally.
- **Licensing**: Source code is MIT-licensed; supported datasets (`FaceForensics++`, `Celeb-DF`, `DFDC`, `140k Real & Fake Faces`) remain governed by their original academic/research licenses.

---

## Team Credits

- **Zafarullah Khan** — `F24607070`
- **Haseeb Ur Rahman** — `F23607058`
- **Ebadurahman Azimi** — `F24607112`
- **Supervisor**: Lec. Qasim Safeer — Department of Computer Science / AI, **NUTECH Islamabad**

---

## License

Code is released under the [MIT License](pyproject.toml). Third-party datasets retain their respective research licenses.
