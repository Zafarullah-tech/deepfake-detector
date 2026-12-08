# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) - versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added
- **Containerization & Cloud Deployment**:
  - Added production `docker/Dockerfile` (`python:3.10-slim`, OpenCV system libs, CPU PyTorch, non-root user, `/_stcore/health` check), `docker-compose.yml`, `.dockerignore`, `requirements-deploy.txt`, and `packages.txt`.
  - Added startup checkpoint downloading via `DFD_CHECKPOINT_URL` / `DFD_HF_REPO_ID` and `TORCH_NUM_THREADS` CPU thread tuning (`src/inference/predictor.py`).
  - Enforced `DFD_MAX_UPLOAD_MB` limit, immediate temp-file deletion (`finally` cleanup), and privacy-safe usage logging (`log_usage_event`) in `app/utils.py`, `app/components/analyze.py`, and `app/components/batch.py`.
  - Added `scripts/export_model.py` for TorchScript & ONNX CPU optimization and [`docs/deployment.md`](docs/deployment.md) covering Docker, Hugging Face Spaces, Streamlit Cloud, Render, and post-deployment verification.
- **Hardening, Testing & CI Pipeline**:
  - Added temporal architecture & Grad-CAM explainability tests (`tests/test_temporal_and_gradcam.py`) verifying GRU/LSTM forward shapes across 2D/3D/4D/5D tensors and CAM sanity checks.
  - Added predictor edge-case & 3-sample-file end-to-end smoke test suite (`tests/test_predictor_and_pipeline.py`) covering image/video pipeline execution from sampling through metrics.
  - Configured `pytest-cov` (`term-missing` + `coverage.xml`), `ruff`, and `black` in `pyproject.toml`, updated `.pre-commit-config.yaml`, and added `.github/workflows/ci.yml` running lint and tests on every push and pull request.
- **Documentation Suite (`docs/`)**:
  - Added [`docs/architecture.md`](docs/architecture.md), [`docs/dataset.md`](docs/dataset.md), [`docs/experiments.md`](docs/experiments.md), [`docs/model_card.md`](docs/model_card.md), and [`docs/reproducibility.md`](docs/reproducibility.md).
  - Updated `README.md` with badges, Mermaid architecture diagram, demo GIF placeholder, full CLI script documentation, benchmark results, limitations, ethics, and team credits.
- **Temporal Modeling & Interactive Streamlit App**:
  - Implemented `TemporalModel` and `build_temporal_model` (`src/models/temporal.py`) supporting GRU/LSTM sequence aggregation over per-frame CNN embeddings.
  - Built modular Streamlit web interface (`app/main.py`, `app/utils.py`, `app/styles.css`, `app/components/{header,sidebar,analyze,model_insights,batch,about}.py`).
  - Added Grad-CAM explainability (`src/explainability/gradcam.py`) and high-level `DeepfakePredictor` inference wrapper (`src/inference/predictor.py`).
  - Added cross-dataset evaluation CLI (`scripts/evaluate_cross.py`) and model comparison benchmark (`scripts/compare_models.py`).
- **Phase 4 CNN Baseline & Training Loop**:
  - CNN model factory wrapping `timm` for `EfficientNet-B0` and `Xception` with feature extraction, custom head, and freeze/unfreeze support (`src/models/cnn.py`).
  - Production-grade `Trainer` class supporting BCE/Focal loss, mixed precision, gradient clipping, early stopping, and two-stage fine-tuning (`src/training/trainer.py`).
  - Single-frame CNN training CLI with FLOPs and parameter summary (`scripts/train_cnn.py`).
  - Unit tests for CNN architectures, feature extraction, backbone freezing, focal loss, and trainer smoke run (`tests/test_cnn_and_trainer.py`).
- **Phase 3 PyTorch Data Layer**:
  - Albumentations augmentation pipeline with JPEG compression, blur, jitter, downscale, affine (`src/data/transforms.py`).
  - Single-frame `FrameDataset` and temporal `VideoDataset` with sequence padding/truncation (`src/data/datasets.py`).
  - `build_frame_dataloaders` and `build_video_dataloaders` with `WeightedRandomSampler` for class imbalance (`src/data/dataloaders.py`).
  - Augmented training batch visualization script (`scripts/save_augmented_batch.py`).
  - Unit tests for transforms, datasets, determinism, and zero leakage (`tests/test_data_layer.py`).
- **Phase 2 Data Pipeline**:
  - Dataset acquisition guide (`scripts/download_data.md`) covering FaceForensics++, Celeb-DF, DFDC, and 140k Real & Fake Faces.
  - Video frame sampler with corrupt frame handling and short video tolerance (`src/data/frame_sampler.py`).
  - Face extractor with MTCNN, MediaPipe, OpenCV Haar, margin padding, and boundary clamping (`src/data/face_extractor.py`).
  - Video-level stratified data splitting with zero data leakage assertion (`src/data/split.py`).
  - Multiprocessing preprocessing CLI with resume support (`scripts/preprocess.py`).
  - Visualization script (`scripts/visualize_dataset.py`) and exploration notebook (`notebooks/01_data_exploration.ipynb`).
  - Unit test suite for data pipeline (`tests/test_data.py`).
- **Phase 1 Core Infrastructure**:
  - Project scaffolding, YAML configuration with Colab/Kaggle auto-detection (`src/utils/config.py`), deterministic seeding (`src/utils/seed.py`), checkpointing (`src/utils/checkpoint.py`), device selection, and logging.

### Fixed
- Hardened `DeepfakePredictor` against empty arrays, grayscale/RGBA inputs, missing/corrupt videos, non-positive `num_frames`/`temperature`, and multi-model Grad-CAM hook collisions (`src/inference/predictor.py`).
- Switched `GradCAM` to `register_full_backward_hook`, normalized binary 1D logits, auto-resized heatmap overlays, and returned native Python `bool` from `sanity_check()` (`src/explainability/gradcam.py`).
- Filtered `thop` profiling keys (`total_ops`, `total_params`) during checkpoint loading (`src/utils/checkpoint.py`).
- Fixed missing `plt` import in `scripts/evaluate_cross.py` and missing `Tuple` import in `scripts/evaluate.py`.

## [0.1.0] - 2026-11-21

### Added
- Initial project structure, `pyproject.toml`, `Makefile`, `configs/default.yaml`, and base utilities.
