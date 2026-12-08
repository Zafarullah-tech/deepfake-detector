# Reproducibility Checklist

Use this checklist to reproduce preprocessing, training, evaluation, and test verification deterministically.

---

## 1. Random Seeds & Determinism

Configured globally in [`configs/default.yaml`](../configs/default.yaml) and enforced by [`src/utils/seed.py`](../src/utils/seed.py):

- [x] **Global Seed**: `project.seed: 42`
- [x] **Deterministic cuDNN**: `project.deterministic: true` (`torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`)
- [x] **Python Hash Seed**: `PYTHONHASHSEED=42`
- [x] **Libraries Seeded**: Python `random`, `numpy.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`
- [x] **DataLoader Workers**: `torch.Generator().manual_seed(42)` + `seed_worker()` in [`src/data/dataloaders.py`](../src/data/dataloaders.py)
- [x] **Data Splitting Seed**: `create_video_level_splits(..., seed=42)` using stratified `StratifiedShuffleSplit` grouped strictly by `video_id`

---

## 2. Environment & Dependency Versions

Recommended environment matches `pyproject.toml` (`requires-python = ">=3.10"`) and `requirements.txt`. Exact versions verified on the local reference environment:

| Package | Reference / Minimum Spec | Notes |
|---|---|---|
| Python | `3.10+` (verified on `3.13.1`) | `environment.yml` pins `3.10` for Conda |
| `torch` | `>=2.2.0` | CPU or CUDA build |
| `torchvision` | `>=0.17.0` | Paired with `torch` |
| `timm` | `>=0.9.16` | Provides `efficientnet_b0` and `legacy_xception` |
| `facenet-pytorch` | `2.6.0` | Install with `--no-deps` on Python 3.12/3.13 |
| `albumentations` | `>=1.4.0` | Training/validation transforms |
| `opencv-python-headless` | `>=4.9.0` | Frame extraction and image I/O |
| `streamlit` | `>=1.35.0` | Web dashboard |
| `pytest` / `pytest-cov` | `>=8.2.0` / `>=5.0.0` | Verified on `9.2.0` / `7.1.0` |
| `ruff` / `black` | `>=0.4.0` / `>=24.4.0` | Verified on `0.17.6` / `26.10.1` |

---

## 3. Exact Verification Commands

Run all commands from the repository root (`deepfake-detector/`).

### A. Install & Verify Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install facenet-pytorch --no-deps
```

### B. Static Code Quality & Tests

```bash
# 1. Lint & formatting check (mirrors .github/workflows/ci.yml)
ruff check src app scripts tests
black --check src app scripts tests

# 2. Run full test suite with coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

### C. End-to-End ML Pipeline Commands

```bash
# 1. Preprocess raw datasets into 299x299 face crops + video-level 70/15/15 splits
python scripts/preprocess.py --config configs/default.yaml

# 2. Generate dataset & augmentation diagnostic figures
python scripts/visualize_dataset.py --config configs/default.yaml
python scripts/save_augmented_batch.py --config configs/default.yaml

# 3. Train EfficientNet-B0 and Xception baselines
python scripts/train_cnn.py --model efficientnet_b0 --config configs/default.yaml
python scripts/train_cnn.py --model xception --config configs/default.yaml

# 4. Evaluate on test split & compute optimal Youden's J threshold
python scripts/evaluate.py --model efficientnet_b0 --checkpoint outputs/checkpoints/efficientnet_b0_best.pt --split test
python scripts/evaluate.py --model xception --checkpoint outputs/checkpoints/xception_best.pt --split test

# 5. Cross-dataset evaluation (Celeb-DF / DFDC)
python scripts/evaluate_cross.py --checkpoint outputs/checkpoints/xception_best.pt --model xception --config configs/cross_dataset.yaml

# 6. Profile latency, FLOPs, params & generate comparison tables/charts
python scripts/compare_models.py --config configs/default.yaml

# 7. Launch Streamlit demo UI
streamlit run app/main.py
```

---

## 4. Artifact Verification Checklist

Before finalizing an experiment or release:
- [ ] `verify_no_leakage()` passes with 0 overlapping `video_id`s across `train`/`val`/`test`.
- [ ] Resolved config and training summary JSON saved under `outputs/reports/`.
- [ ] Best checkpoint saved under `outputs/checkpoints/<model>_best.pt`.
- [ ] `ruff check`, `black --check`, and `pytest` pass with 0 errors/failures.
