# Deployment Guide

This guide covers deploying the **Deepfake Face Detection** Streamlit application (`app/main.py`) so anyone can access it via a public URL.

---

## 1. Docker & Docker Compose (Recommended Portable Setup)

The container definition in [`docker/Dockerfile`](../docker/Dockerfile) uses `python:3.10-slim`, installs minimal OpenCV runtime libraries (`libgl1`, `libglib2.0-0`, `libgomp1`), installs CPU-only PyTorch wheels, runs as a non-root user (`appuser`), and includes a `/_stcore/health` `HEALTHCHECK`.

### Option A: Load Checkpoints from a Mounted Volume (Local / VPS)

```bash
# 1. Ensure checkpoints exist in outputs/checkpoints/ (e.g. efficientnet_b0_best.pt, xception_best.pt)
# 2. Build and start the container
docker compose up --build -d

# 3. Verify healthcheck and view logs
docker compose ps
docker compose logs -f deepfake-detector
```

Open `http://localhost:8501`.

### Option B: Download Checkpoints at Startup (Stateless Containers)

If you do not mount `./outputs/checkpoints`, set either environment variable so `DeepfakePredictor` downloads weights automatically on first request:

```bash
docker run -d \
  --name deepfake-detector-app \
  -p 8501:8501 \
  -e DFD_HF_REPO_ID="your-username/deepfake-detector-weights" \
  -e DFD_MAX_UPLOAD_MB=50 \
  -e TORCH_NUM_THREADS=2 \
  deepfake-detector:latest
```

Or use a direct presigned/release URL via `-e DFD_CHECKPOINT_URL="https://.../xception_best.pt"`.

---

## 2. Hugging Face Spaces (Streamlit SDK)

Hugging Face Spaces provides **free 2 vCPU / 16 GB RAM** containers, making it ideal for running PyTorch + MTCNN + EfficientNet-B0/Xception without hitting out-of-memory limits.

### Required Files in the Space Repository

```text
your-hf-space/
├── README.md                  # Contains HF Spaces YAML frontmatter (below)
├── requirements.txt           # Copy from requirements-deploy.txt (trimmed for CPU)
├── packages.txt               # System apt dependencies (libgl1, libglib2.0-0, libgomp1)
├── .streamlit/config.toml       # Theme + maxUploadSize = 50
├── configs/default.yaml
├── app/                       # main.py, styles.css, utils.py, components/
├── src/                       # Core inference, models, explainability, utils
└── outputs/reports/           # Optional benchmark CSV/JSONs for Model Insights tab
```

### Space `README.md` YAML Frontmatter

Prepend this YAML header at the very top of `README.md` in your Hugging Face Space:

```yaml
---
title: Deepfake Face Detector
emoji: 🕶️
colorFrom: blue
colorTo: cyan
sdk: streamlit
sdk_version: 1.40.0
python_version: "3.10"
app_file: app/main.py
pinned: false
license: mit
---
```

### Hosting Model Checkpoints on Hugging Face Hub with Git LFS

Never store `.pt` binaries in regular Git history. Instead, store them in a Hugging Face **Model Repository** via Git LFS:

```bash
# 1. Install Git LFS and Hugging Face CLI
git lfs install
pip install huggingface-hub

# 2. Create a model repo on huggingface.co (e.g. your-username/deepfake-detector-weights)
git clone https://huggingface.co/your-username/deepfake-detector-weights
cd deepfake-detector-weights

# 3. Track .pt checkpoint files with Git LFS
git lfs track "*.pt"
git add .gitattributes

# 4. Copy checkpoints and push
cp ../deepfake-detector/outputs/checkpoints/efficientnet_b0_best.pt .
cp ../deepfake-detector/outputs/checkpoints/xception_best.pt .
git add *.pt
git commit -m "chore: upload trained EfficientNet-B0 and Xception checkpoints"
git push
```

Then in your **Space Settings -> Variables and Secrets**, add:
- `DFD_HF_REPO_ID = your-username/deepfake-detector-weights`
- `DFD_MAX_UPLOAD_MB = 50`
- *(Optional)* `HF_TOKEN` if the weights repo is private.

### Trimmed CPU `requirements.txt` for Spaces

Copy [`requirements-deploy.txt`](../requirements-deploy.txt) and add CPU PyTorch wheels at the top so the container builds cleanly on CPU Basic:

```text
--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2.2.0
torchvision>=0.17.0
facenet-pytorch==2.6.0
# ...followed by contents of requirements-deploy.txt
```

### Expected Cold-Start Time
- **Initial Docker image build**: ~3–5 minutes.
- **Cold start (Space waking from sleep)**: ~45–90 seconds (container startup + downloading `.pt` weights + initializing `MTCNN` and `st.cache_resource`).
- **Warm inference**: ~50 ms/frame (`EfficientNet-B0`) or ~230 ms/frame (`Xception`).

---

## 3. Alternative Hosting: Streamlit Community Cloud & Render

### Option A: Streamlit Community Cloud

1. Push your repository to GitHub (ensure `packages.txt` and `requirements-deploy.txt` are included; rename/point to `requirements.txt` or configure your deploy branch with trimmed CPU dependencies).
2. In [share.streamlit.io](https://share.streamlit.io), choose **New app**:
   - **Repository**: `<your-org>/deepfake-detector`
   - **Branch**: `main`
   - **Main file path**: `app/main.py`
   - **Advanced settings -> Python version**: `3.10` or `3.11`
3. Add **Secrets** (TOML format, exposed as environment variables):
   ```toml
   DFD_HF_REPO_ID = "your-username/deepfake-detector-weights"
   DFD_MAX_UPLOAD_MB = "50"
   TORCH_NUM_THREADS = "2"
   ```
4. **Limits & Caveats**:
   - Community Cloud free containers provide **~1 GB RAM** and enforce a **200 MB** upload ceiling (capped to **50 MB** in `.streamlit/config.toml`).
   - Use **`efficientnet_b0`** (~16 MB checkpoint) rather than `xception` (~83 MB checkpoint) on 1 GB RAM tiers to avoid OOM restarts.

### Option B: Render (Docker Web Service)

1. Connect your GitHub repository to Render -> **New -> Web Service**.
2. Set **Environment** to **Docker** and **Dockerfile Path** to `docker/Dockerfile`.
   `docker/Dockerfile` automatically binds to Render's dynamic `$PORT` environment variable.
3. Configure **Environment Variables**:
   - `DFD_HF_REPO_ID` = `your-username/deepfake-detector-weights` (or `DFD_CHECKPOINT_URL`)
   - `DFD_MAX_UPLOAD_MB` = `50`
   - `OMP_NUM_THREADS` = `2`
   - `TORCH_NUM_THREADS` = `2`
4. **Instance Tier & Limits**:
   - Render's Free tier (`512 MB` RAM) is generally insufficient for PyTorch + OpenCV + MTCNN + CNN inference. Choose **Starter (2 GB RAM)** or higher.
   - Reverse-proxy request timeout is ~100 seconds; keeping video sampling to `10–15` frames ensures requests finish well before timeout.

---

## 4. CPU Performance Optimization Tips

1. **TorchScript & ONNX Export (`scripts/export_model.py`)**:
   - Export traced & frozen TorchScript graphs (`torch.jit.trace` + `torch.jit.freeze`) or ONNX graphs to remove Python dispatch overhead on CPU:
     ```bash
     python scripts/export_model.py --model efficientnet_b0 --format torchscript --checkpoint outputs/checkpoints/efficientnet_b0_best.pt
     python scripts/export_model.py --model efficientnet_b0 --format onnx --checkpoint outputs/checkpoints/efficientnet_b0_best.pt
     ```
2. **Inference Mode & CPU Thread Tuning**:
   - Set `TORCH_NUM_THREADS` and `OMP_NUM_THREADS` to match container physical vCPUs (typically `2`–`4`) to prevent thread contention.
3. **Half Precision & Quantization Caveats**:
   - On **GPU**, mixed precision (`torch.cuda.amp.autocast` FP16) speeds up `Xception` by ~2x.
   - On **CPU**, avoid `float16` (many Conv2d kernels lack native FP16 CPU implementations); instead use `bfloat16` autocast on AVX-512 CPUs or PyTorch dynamic quantization (`torch.ao.quantization.quantize_dynamic`) on `nn.Linear` / `nn.GRU` layers.
4. **Frame Count Reduction for Videos**:
   - Lower the sidebar **Frames to Sample (video)** slider from `30` to **`10`–`15`** on CPU instances. This cuts total MTCNN + CNN + Grad-CAM runtime by **2x–3x** while preserving temporal trend visibility.
   - Toggle off **Show Grad-CAM Heatmaps** during high-throughput batch runs to skip backward passes.
5. **Enforce Max-Upload Limits**:
   - Both `.streamlit/config.toml` (`maxUploadSize = 50`) and `app/utils.py` (`DFD_MAX_UPLOAD_MB=50`) reject oversized uploads before loading them into memory.

---

## 5. Post-Deployment Verification Checklist

Run these checks immediately after deploying to verify stability, accuracy, and privacy:

- [ ] **Health & Startup**: Confirm `/_stcore/health` returns HTTP `200 OK` and logs confirm checkpoint weights loaded (no `"using untrained weights"` warning).
- [ ] **Real vs. Fake Smoke Test**:
  - Upload a known **authentic** face image -> verify verdict, confidence %, and Grad-CAM overlay render cleanly.
  - Upload a known **manipulated** face image -> verify higher fake probability and Grad-CAM focal regions.
  - Upload a short `.mp4` clip (`10–15` frames) -> verify per-frame probability Plotly curve and video verdict render within timeout.
- [ ] **Error Handling Verification**:
  - Upload an oversized file (`> DFD_MAX_UPLOAD_MB`) -> verify clean user-facing error without crashing the container.
  - Upload a landscape/non-face image -> verify graceful full-frame fallback or clear warning message.
- [ ] **Memory Usage Check**:
  - Inspect RSS memory (`docker stats` or `psutil`) during idle and peak video inference; confirm memory stays below container limit (recommended `< 1.5 GB` for `efficientnet_b0`).
- [ ] **Privacy & Anonymized Usage Logging Check**:
  - Inspect `outputs/logs/usage.log` to verify anonymized operational telemetry is recorded (`ts`, `media_type`, `model`, `verdict`, `latency_ms`, `frames`, `status`).
  - Confirm **zero** uploaded media files, filenames, IPs, or personal identifiers appear in `outputs/logs/usage.log` or remain in `/tmp` (`analyze.py` and `batch.py` delete temporary upload files immediately inside `finally:` blocks).

