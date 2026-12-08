# Model Card: Deepfake Face Detector

## Model Details

- **Model Names**:
  - `DeepfakeCNN (efficientnet_b0)`: Lightweight spatial binary classifier (`4.01M` parameters, `0.44 GFLOPs` at `224x224`).
  - `DeepfakeCNN (xception / legacy_xception)`: High-capacity spatial binary classifier (`20.81M` parameters, `9.39 GFLOPs` at `299x299`).
  - `TemporalModel (+gru / +lstm)`: Recurrent sequence head (`GRU` or `LSTM`) operating over per-frame spatial feature vectors (`1280`-D or `2048`-D).
- **Task**: Binary classification of facial images and video clips (`0 = REAL / Authentic`, `1 = FAKE / Manipulated`).
- **Explainability**: Gradient-weighted Class Activation Mapping (`Grad-CAM`) on the final convolutional layer.
- **Developers**: CS380 Deepfake Detection Team — Zafarullah Khan, Haseeb Ur Rahman, Ebadurahman Azimi (Supervised by Lec. Qasim Safeer, NUTECH Islamabad).
- **License**: MIT (code). Training datasets retain their respective research licenses.

## Intended Use

### Primary Intended Uses
- **Academic research and education** in computer vision, deep learning interpretability, and synthetic media forensics.
- **Interactive media inspection demo** illustrating confidence calibration, per-frame anomaly curves, and Grad-CAM spatial attribution.

### Out-of-Scope Uses
- **Legal, law enforcement, or judicial evidence**: Outputs are strictly probabilistic and NOT admissible as legal proof.
- **Automated content moderation without human review**: Must not be used as the sole basis to penalize, deplatform, or accuse individuals.
- **Non-facial manipulation detection**: Pipeline relies on face detection (`MTCNN`); it does not verify audio tracks, document scans, or non-human scenes.

## Training Data

Supported datasets (configured in `configs/default.yaml`):
1. **FaceForensics++ (`c23`)**: Original YouTube sequences alongside four manipulation methods (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`). Split strictly by `video_id` (70/15/15).
2. **140k Real and Fake Faces (`rvf140k`)**: Real faces (`FFHQ`) and synthetic faces (`StyleGAN`). Used in the local repository verification run (60-image balanced subset: 42 train / 9 val / 9 test).
3. **Celeb-DF-v2 & DFDC**: Designated for cross-dataset generalization evaluation (`test_only` or external benchmark).

## Evaluation Metrics & Calibration

Evaluated via `scripts/evaluate.py` and `scripts/compare_models.py`:
- **Classification Metrics**: Accuracy, Precision, Recall, F1-Score, Specificity, ROC-AUC, and Confusion Matrix counts (`TN`, `FP`, `FN`, `TP`).
- **Thresholding**: Default threshold `0.50`, with optimal operating point selection via Youden's J statistic (`TPR - FPR`) and temperature scaling support.
- **Performance Metrics**: CPU inference latency (`48.86 ms/frame` for EfficientNet-B0; `228.58 ms/frame` for Xception), throughput (`FPS`), and checkpoint size (`16.0 MB` vs `83.2 MB`).

> [!IMPORTANT]
> Checkpoints shipped or produced from small demo subsets (e.g., 60 images on CPU) exhibit near-boundary probabilities (~`0.49`–`0.52`). Production-grade accuracy requires full training on FaceForensics++ (`20+` epochs on GPU) and domain-specific threshold calibration.

## Known Failure Cases

1. **Cross-Generator Generalization Gap**: Models trained on one synthesis technique (e.g., GAN face swaps or StyleGAN) often degrade on unseen generators (e.g., modern diffusion models or unseen neural rendering pipelines).
2. **Heavy Compression & Social Media Re-encoding**: Aggressive H.264/H.265 compression or low-resolution inputs wash out subtle high-frequency blending artifacts, causing false negatives on fakes or false positives on heavily compressed real videos.
3. **Beauty Filters & Smartphone Post-Processing**: Skin smoothing, HDR tone mapping, and AI bokeh filters on modern mobile cameras can resemble synthetic texture artifacts, increasing false positive rates on authentic selfies.
4. **Extreme Pose, Occlusion & Low Light**: Side profiles, sunglasses, masks, or severe motion blur can cause `MTCNN` to miss faces or fall back to unaligned full frames.
5. **Single-Frame vs. Temporal Misalignment**: Spatial CNNs evaluate isolated crops and can miss temporal flicker; conversely, short videos with abrupt scene cuts can mislead temporal sequence models.

## Ethical & Bias Considerations

- **Demographic & Lighting Bias**: Face detection accuracy (`MTCNN`) and deepfake datasets historically skew toward specific demographics, age groups, and studio-lit celebrity footage (`Celeb-DF`, `FFHQ`). Error rates (False Positive Rate / False Negative Rate) may vary across skin tones, lighting conditions, and age brackets.
- **Dual-Use & Harassment Risk**: Misinterpreting a probabilistic false positive as proof of deception can harm individuals. The UI explicitly surfaces an ethical disclaimer and treats results as assistive signals requiring human verification.
- **Data Privacy**: Uploaded files in the Streamlit interface are processed in temporary session storage and are not permanently retained by the application.
