# Dataset Guide & Splitting Protocol

This document details the datasets supported by `deepfake-detector`, directory conventions, preprocessing rules, and our zero-leakage splitting guarantee.

## Supported Datasets

Configured in `configs/default.yaml` under `data.dataset_dirs` and `data.dataset_roles`:

| Dataset Key | Directory Name | Media Type | Role in Project | Split Policy (`dataset_roles`) |
|---|---|---|---|---|
| `faceforensics` | `FaceForensics++` | Video (`.mp4`) | Primary training & in-domain validation/test (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, real `youtube`) | `split` (70/15/15 video-level) |
| `celebdf` | `Celeb-DF-v2` | Video (`.mp4`) | Cross-dataset generalization benchmark | `test_only` (100% test split) |
| `dfdc` | `DFDC` | Video (`.mp4`) | Extra training/test diversity | `split` (70/15/15 video-level) |
| `rvf140k` | `140k-real-and-fake-faces` | Image (`.jpg`/`.png`) | Extra real (`ffhq`) & GAN-generated (`stylegan`) faces | `official` (preserves official folders or falls back to video/image ID split) |
| `custom` | `custom` | Image / Video | Local demo or custom test samples | `split` |

See [`scripts/download_data.md`](../scripts/download_data.md) for dataset download instructions and raw directory structure.

## Preprocessing Pipeline (`scripts/preprocess.py`)

1. **Frame Sampling**: For videos, `FrameSampler` uniformly extracts `30` frames across `[0, total_frames - 1]`. If a target frame cannot be decoded, it searches up to `seek_window: 5` neighboring frames.
2. **Face Detection & Cropping**:
   - Frames are optionally downscaled (`detect_max_side: 960`) for faster detection while crops are sliced from the full-resolution frame.
   - `FaceExtractor` selects the largest detected face meeting `min_confidence >= 0.90` and `min_face_size >= 60` px.
   - Expands the bounding box by `face_margin: 0.25` (25% padding on each side, yielding a 1.5x box) to include chin, jawline, and blending boundaries where manipulation artifacts frequently occur.
   - Resizes crops to `299x299` JPEG (`jpeg_quality: 95`) so both EfficientNet-B0 (`224x224`) and Xception (`299x299`) load cleanly without upscaling artifacts.
   - Videos with fewer than `min_faces_per_video: 5` extracted crops are excluded from `metadata.csv`.

## Metadata Schema (`data/processed/metadata.csv`)

Each row corresponds to one extracted face crop:

| Column | Type | Description |
|---|---|---|
| `video_id` | `str` | Unique video or image identifier (grouping key for splits) |
| `frame_path` | `str` | Path to cropped face JPEG under `data/processed/` |
| `label` | `int` | Binary ground truth (`0` = Real / Authentic, `1` = Fake / Manipulated) |
| `method` | `str` | Source/manipulation method (`youtube`, `Deepfakes`, `Face2Face`, `ffhq`, `stylegan`, etc.) |
| `dataset` | `str` | Dataset identifier (`faceforensics`, `celebdf`, `rvf140k`, etc.) |
| `split` | `str` | Assigned split (`train`, `val`, `test`) |
| `frame_idx` | `int` | Original video frame index (`0` for still images) |
| `timestamp_sec` | `float` | Frame timestamp in seconds |

## Zero Data Leakage Guarantee

Splitting video datasets randomly by frame leaks subject identity, lighting, background, and compression fingerprints between train and test splits, severely inflating validation scores.

In `src/data/split.py`:
- `create_video_level_splits()` deduplicates metadata by `(video_id, dataset)` before applying `StratifiedShuffleSplit` (stratified on `method + "_" + label`).
- All frames belonging to a single `video_id` receive the exact same split assignment.
- `verify_no_leakage(df)` explicitly asserts:
  - `len(train_vids & val_vids) == 0`
  - `len(train_vids & test_vids) == 0`
  - `len(val_vids & test_vids) == 0`
- The `pytest` suite tests this invariant across both `tests/test_data.py` and `tests/test_data_layer.py`.

## Current Local Preprocessed Subset

From `outputs/reports/data_preprocessing_summary.json`, the local workspace currently contains a 60-sample smoke/benchmark subset from `rvf140k` (`30` `ffhq` real + `30` `stylegan` fake):

| Split | Videos / Images | Real (`0`) | Fake (`1`) |
|---|---|---|---|
| `train` | 42 | 21 | 21 |
| `val` | 9 | 4 | 5 |
| `test` | 9 | 5 | 4 |
| **Total** | **60** | **30** | **30** |
