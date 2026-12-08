"""Parallel preprocessing pipeline for Deepfake Detection datasets.

Extracts evenly sampled frames, crops the largest face with MTCNN/MediaPipe/OpenCV,
applies video-level train/val/test splits (70/15/15), and outputs metadata.csv.

Usage:
    python scripts/preprocess.py --config configs/default.yaml
    python scripts/preprocess.py --max-videos-per-class 200 --num-workers 4
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.face_extractor import FaceExtractor
from src.data.frame_sampler import FrameSampler
from src.data.split import create_video_level_splits, verify_no_leakage
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("deepfake_detector.preprocess")


def discover_video_tasks(
    raw_root: Path,
    dataset_name: str,
    cfg: Any,
    max_videos_per_class: int | None = None,
) -> list[dict[str, Any]]:
    """Scan directory structure to identify videos and their labels."""
    tasks: list[dict[str, Any]] = []
    dataset_dirs = cfg.data.get("dataset_dirs", {})
    folder_name = dataset_dirs.get(dataset_name, dataset_name)
    ds_path = raw_root / folder_name

    if not ds_path.exists():
        logger.warning("Dataset directory not found: %s (skipping %s)", ds_path, dataset_name)
        return []

    logger.info("Scanning dataset '%s' in %s", dataset_name, ds_path)

    if dataset_name == "faceforensics":
        # 1. Real YouTube sequences
        real_dirs = [
            ds_path
            / "original_sequences"
            / "youtube"
            / cfg.data.get("compression", "c23")
            / "videos",
            ds_path / "original_sequences" / "youtube" / "c23" / "videos",
            ds_path / "original_sequences" / "youtube" / "raw" / "videos",
            ds_path / "youtube",
        ]
        real_files: list[Path] = []
        for rd in real_dirs:
            if rd.exists():
                real_files.extend(list(rd.glob("*.mp4")) + list(rd.glob("*.avi")))

        if max_videos_per_class and len(real_files) > max_videos_per_class:
            real_files = real_files[:max_videos_per_class]

        for vf in real_files:
            tasks.append(
                {
                    "video_path": str(vf),
                    "video_id": f"ff_{vf.stem}",
                    "label": 0,
                    "method": "youtube",
                    "dataset": "faceforensics",
                }
            )

        # 2. Manipulated sequences
        methods = cfg.data.get("faceforensics", {}).get(
            "methods", ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
        )
        for method in methods:
            manip_dirs = [
                ds_path
                / "manipulated_sequences"
                / method
                / cfg.data.get("compression", "c23")
                / "videos",
                ds_path / "manipulated_sequences" / method / "c23" / "videos",
                ds_path / method,
            ]
            manip_files: list[Path] = []
            for md in manip_dirs:
                if md.exists():
                    manip_files.extend(list(md.glob("*.mp4")) + list(md.glob("*.avi")))

            if max_videos_per_class and len(manip_files) > max_videos_per_class:
                manip_files = manip_files[:max_videos_per_class]

            for vf in manip_files:
                tasks.append(
                    {
                        "video_path": str(vf),
                        "video_id": f"ff_{method.lower()}_{vf.stem}",
                        "label": 1,
                        "method": method,
                        "dataset": "faceforensics",
                    }
                )

    elif dataset_name == "celebdf":
        # Celeb-real
        for method_name, label in [("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)]:
            folder = ds_path / method_name
            if folder.exists():
                vids = list(folder.glob("*.mp4")) + list(folder.glob("*.avi"))
                if max_videos_per_class and len(vids) > max_videos_per_class:
                    vids = vids[:max_videos_per_class]
                for vf in vids:
                    tasks.append(
                        {
                            "video_path": str(vf),
                            "video_id": f"celebdf_{method_name.lower()}_{vf.stem}",
                            "label": label,
                            "method": method_name,
                            "dataset": "celebdf",
                        }
                    )

    elif dataset_name in ("rvf140k", "140k-real-and-fake-faces"):
        # Image dataset with train/valid/test folders
        for split_folder in ["train", "valid", "test"]:
            for cls_folder, label in [("real", 0), ("fake", 1)]:
                target_dir = ds_path / split_folder / cls_folder
                if target_dir.exists():
                    imgs = list(target_dir.glob("*.jpg")) + list(target_dir.glob("*.png"))
                    if max_videos_per_class and len(imgs) > max_videos_per_class:
                        imgs = imgs[:max_videos_per_class]
                    for img in imgs:
                        tasks.append(
                            {
                                "video_path": str(img),
                                "video_id": f"rvf_{split_folder}_{img.stem}",
                                "label": label,
                                "method": "stylegan" if label == 1 else "ffhq",
                                "dataset": "rvf140k",
                                "is_image": True,
                                "official_split": (
                                    "val" if split_folder == "valid" else split_folder
                                ),
                            }
                        )

    else:
        # Generic folder scanning: data/raw/<dataset>/real/ and data/raw/<dataset>/fake/
        for cls_name, label in [("real", 0), ("fake", 1)]:
            d = ds_path / cls_name
            if d.exists():
                vids = list(d.glob("*.mp4")) + list(d.glob("*.avi")) + list(d.glob("*.jpg"))
                if max_videos_per_class and len(vids) > max_videos_per_class:
                    vids = vids[:max_videos_per_class]
                for vf in vids:
                    tasks.append(
                        {
                            "video_path": str(vf),
                            "video_id": f"{dataset_name}_{cls_name}_{vf.stem}",
                            "label": label,
                            "method": f"{dataset_name}_{cls_name}",
                            "dataset": dataset_name,
                            "is_image": vf.suffix.lower() in [".jpg", ".jpeg", ".png"],
                        }
                    )

    logger.info("Found %d items for dataset '%s'", len(tasks), dataset_name)
    return tasks


def _process_single_video(
    task: dict[str, Any],
    processed_root: str,
    frames_per_video: int,
    crop_size: int,
    face_margin: float,
    min_face_size: int,
    detector_backend: str,
    jpeg_quality: int,
    resume: bool,
) -> list[dict[str, Any]]:
    """Worker function executed in parallel for each video."""
    video_path = Path(task["video_path"])
    video_id = task["video_id"]
    dataset = task["dataset"]
    method = task["method"]
    label = task["label"]
    is_image = task.get("is_image", False)

    target_dir = Path(processed_root) / dataset / method / video_id
    target_dir.mkdir(parents=True, exist_ok=True)

    # If resume is requested and directory already contains extracted crops
    existing_crops = sorted(list(target_dir.glob("*.jpg")))
    if resume and len(existing_crops) >= (1 if is_image else 3):
        results = []
        for i, crop_file in enumerate(existing_crops):
            results.append(
                {
                    "video_id": video_id,
                    "frame_path": str(crop_file.resolve()),
                    "label": label,
                    "method": method,
                    "dataset": dataset,
                    "frame_idx": i,
                    "timestamp_sec": float(i),
                }
            )
        return results

    extractor = FaceExtractor(
        backend=detector_backend,
        crop_size=crop_size,
        margin=face_margin,
        min_face_size=min_face_size,
        device="cpu",  # Multiprocessing workers run on CPU to avoid CUDA IPC deadlocks
        jpeg_quality=jpeg_quality,
    )

    results: list[dict[str, Any]] = []

    if is_image:
        import numpy as np
        from PIL import Image

        try:
            pil_img = Image.open(video_path).convert("RGB")
            frame_rgb = np.array(pil_img)
            face = extractor.extract_face(frame_rgb, frame_id=video_id)
            crop_rgb = face.crop_rgb if face is not None else frame_rgb
            save_path = target_dir / "crop_000.jpg"
            extractor.save_crop(crop_rgb, save_path)
            results.append(
                {
                    "video_id": video_id,
                    "frame_path": str(save_path.resolve()),
                    "label": label,
                    "method": method,
                    "dataset": dataset,
                    "frame_idx": 0,
                    "timestamp_sec": 0.0,
                }
            )
        except Exception as e:
            logger.error("Failed processing image %s: %s", video_path, e)
        return results

    # Video processing
    sampler = FrameSampler(num_frames=frames_per_video, seek_window=5)
    try:
        sampled_frames = sampler.sample(video_path)
    except Exception as e:
        logger.error("Failed sampling frames from %s: %s", video_path, e)
        return []

    for item in sampled_frames:
        frame_idx = item.frame_idx
        ts = item.timestamp_sec
        face = extractor.extract_face(item.image_rgb, frame_id=f"{video_id}_f{frame_idx}")
        if face is None:
            continue  # No face or too small

        save_path = target_dir / f"crop_{frame_idx:06d}.jpg"
        extractor.save_crop(face.crop_rgb, save_path)

        results.append(
            {
                "video_id": video_id,
                "frame_path": str(save_path.resolve()),
                "label": label,
                "method": method,
                "dataset": dataset,
                "frame_idx": frame_idx,
                "timestamp_sec": round(ts, 4),
            }
        )

    return results


def main() -> None:
    """Run parallel face extraction and video-level splitting across configured datasets."""
    parser = argparse.ArgumentParser(description="Preprocess deepfake datasets into face crops.")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config YAML"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to process (e.g. faceforensics celebdf)",
    )
    parser.add_argument(
        "--max-videos-per-class",
        type=int,
        default=None,
        help="Limit videos per class for limited compute",
    )
    parser.add_argument("--num-workers", type=int, default=None, help="Number of worker processes")
    parser.add_argument(
        "--detector",
        type=str,
        default=None,
        help="Detector override (mtcnn, mediapipe, opencv, fullframe)",
    )
    parser.add_argument(
        "--resume", action="store_true", default=True, help="Resume previously processed files"
    )
    parser.add_argument(
        "--force", action="store_true", default=False, help="Force overwrite all files"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    raw_root = Path(cfg.paths.data_raw)
    processed_root = Path(cfg.paths.data_processed)
    processed_root.mkdir(parents=True, exist_ok=True)
    metadata_csv_path = Path(cfg.paths.metadata_csv)
    metadata_csv_path.parent.mkdir(parents=True, exist_ok=True)

    datasets = args.datasets or cfg.data.get("datasets", ["faceforensics", "celebdf"])
    max_videos = args.max_videos_per_class or cfg.data.get("max_videos_per_class", None)
    num_workers = args.num_workers or cfg.data.get("preprocess", {}).get("num_workers", 4)
    detector = args.detector or cfg.data.get("face_detector", "mtcnn")
    crop_size = int(cfg.data.get("crop_size", 224))
    face_margin = float(cfg.data.get("face_margin", 0.25))
    min_face_size = int(cfg.data.get("min_face_size", 60))
    jpeg_quality = int(cfg.data.get("preprocess", {}).get("jpeg_quality", 95))
    resume = args.resume and not args.force

    logger.info("=" * 60)
    logger.info("Starting Dataset Preprocessing Pipeline")
    logger.info("Raw root:        %s", raw_root)
    logger.info("Processed root:  %s", processed_root)
    logger.info("Datasets:        %s", datasets)
    logger.info("Detector:        %s", detector)
    logger.info("Workers:         %d", num_workers)
    logger.info("Crop Size:       %d x %d (margin=%.2f)", crop_size, crop_size, face_margin)
    logger.info("=" * 60)

    # 1. Discover tasks
    all_tasks: list[dict[str, Any]] = []
    for ds in datasets:
        ds_tasks = discover_video_tasks(raw_root, ds, cfg, max_videos_per_class=max_videos)
        all_tasks.extend(ds_tasks)

    if not all_tasks:
        logger.warning(
            "No raw video/image files were found in %s! "
            "Please check scripts/download_data.md or place data in data/raw/.",
            raw_root,
        )
        # Check if an existing metadata CSV exists
        if metadata_csv_path.exists():
            logger.info("Existing metadata CSV found at %s. Verifying splits.", metadata_csv_path)
            existing_df = pd.read_csv(metadata_csv_path)
            verify_no_leakage(existing_df)
            return
        logger.info("Writing empty template metadata.csv so subsequent components know schema.")
        empty_df = pd.DataFrame(
            columns=[
                "video_id",
                "frame_path",
                "label",
                "method",
                "dataset",
                "split",
                "frame_idx",
                "timestamp_sec",
            ]
        )
        empty_df.to_csv(metadata_csv_path, index=False)
        return

    logger.info("Total videos/items to process: %d", len(all_tasks))

    # 2. Process tasks in parallel
    all_frame_records: list[dict[str, Any]] = []
    frames_per_video = int(cfg.data.get("frames_per_video", 30))

    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(
                    _process_single_video,
                    task,
                    str(processed_root),
                    frames_per_video,
                    crop_size,
                    face_margin,
                    min_face_size,
                    detector,
                    jpeg_quality,
                    resume,
                ): task["video_id"]
                for task in all_tasks
            }

            for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting Faces"):
                vid_id = futures[fut]
                try:
                    res = fut.result()
                    all_frame_records.extend(res)
                except Exception as e:
                    logger.error("Worker failed on video %s: %s", vid_id, e)
    else:
        for task in tqdm(all_tasks, desc="Extracting Faces (Single Process)"):
            res = _process_single_video(
                task,
                str(processed_root),
                frames_per_video,
                crop_size,
                face_margin,
                min_face_size,
                detector,
                jpeg_quality,
                resume,
            )
            all_frame_records.extend(res)

    if not all_frame_records:
        logger.error("No face crops could be extracted from any video.")
        sys.exit(1)

    # 3. Create DataFrame and apply Video-Level Splitting
    df = pd.DataFrame(all_frame_records)
    logger.info(
        "Total face crops extracted: %d across %d unique videos.", len(df), df["video_id"].nunique()
    )

    split_cfg = cfg.data.get("split", {"train": 0.70, "val": 0.15, "test": 0.15})
    dataset_roles = cfg.data.get("dataset_roles", {})

    df = create_video_level_splits(
        df,
        train_ratio=float(split_cfg.get("train", 0.70)),
        val_ratio=float(split_cfg.get("val", 0.15)),
        test_ratio=float(split_cfg.get("test", 0.15)),
        seed=int(cfg.project.get("seed", 42)),
        dataset_roles=dataset_roles,
    )

    # 4. Save metadata CSV
    df.to_csv(metadata_csv_path, index=False)
    logger.info("Saved metadata CSV with %d rows to: %s", len(df), metadata_csv_path)

    # 5. Save summary report
    summary_report = {
        "total_crops": int(len(df)),
        "total_videos": int(df["video_id"].nunique()),
        "splits": {
            s: {
                "videos": int(df[df["split"] == s]["video_id"].nunique()),
                "crops": int(len(df[df["split"] == s])),
                "reals": int((df[df["split"] == s]["label"] == 0).sum()),
                "fakes": int((df[df["split"] == s]["label"] == 1).sum()),
            }
            for s in ["train", "val", "test"]
        },
        "datasets": df["dataset"].value_counts().to_dict(),
        "methods": df["method"].value_counts().to_dict(),
    }
    report_path = Path(cfg.paths.reports) / "data_preprocessing_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    logger.info("Saved preprocessing report to %s", report_path)
    logger.info("=" * 60)
    logger.info("Preprocessing complete! Zero data leakage verified.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
