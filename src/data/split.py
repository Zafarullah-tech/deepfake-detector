"""Video-level dataset splitting with stratification and zero data leakage.

Ensures that all frames from a given video (or identity) strictly belong to
a single split (train, val, or test), stratified by label and manipulation method.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

logger = logging.getLogger("deepfake_detector.data.split")


def create_video_level_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    dataset_roles: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Assign train/val/test splits strictly at the video level.

    Args:
        df: Metadata DataFrame with columns ['video_id', 'label', 'method', 'dataset'].
        train_ratio: Fraction of videos for training (default 0.70).
        val_ratio: Fraction of videos for validation (default 0.15).
        test_ratio: Fraction of videos for testing (default 0.15).
        seed: Random seed for reproducibility.
        dataset_roles: Optional dict mapping dataset name to role ('split', 'test_only', 'official').

    Returns:
        DataFrame with updated 'split' column ('train', 'val', or 'test').

    Raises:
        AssertionError: If any video appears in more than one split (data leakage check).
    """
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-3):
        raise ValueError(f"Split ratios must sum to 1.0, got: {total}")

    df = df.copy()
    if "split" not in df.columns:
        df["split"] = "unassigned"

    dataset_roles = dataset_roles or {}

    # Unique videos dataframe
    video_df = (
        df[["video_id", "dataset", "method", "label"]]
        .drop_duplicates(subset=["video_id", "dataset"])
        .reset_index(drop=True)
    )

    video_split_map: dict[str, str] = {}

    # Process each dataset according to its role
    for dataset_name, group in video_df.groupby("dataset"):
        role = dataset_roles.get(str(dataset_name), "split")

        if role == "test_only":
            # Cross-dataset evaluation: all videos go to test
            for vid in group["video_id"]:
                video_split_map[vid] = "test"
            logger.info(
                "Dataset '%s' role is 'test_only' -> %d videos assigned to test",
                dataset_name,
                len(group),
            )
            continue

        if (
            role == "official"
            and "split" in df.columns
            and (df[df["dataset"] == dataset_name]["split"] != "unassigned").all()
        ):
            # Keep pre-existing official splits
            logger.info("Dataset '%s' using pre-existing official splits", dataset_name)
            continue

        # Stratified video-level splitting
        # Create stratification key from method and label
        strat_key = group["method"].astype(str) + "_" + group["label"].astype(str)
        counts = strat_key.value_counts()
        rare_classes = counts[counts < 2].index

        # For rare combinations (< 2 videos), assign deterministically
        normal_mask = ~strat_key.isin(rare_classes)
        normal_group = group[normal_mask].reset_index(drop=True)
        rare_group = group[~normal_mask].reset_index(drop=True)

        assigned_splits: dict[str, str] = {}

        if len(normal_group) > 0:
            norm_key = strat_key[normal_mask].reset_index(drop=True)
            # Step 1: Train vs (Val + Test)
            temp_ratio = val_ratio + test_ratio
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=temp_ratio, random_state=seed)
            train_idx, temp_idx = next(sss1.split(normal_group, norm_key))

            for idx in train_idx:
                assigned_splits[normal_group.iloc[idx]["video_id"]] = "train"

            # Step 2: Split temp into Val and Test (50/50 if val_ratio == test_ratio)
            temp_sub = normal_group.iloc[temp_idx].reset_index(drop=True)
            temp_key = norm_key.iloc[temp_idx].reset_index(drop=True)
            test_share_of_temp = test_ratio / temp_ratio

            # Check if temp has enough samples per class for second stratified split
            temp_counts = temp_key.value_counts()
            if (temp_counts >= 2).all() and len(temp_sub) >= 2:
                sss2 = StratifiedShuffleSplit(
                    n_splits=1, test_size=test_share_of_temp, random_state=seed
                )
                val_sub_idx, test_sub_idx = next(sss2.split(temp_sub, temp_key))
                for idx in val_sub_idx:
                    assigned_splits[temp_sub.iloc[idx]["video_id"]] = "val"
                for idx in test_sub_idx:
                    assigned_splits[temp_sub.iloc[idx]["video_id"]] = "test"
            else:
                # Fallback simple split if counts are too low
                n_val = int(round(len(temp_sub) * (val_ratio / temp_ratio)))
                for i, vid in enumerate(temp_sub["video_id"]):
                    assigned_splits[vid] = "val" if i < n_val else "test"

        # Assign rare videos deterministically
        for i, row in rare_group.iterrows():
            target = "train" if (i % 3 == 0) else ("val" if (i % 3 == 1) else "test")
            assigned_splits[row["video_id"]] = target

        video_split_map.update(assigned_splits)

    # Apply mapping to full dataframe
    for vid, split_name in video_split_map.items():
        mask = df["video_id"] == vid
        df.loc[mask, "split"] = split_name

    # STRICT ASSERTION: Verify Zero Data Leakage Across Splits
    verify_no_leakage(df)

    # Log distribution summary
    summary = df.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0)
    logger.info("Split summary by dataset/label:\n%s", summary)

    return df


def verify_no_leakage(df: pd.DataFrame) -> None:
    """Asserts that no video appears in more than one split."""
    train_vids: set[str] = set(df[df["split"] == "train"]["video_id"])
    val_vids: set[str] = set(df[df["split"] == "val"]["video_id"])
    test_vids: set[str] = set(df[df["split"] == "test"]["video_id"])

    train_val_overlap = train_vids & val_vids
    assert len(train_val_overlap) == 0, (
        f"DATA LEAKAGE DETECTED! {len(train_val_overlap)} video(s) appear in both train and val splits: "
        f"{list(train_val_overlap)[:5]}"
    )

    train_test_overlap = train_vids & test_vids
    assert len(train_test_overlap) == 0, (
        f"DATA LEAKAGE DETECTED! {len(train_test_overlap)} video(s) appear in both train and test splits: "
        f"{list(train_test_overlap)[:5]}"
    )

    val_test_overlap = val_vids & test_vids
    assert len(val_test_overlap) == 0, (
        f"DATA LEAKAGE DETECTED! {len(val_test_overlap)} video(s) appear in both val and test splits: "
        f"{list(val_test_overlap)[:5]}"
    )

    logger.info(
        "Zero data leakage verified: Train=%d videos, Val=%d videos, Test=%d videos.",
        len(train_vids),
        len(val_vids),
        len(test_vids),
    )
