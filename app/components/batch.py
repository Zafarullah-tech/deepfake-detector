# app/components/batch.py
"""Render the Batch tab - process multiple files and export CSV."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import streamlit as st

from app.utils import get_max_upload_mb, load_predictor, log_usage_event


def render_batch_tab() -> None:
    """UI for batch processing multiple images/videos."""
    st.subheader("Batch Analysis")
    st.markdown("Upload multiple files to process them and download a summary CSV.")

    uploaded_files = st.file_uploader(
        "Upload files",
        type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if not uploaded_files:
        st.info("Upload one or more files to begin batch processing.")
        return

    st.write(f"**{len(uploaded_files)} file(s) selected.**")

    if st.button("Run Batch Analysis", type="primary", key="batch_btn"):
        model_name = st.session_state.get("model_name", "efficientnet_b0")
        threshold = st.session_state.get("threshold", 0.5)
        predictor = load_predictor(model_name=model_name, threshold=threshold)
        predictor.threshold = threshold
        results = []
        progress = st.progress(0)
        status = st.empty()

        max_mb = get_max_upload_mb()
        for i, f in enumerate(uploaded_files):
            status.text(f"Processing {f.name} ({i+1}/{len(uploaded_files)})...")
            suffix = Path(f.name).suffix
            is_video = suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}

            file_size_mb = f.size / (1024 * 1024)
            if file_size_mb > max_mb:
                results.append(
                    {
                        "filename": f.name,
                        "label": "ERROR",
                        "fake_prob": "",
                        "confidence": "",
                        "num_faces": "",
                        "inference_time_s": "",
                        "error": f"Exceeds {max_mb} MB upload limit ({file_size_mb:.1f} MB)",
                    }
                )
                progress.progress((i + 1) / len(uploaded_files))
                continue

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(f.getbuffer())
                tmp_path = tmp.name

            try:
                t0 = time.time()
                if is_video:
                    num_frames = st.session_state.get("num_frames", 30)
                    report = predictor.predict_video(tmp_path, num_frames=num_frames)
                else:
                    num_frames = 1
                    report = predictor.predict_image(tmp_path)
                elapsed = round(time.time() - t0, 3)

                log_usage_event(
                    media_type="video" if is_video else "image",
                    model_name=model_name,
                    verdict=str(report.get("verdict", "unknown")),
                    inference_time_ms=int(elapsed * 1000),
                    num_frames=num_frames,
                    status="ok",
                )

                results.append(
                    {
                        "filename": f.name,
                        "label": report.get("label", "UNKNOWN"),
                        "fake_prob": round(report.get("fake_prob", 0.0), 4),
                        "confidence": round(report.get("confidence", 0.0), 4),
                        "num_faces": report.get("num_faces", "N/A"),
                        "inference_time_s": elapsed,
                        "error": "",
                    }
                )
            except Exception as e:
                log_usage_event(
                    media_type="video" if is_video else "image",
                    model_name=model_name,
                    verdict="error",
                    inference_time_ms=0,
                    status="error",
                )
                results.append(
                    {
                        "filename": f.name,
                        "label": "ERROR",
                        "fake_prob": "",
                        "confidence": "",
                        "num_faces": "",
                        "inference_time_s": "",
                        "error": str(e),
                    }
                )
            finally:
                # Privacy guarantee: remove temporary upload immediately after inference
                Path(tmp_path).unlink(missing_ok=True)

            progress.progress((i + 1) / len(uploaded_files))

        status.text("Done!")

        import pandas as pd

        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="batch_results.csv",
            mime="text/csv",
            key="batch_download",
        )
