# app/components/analyze.py
"""Render the Analyze tab - single image/video upload and inference."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import streamlit as st

from app.utils import (
    cache_report,
    download_button,
    get_max_upload_mb,
    load_predictor,
    log_usage_event,
    save_json_report,
)


def _verdict_card(label: str, confidence: float) -> None:
    """Display a colored verdict card."""
    if label == "FAKE":
        color, bg = "#ff1744", "rgba(255,23,68,0.1)"
        icon = "WARNING"
    else:
        color, bg = "#00e676", "rgba(0,230,118,0.1)"
        icon = "VERIFIED"

    st.markdown(
        f"<div style='border:2px solid {color}; background:{bg}; "
        f"border-radius:12px; padding:1.5rem; text-align:center; margin:1rem 0'>"
        f"<h2 style='color:{color}; margin:0'>{icon}</h2>"
        f"<h3 style='color:{color}; margin:0.5rem 0'>{label}</h3>"
        f"<p style='margin:0'>Confidence: <b>{confidence:.1%}</b></p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_analyze_tab() -> None:
    """Main analysis UI."""
    st.subheader("Upload an Image or Video")
    uploaded = st.file_uploader(
        "Drag and drop or click to upload",
        type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv"],
        key="analyze_uploader",
    )

    if uploaded is None:
        st.info("Upload a file to begin analysis.")
        return

    # Enforce maximum upload size to protect CPU memory on hosted tiers
    max_mb = get_max_upload_mb()
    file_size_mb = uploaded.size / (1024 * 1024)
    if file_size_mb > max_mb:
        st.error(f"File size ({file_size_mb:.1f} MB) exceeds the {max_mb} MB upload limit.")
        return

    # Save to temporary file for OpenCV / predictor ingestion (cleaned up right after inference)
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    is_video = suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}

    if is_video:
        st.video(uploaded)
    else:
        st.image(uploaded, caption="Uploaded image", use_container_width=True)

    if st.button("Analyze", type="primary", key="analyze_btn"):
        with st.spinner("Running inference..."):
            model_name = st.session_state.get("model_name", "efficientnet_b0")
            try:
                threshold = st.session_state.get("threshold", 0.5)
                predictor = load_predictor(model_name=model_name, threshold=threshold)
                predictor.threshold = threshold
                t0 = time.time()

                if is_video:
                    num_frames = st.session_state.get("num_frames", 30)
                    report = predictor.predict_video(tmp_path, num_frames=num_frames)
                else:
                    num_frames = 1
                    report = predictor.predict_image(tmp_path)

                elapsed = time.time() - t0
                report["inference_time_s"] = round(elapsed, 3)

                # Record anonymized telemetry (no filename or media bytes logged)
                log_usage_event(
                    media_type="video" if is_video else "image",
                    model_name=model_name,
                    verdict=str(report.get("verdict", "unknown")),
                    inference_time_ms=int(elapsed * 1000),
                    num_frames=num_frames,
                    status="ok",
                )

                cache_report(report)

                # Verdict
                if report.get("verdict") == "unknown" or report.get("num_faces", 0) == 0:
                    st.warning(
                        "⚠️ No faces detected in the uploaded file. Please upload an image/video with a clearly visible face."
                    )
                else:
                    label = report.get("label", "UNKNOWN")
                    confidence = report.get("confidence", 0.0)
                    _verdict_card(label, confidence)

                    # Metrics
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Fake Probability", f"{report.get('fake_prob', 0):.1%}")
                    col2.metric("Faces Detected", report.get("num_faces", "N/A"))
                    col3.metric("Inference Time", f"{elapsed:.2f}s")

                    # Per-frame chart (video)
                    if is_video and "frame_scores" in report:
                        import plotly.express as px

                        scores = report["frame_scores"]
                        fig = px.line(
                            x=list(range(len(scores))),
                            y=scores,
                            labels={"x": "Frame", "y": "Fake Probability"},
                            title="Per-Frame Fake Probability",
                        )
                        threshold = st.session_state.get("threshold", 0.5)
                        fig.add_hline(y=threshold, line_dash="dash", line_color="red")
                        st.plotly_chart(fig, use_container_width=True)

                    # Explainability: Face crops and Grad-CAM Heatmaps
                    if st.session_state.get("show_gradcam", True) and report.get("heatmaps"):
                        st.markdown("### 🔍 Explainability (Grad-CAM Heatmaps)")
                        crops = report.get("face_crops", [])
                        heatmaps = report.get("heatmaps", [])
                        for i in range(len(heatmaps)):
                            c1, c2 = st.columns(2)
                            with c1:
                                if i < len(crops):
                                    st.image(
                                        crops[i],
                                        caption=f"Face Crop #{i+1}",
                                        use_container_width=True,
                                    )
                            with c2:
                                st.image(
                                    heatmaps[i],
                                    caption=f"Grad-CAM Heatmap #{i+1}",
                                    use_container_width=True,
                                )

                # Download report
                data_url = save_json_report(report)
                download_button("Download JSON Report", data_url, "report.json")

            except Exception as e:
                log_usage_event(
                    media_type="video" if is_video else "image",
                    model_name=model_name,
                    verdict="error",
                    inference_time_ms=0,
                    status="error",
                )
                st.error(f"Analysis failed: {e}")
            finally:
                # Privacy guarantee: remove temporary upload from disk immediately
                Path(tmp_path).unlink(missing_ok=True)
