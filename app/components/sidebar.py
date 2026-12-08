# app/components/sidebar.py
"""Render the sidebar with model selector, threshold, and options."""

import streamlit as st


def render_sidebar() -> None:
    """Populate the Streamlit sidebar with controls."""
    with st.sidebar:
        st.header("Settings")

        model = st.selectbox(
            "Model",
            ["efficientnet_b0", "xception", "efficientnet_b0+gru", "xception+gru"],
            index=0,
            key="sidebar_model",
        )
        st.session_state.model_name = model

        threshold = st.slider(
            "Detection Threshold",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.get("threshold", 0.5),
            step=0.05,
            key="sidebar_threshold",
        )
        st.session_state.threshold = threshold

        num_frames = st.slider(
            "Frames to Sample (video)",
            min_value=5,
            max_value=60,
            value=st.session_state.get("num_frames", 30),
            step=5,
            key="sidebar_frames",
        )
        st.session_state.num_frames = num_frames

        show_gradcam = st.toggle(
            "Show Grad-CAM Heatmaps",
            value=st.session_state.get("show_gradcam", True),
            key="sidebar_gradcam",
        )
        st.session_state.show_gradcam = show_gradcam

        with st.expander("About / Ethics"):
            st.markdown(
                "This tool is for **educational and research purposes only**. "
                "Deepfake detection is probabilistic and should not be used as "
                "sole evidence in legal, journalistic, or employment decisions. "
                "Always verify results with additional sources."
            )
