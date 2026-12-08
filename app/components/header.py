# app/components/header.py
"""Render the app header with product name, tagline, and model status."""

import streamlit as st


def render_header() -> None:
    """Display the top header bar."""
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(
            "<h1 style='margin-bottom:0'>Deepfake Detector</h1>"
            "<p style='color:#00e5ff; margin-top:0'>AI-Powered Face Authenticity Analysis</p>",
            unsafe_allow_html=True,
        )
    with col2:
        model_name = st.session_state.get("model_name", "efficientnet_b0")
        st.markdown(
            f"<div style='text-align:right; padding-top:1rem'>"
            f"<span style='color:#00e5ff'>Model:</span> {model_name}"
            f"</div>",
            unsafe_allow_html=True,
        )
