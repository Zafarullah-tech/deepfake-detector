# app/components/model_insights.py
"""Render the Model Insights tab - evaluation artefacts and metrics."""

from __future__ import annotations

from pathlib import Path

import streamlit as st


def render_model_insights_tab() -> None:
    """Display saved evaluation artefacts: ROC, confusion matrix, comparison CSV."""
    st.subheader("Model Evaluation Insights")

    reports_dir = Path("outputs/reports")
    if not reports_dir.exists():
        st.info("No evaluation reports found. Train a model first.")
        return

    # List available report JSON files
    json_files = sorted(reports_dir.glob("*.json"))
    csv_files = sorted(reports_dir.glob("*.csv"))
    png_files = sorted(reports_dir.glob("*.png"))

    if not any([json_files, csv_files, png_files]):
        st.info("No artefacts found in outputs/reports/.")
        return

    # Training summary JSONs
    if json_files:
        st.markdown("### Training Summaries")
        selected = st.selectbox("Select report", [f.name for f in json_files], key="insights_json")
        if selected:
            import json

            data = json.loads((reports_dir / selected).read_text(encoding="utf-8"))
            st.json(data)

    # CSV tables (comparison, cross-dataset)
    if csv_files:
        st.markdown("### Comparison Tables")
        for csv_path in csv_files:
            st.markdown(f"**{csv_path.name}**")
            try:
                import pandas as pd

                df = pd.read_csv(csv_path)
                st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.error(f"Could not load {csv_path.name}: {e}")

    # PNG images (confusion matrix, ROC curves)
    if png_files:
        st.markdown("### Plots")
        cols = st.columns(2)
        for i, png_path in enumerate(png_files):
            with cols[i % 2]:
                st.image(str(png_path), caption=png_path.name, use_container_width=True)
