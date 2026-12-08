# app/components/about.py
"""Render the About tab - project info and ethics statement."""

import streamlit as st


def render_about_tab() -> None:
    """Display project description, architecture, ethics and credits."""
    st.subheader("About Deepfake Detector")

    st.markdown("""
        **Deepfake Detector** is an AI-powered tool for detecting manipulated face images
        and videos using deep learning. It was built as a university project for
        CS380 - Artificial Neural Networks & Deep Learning.

        ### How It Works
        1. **Face Detection** - MTCNN or MediaPipe detects and crops faces.
        2. **Spatial Model** - EfficientNet-B0 or Xception classifies each face crop as real or fake.
        3. **Temporal Model** - GRU processes per-frame features for video-level predictions.
        4. **Output** - Verdict, confidence score, per-frame probability chart, and Grad-CAM heatmap.

        ### Models
        | Model | Type | Speed | Accuracy |
        |---|---|---|---|
        | EfficientNet-B0 | CNN (Spatial) | Fast | Good |
        | Xception | CNN (Spatial) | Slow | Better |
        | EfficientNet-B0 + GRU | CNN + RNN (Temporal) | Medium | Good |
        | Xception + GRU | CNN + RNN (Temporal) | Slow | Best |

        ### Datasets Used
        - **FaceForensics++** - Training and validation
        - **Celeb-DF** - Cross-dataset testing
        - **140k Real and Fake Faces** - Additional training data

        ### Ethics & Responsible Use
        > [!WARNING]
        > This tool is for **educational and research purposes only**.
        > Results are probabilistic and should not be used as sole evidence in
        > legal, journalistic, employment, or any high-stakes decision-making contexts.
        > Always verify results with domain experts and multiple sources.

        Deepfake detection technology can be misused to:
        - Falsely discredit authentic media
        - Create a false sense of security about manipulated content
        - Perpetuate bias if models perform unevenly across demographics

        ### Team
        - Computer Science Department
        - BS Artificial Intelligence - Year 3, Semester 5

        ### Tech Stack
        Python, PyTorch, timm, OpenCV, MTCNN, Streamlit, Plotly, Albumentations
        """)
