"""Streamlit entry point for the Deepfake Face Detection SaaS demo."""

import sys
from pathlib import Path

# Ensure the project root is on sys.path so "from app.xxx" imports work
# when Streamlit runs this file directly.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
#
# The UI follows a dark-navy design with an electric-cyan accent. All heavy
# objects (model, MTCNN, Grad-CAM) are cached via st.cache_resource to avoid
# re-loading on every interaction. The app consists of four tabs:
#
#   - Analyze: upload a single image or video, run inference, display results
#     (verdict card, probability chart, face-crop gallery with Grad-CAM,
#     top-suspicious frames, metrics).
#   - Model Insights: visualise saved evaluation artefacts (comparison CSV,
#     ROC curves, confusion matrix, cross-dataset tables).
#   - Batch: upload multiple files, process them in parallel, export CSV.
#   - About: project description, ethical disclaimer and contact info.
#
# The code is deliberately split into app/components modules to keep the
# logic tidy and to make unit-testing easier.

import streamlit as st

from app.components.about import render_about_tab
from app.components.analyze import render_analyze_tab
from app.components.batch import render_batch_tab

# Ensure the custom config is loaded -- Streamlit reads .streamlit/config.toml
# placed in the repository root. The .streamlit directory is created by the
# initial setup script (see setup_streamlit_config).
# ---------------------------------------------------------------------------
# Utility imports -- keep UI code thin.
# ---------------------------------------------------------------------------
from app.components.header import render_header
from app.components.model_insights import render_model_insights_tab
from app.components.sidebar import render_sidebar

# ---------------------------------------------------------------------------
# Streamlit page configuration -- applied before any UI calls.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Deepfake Detector SaaS",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS (styles.css) -- this file lives in the app folder.
css_path = Path(__file__).parent / "styles.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state defaults -- persistent across reruns.
# ---------------------------------------------------------------------------
if "model_name" not in st.session_state:
    st.session_state.model_name = "efficientnet_b0"
if "threshold" not in st.session_state:
    st.session_state.threshold = 0.5
if "num_frames" not in st.session_state:
    st.session_state.num_frames = 30
if "show_gradcam" not in st.session_state:
    st.session_state.show_gradcam = True
if "last_report" not in st.session_state:
    st.session_state.last_report = {}

# ---------------------------------------------------------------------------
# Render layout -- header, sidebar and main tabs.
# ---------------------------------------------------------------------------
render_header()
render_sidebar()

tab_analyze, tab_insights, tab_batch, tab_about = st.tabs(
    ["Analyze", "Model Insights", "Batch", "About"]
)

with tab_analyze:
    render_analyze_tab()

with tab_insights:
    render_model_insights_tab()

with tab_batch:
    render_batch_tab()

with tab_about:
    render_about_tab()

# ---------------------------------------------------------------------------
# Footer -- small disclaimer.
# ---------------------------------------------------------------------------
st.markdown(
    "<div class='footer'>"
    "Results are probabilistic and not admissible as legal evidence. "
    "Use responsibly."
    "</div>",
    unsafe_allow_html=True,
)
