"""
Streamlit frontend for the Advanced AI Medical Intelligence Platform.

Run with:
    streamlit run frontend/streamlit_app.py

Expects the FastAPI backend to be running (default http://localhost:8000).
Configure a different backend URL via the API_BASE_URL env var.
"""
import base64
import io
import os

import requests
import streamlit as st
from PIL import Image

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Medical Intelligence Platform", page_icon="🩺", layout="wide")

st.title("🩺 Advanced AI Medical Intelligence Platform")
st.caption(
    "Deep-learning image classification • Grad-CAM explainability • "
    "LLM-assisted draft reporting. **For demonstration/educational use only — "
    "not a certified medical device.**"
)

tab_predict, tab_history = st.tabs(["🔍 New Prediction", "🗂 Prediction History"])

with tab_predict:
    col_input, col_output = st.columns([1, 1.4])

    with col_input:
        st.subheader("1. Upload an image")
        uploaded = st.file_uploader("Medical image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        patient_context = st.text_area(
            "Optional clinical context",
            placeholder="e.g. 45-year-old, persistent cough, 3 days of fever...",
        )
        want_report = st.checkbox("Generate LLM-assisted draft report", value=True)

        if uploaded:
            st.image(uploaded, caption="Uploaded image", use_container_width=True)

        run = st.button("Run Analysis", type="primary", disabled=uploaded is None)

    with col_output:
        st.subheader("2. Results")
        if run and uploaded is not None:
            with st.spinner("Running model inference + Grad-CAM..."):
                files = {"file": (uploaded.name, uploaded.getvalue())}
                data = {
                    "patient_context": patient_context,
                    "generate_llm_report": str(want_report).lower(),
                }
                try:
                    resp = requests.post(f"{API_BASE_URL}/predict", files=files, data=data, timeout=120)
                    resp.raise_for_status()
                    result = resp.json()
                except Exception as e:
                    st.error(f"Request failed: {e}")
                    result = None

            if result:
                pred = result["predicted_class"]
                conf = result["confidence"] * 100
                color = "red" if pred.upper() not in ("NORMAL",) else "green"

                st.markdown(f"### Prediction: :{color}[{pred}]  ({conf:.1f}% confidence)")

                probs = result["class_probabilities"]
                st.bar_chart(probs)

                st.markdown("#### Grad-CAM Explainability Overlay")
                gradcam_bytes = base64.b64decode(result["gradcam_overlay_base64"])
                gradcam_img = Image.open(io.BytesIO(gradcam_bytes))
                st.image(gradcam_img, caption="Regions influencing the model's decision",
                          use_container_width=True)

                if result.get("llm_report"):
                    st.markdown("#### 📝 AI-Assisted Draft Report")
                    st.info(result["llm_report"])

                st.caption(f"Record ID #{result['id']} — saved to prediction history.")

with tab_history:
    st.subheader("Past Predictions")
    limit = st.slider("Number of records to show", 5, 100, 20)
    if st.button("Refresh history"):
        st.rerun()

    try:
        resp = requests.get(f"{API_BASE_URL}/history", params={"limit": limit}, timeout=30)
        resp.raise_for_status()
        history = resp.json()
    except Exception as e:
        st.error(f"Could not fetch history: {e}")
        history = []

    if not history:
        st.write("No predictions yet — run an analysis in the first tab.")
    else:
        for item in history:
            with st.expander(
                f"#{item['id']} — {item['predicted_class']} "
                f"({item['confidence']*100:.1f}%) — {item['created_at']}"
            ):
                st.json(item["class_probabilities"])
                if item.get("llm_report"):
                    st.write(item["llm_report"])
                if st.button(f"View Grad-CAM for #{item['id']}", key=f"view_{item['id']}"):
                    try:
                        r2 = requests.get(f"{API_BASE_URL}/history/{item['id']}", timeout=30)
                        r2.raise_for_status()
                        detail = r2.json()
                        if detail.get("gradcam_overlay_base64"):
                            img = Image.open(io.BytesIO(base64.b64decode(detail["gradcam_overlay_base64"])))
                            st.image(img, use_container_width=True)
                    except Exception as e:
                        st.error(f"Could not load detail: {e}")
