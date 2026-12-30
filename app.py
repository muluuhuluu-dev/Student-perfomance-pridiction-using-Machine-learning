"""Streamlit interface for the student final-score prediction demo."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "student_score_model.joblib"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.write("Estimate a student's final score from study and learning indicators.")
st.caption("Educational demo only. The included dataset is synthetic and predictions are not real academic decisions.")

if not MODEL_PATH.exists():
    st.warning("Model file not found. Run `python train_model.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]

with st.form("prediction_form"):
    c1, c2 = st.columns(2)
    with c1:
        study = st.slider("Study hours per day", 0.5, 8.0, 3.5, 0.5)
        attendance = st.slider("Attendance (%)", 45, 100, 80)
        previous = st.slider("Previous score", 0, 100, 65)
    with c2:
        sleep = st.slider("Sleep hours per night", 4.0, 9.5, 7.0, 0.5)
        assignments = st.slider("Assignment completion (%)", 30, 100, 75)
    submitted = st.form_submit_button("Predict final score")

if submitted:
    sample = pd.DataFrame([{
        "study_hours_per_day": study,
        "attendance_percent": attendance,
        "previous_score": previous,
        "sleep_hours": sleep,
        "assignment_completion_percent": assignments
    }])
    prediction = float(model.predict(sample)[0])
    prediction = max(0.0, min(100.0, prediction))
    st.metric("Estimated final score", f"{prediction:.1f} / 100")
    if prediction >= 80:
        st.success("Estimated performance band: High")
    elif prediction >= 60:
        st.info("Estimated performance band: متوسط / Moderate")
    else:
        st.warning("Estimated performance band: Needs support")
