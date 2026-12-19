import logging

import streamlit as st

from demo_ui import explain, form_heading, intro, model_asset, result, show_explanation, tree_explainer

MODEL = "best_diabetes_model.pkl"
LOG = logging.getLogger(__name__)
LABELS = {
    "gender": "Gender", "age": "Age", "hypertension": "Hypertension history",
    "heart_disease": "Heart disease history", "smoking_history": "Smoking history", "bmi": "BMI",
    "HbA1c_level": "HbA1c", "blood_glucose_level": "Blood glucose",
}


def diabetes_page():
    intro("02", "Diabetes model", "Use the fictional preset to compare the two model scores and see which features moved the output.")
    with st.form("diabetes_sample", border=True):
        form_heading("Sample inputs", "Start with the fictional preset or change the sample readings.")
        a, b = st.columns(2)
        gender = a.selectbox("Gender in this dataset", ["Female", "Male", "Other"])
        age = b.number_input("Age (years)", 1, 120, 30)
        hypertension = a.selectbox("Hypertension history", ["No", "Yes"])
        heart = b.selectbox("Heart disease history", ["No", "Yes"])
        smoking = a.selectbox("Smoking history", ["never", "former", "current", "not current", "ever", "No Info"])
        bmi = b.number_input("Body mass index (kg/m²)", 10.0, 70.0, 25.0, step=0.1)
        hba1c = a.number_input("HbA1c (%)", 3.0, 15.0, 5.5, step=0.1)
        glucose = b.number_input("Blood glucose (mg/dL)", 50, 400, 120)
        run = st.form_submit_button("Analyze Diabetes Risk", type="primary")

    if not run:
        return
    with st.spinner("Running the research model…"):
        try:
            import pandas as pd

            sample = pd.DataFrame([{
                "gender": gender, "age": float(age), "hypertension": int(hypertension == "Yes"),
                "heart_disease": int(heart == "Yes"), "smoking_history": smoking, "bmi": float(bmi),
                "HbA1c_level": float(hba1c), "blood_glucose_level": float(glucose),
            }])
            model = model_asset(MODEL)
            scores = model.predict_proba(sample)[0]
            prediction = model.predict(sample)[0]
            model_label = {0: "No diabetes", 1: "Diabetes"}[prediction]
            negative, positive = list(model.classes_).index(0), list(model.classes_).index(1)
        except Exception:
            LOG.exception("Diabetes sample prediction failed")
            st.error("The trained model could not run this example. No score was generated.")
            return
    result("Diabetes model scores", "Output for the submitted fictional example.",
           [("No diabetes", f"{scores[negative]:.2%}"), ("Diabetes", f"{scores[positive]:.2%}")],
           model_label=model_label)
    with st.spinner("Calculating feature contributions…"):
        try:
            preprocessor = model.named_steps["preprocessor"]
            classifier = model.named_steps["classifier"]
            transformed = preprocessor.transform(sample)
            names = [LABELS.get(n.split("__", 1)[-1], n) for n in preprocessor.get_feature_names_out()]
            explainer = tree_explainer(MODEL, pipeline=True)
            base, contributions = explain(explainer, transformed, names, positive)
            margin = float(classifier.predict(transformed, output_margin=True)[0])
            values = {
                "Gender": gender, "Age": f"{age} years", "Hypertension history": hypertension,
                "Heart disease history": heart, "Smoking history": smoking, "BMI": f"{bmi:.1f} kg/m²",
                "HbA1c": f"{hba1c:.1f}%", "Blood glucose": f"{glucose:.0f} mg/dL",
            }
            show_explanation(base, contributions, "Diabetes (Class 1)", "raw model score (log-odds, not a percentage)",
                             margin, feature_values=values)
        except Exception:
            LOG.exception("Diabetes SHAP explanation failed")
            st.warning("The model returned scores, but its explanation could not be verified for this example.")
