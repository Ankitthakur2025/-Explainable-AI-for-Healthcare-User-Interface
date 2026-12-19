import logging

import streamlit as st

from demo_ui import explain, form_heading, intro, model_asset, result, show_explanation, tree_explainer

MODEL = "heart_model.pkl"
LOG = logging.getLogger(__name__)


def heart_disease_page():
    intro("01", "Heart disease model", "Run the preset from the research example or change the fictional values, then inspect how the model reached its output.")
    with st.form("heart_sample", border=True):
        form_heading("Sample inputs", "A fictional preset is filled in. Run it as-is or change the values.")
        with st.container(key="heart-profile"):
            st.markdown("#### Profile and readings")
            a, b, c = st.columns(3, gap="medium")
            age = a.number_input("Age (years)", 1, 120, 50)
            sex = b.selectbox("Sex in this dataset", ["Male", "Female"])
            bp = c.number_input("Resting blood pressure (mmHg)", 80, 220, 80)
            cholesterol = a.number_input("Cholesterol (mg/dL)", 100, 600, 100)
            sugar = b.selectbox("Fasting blood sugar above 120 mg/dL?", ["No", "Yes"])
            hr = c.number_input("Maximum heart rate (bpm)", 60, 220, 60)
        with st.container(key="heart-features"):
            st.markdown("#### Exercise and dataset features")
            a, b, c = st.columns(3, gap="medium")
            cp = a.number_input("Chest pain type (dataset code)", 0, 3, 0)
            ecg = b.number_input("Resting ECG (dataset code)", 0, 2, 0)
            angina = c.selectbox("Exercise-induced angina?", ["No", "Yes"])
            depression = a.number_input("ST depression", 0.0, 7.0, 1.0, 0.1)
            slope = b.number_input("ST slope (dataset code)", 0, 2, 0)
            vessels = c.number_input("Major vessels (dataset count)", 0, 3, 0)
            thal = a.number_input("Thalassemia (dataset code)", 1, 3, 1)
        run = st.form_submit_button("Analyze Heart Health", type="primary")

    if not run:
        return
    with st.spinner("Running the research model…"):
        try:
            import pandas as pd

            sample = pd.DataFrame([{
                "age": age, "sex": int(sex == "Male"), "cp": cp, "trestbps": bp, "chol": cholesterol,
                "fbs": int(sugar == "Yes"), "restecg": ecg, "thalach": hr, "exang": int(angina == "Yes"),
                "oldpeak": depression, "slope": slope, "ca": vessels, "thal": thal,
            }])
            model = model_asset(MODEL)
            classes = list(model.classes_)
            scores = model.predict_proba(sample)[0]
            prediction = model.predict(sample)[0]
            model_label = {0: "No heart disease", 1: "Heart disease"}[prediction]
            negative, positive = classes.index(0), classes.index(1)
        except Exception:
            LOG.exception("Heart sample prediction failed")
            st.error("The trained model could not run this example. No score was generated.")
            return
    result("Heart model scores", "Output for the submitted fictional example.",
           [("No heart disease", f"{scores[negative]:.2%}"), ("Heart disease", f"{scores[positive]:.2%}")],
           model_label=model_label)
    names = ["Age", "Sex", "Chest pain type", "Resting blood pressure", "Cholesterol", "Fasting blood sugar",
             "Resting ECG", "Maximum heart rate", "Exercise-induced angina", "ST depression", "ST slope",
             "Major vessels", "Thalassemia"]
    with st.spinner("Calculating feature contributions…"):
        try:
            base, contributions = explain(tree_explainer(MODEL), sample, names, positive)
            values = [f"{age} years", sex, cp, f"{bp} mmHg", f"{cholesterol} mg/dL", sugar, ecg,
                      f"{hr} bpm", angina, depression, slope, vessels, thal]
            show_explanation(base, contributions, "Heart disease (Class 1)", "model probability scale",
                             float(scores[positive]), feature_values=dict(zip(names, values)))
        except Exception:
            LOG.exception("Heart SHAP explanation failed")
            st.warning("The model returned scores, but its explanation could not be verified for this example.")
