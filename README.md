# Explainable AI for Healthcare

M.Sc. Computer Science dissertation project that pairs machine learning predictions with feature-level explanations. I compared 10 classifiers and built a Streamlit interface so readers can inspect which inputs influenced an individual heart disease prediction.

**[Open the live research demo](https://explainable-ai-for-healthcare-user-509w.onrender.com/)** · Python · Streamlit · SHAP

> Educational research prototype. It is not a diagnostic tool. Use only synthetic or public sample inputs.

## Quick walkthrough

1. Open **Heart Disease Prediction** and keep the sample inputs.
2. Select **Analyze Heart Health** to see the model’s prediction.
3. Scroll to **Explainable AI (SHAP) Visualization** to see how individual features moved the model output. This describes the model’s behavior, not medical causation.

[![Screenshot of the Streamlit healthcare research prototype](https://github.com/user-attachments/assets/e841392f-d48c-4fc2-a130-62ede8ac23c2)](https://explainable-ai-for-healthcare-user-509w.onrender.com/)

The Render instance can take time to start on the first visit. The screenshot above is a preview, not a screen recording.

## Run locally

From the repository root, create and activate a Python virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run main_app.py
```

Keep the `models/` and `image/` folders in place; the app refers to them by relative path. Use only trusted copies of the bundled serialized models.

## Code map

- [main_app.py](main_app.py): Streamlit navigation
- [heart_disease.py](heart_disease.py): heart prediction and per-prediction SHAP output
- [diabetes.py](diabetes.py) and [general_disease.py](general_disease.py): other prediction demos
- [bmi_calculator.py](bmi_calculator.py): BMI calculator
