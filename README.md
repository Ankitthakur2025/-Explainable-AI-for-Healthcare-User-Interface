# Explainable AI for Healthcare

**A Streamlit research app that explains what influenced a machine learning prediction.**

[Open the live demo](https://explainable-ai-for-healthcare-user-509w.onrender.com/) · [How it works](#how-it-works) · [Run locally](#run-locally)

[![Explainable AI for Healthcare: Streamlit home screen with Heart Disease, Diabetes, General Diseases, and BMI tabs](https://raw.githubusercontent.com/Ankitthakur2025/ankit-thakur-portfolio.dev/main/assets/images/projects/XAI.png)](https://explainable-ai-for-healthcare-user-509w.onrender.com/)

*Actual Streamlit home screen. The Render instance can take time to start.*

## How it works

```mermaid
flowchart LR
    A["Sample form inputs"] --> B["Prepare features"] --> C["Model prediction"] --> D["SHAP explanation"]
```

1. Open **Heart Disease** and keep the default sample inputs.
2. Select **Analyze Heart Health**. The app prepares the input features and passes them to the trained model.
3. Scroll to the **SHAP visualization** to see which features pushed the model output up or down.

I compared **10 classifiers** for my M.Sc. dissertation and built the Streamlit interface. The app also includes diabetes and general-disease demos and a BMI calculator.

> Research prototype, not a diagnostic tool. Use synthetic or public sample inputs. SHAP explains model behavior, not medical causation.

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
