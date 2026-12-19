# Explainable AI for Healthcare

**A Streamlit research app that explains what influenced a machine learning prediction.**

[Open the live demo](https://explainable-ai-for-healthcare-user-509w.onrender.com/) · [How it works](#how-it-works) · [Run locally](#run-locally)

[![Explainable AI for Healthcare: Earlier Streamlit interface with Heart Disease, Diabetes, General Diseases, and BMI tabs](https://raw.githubusercontent.com/Ankitthakur2025/ankit-thakur-portfolio.dev/main/assets/images/projects/XAI.png)](https://explainable-ai-for-healthcare-user-509w.onrender.com/)

*Earlier version of the Streamlit interface. Open the live demo for the current layout. An idle Render service may take time to start on the first visit.*

## How it works

```mermaid
flowchart LR
    A["Sample form inputs"] --> B["Prepare features"] --> C["Model prediction"] --> D["SHAP explanation"]
```

1. From **Overview**, choose **Open Heart Disease** and keep the fictional sample inputs.
2. Select **Analyze Heart Health**. The app prepares the input features and passes them to the trained model.
3. Scroll to the **SHAP visualization** to see which features pushed the model output up or down.

I compared **10 classifiers** for my M.Sc. Computer Science dissertation at Dayalbagh Educational Institute and built the Streamlit interface. The overview loads without importing the prediction modules; each tool loads only when opened, and the heart and diabetes models load when an example is submitted. The app also includes diabetes and general-illness demos and a BMI calculator.

**Built by Ankit.**

> Research prototype, not a diagnostic tool. Use synthetic or public sample inputs. SHAP explains model behavior, not medical causation.

## Run locally

From the repository root, create and activate a Python virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run main_app.py
```

Keep the `models/` folder and the bundled diabetes background CSV in place. Use only trusted copies of the bundled serialized models.

## Code map

- [main_app.py](main_app.py): Streamlit navigation
- [heart_disease.py](heart_disease.py): heart prediction and per-prediction SHAP output
- [diabetes.py](diabetes.py) and [general_disease.py](general_disease.py): other prediction demos
- [bmi_calculator.py](bmi_calculator.py): BMI calculator
