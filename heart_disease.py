import pickle
from pathlib import Path

import streamlit as st


@st.cache_resource
def load_heart_model():
    with (Path(__file__).parent / "models" / "heart_model.pkl").open("rb") as file:
        return pickle.load(file)


# --- Main Page ---
def heart_disease_page():
    st.title("Heart disease model")
    st.caption("Start with the fictional values below, then inspect the model output and SHAP explanation. The first analysis may take longer while the model loads.")

    col1, col2, col3 = st.columns(3)
    with col1: age = st.number_input("Age", 1, 120, 50)
    with col2: sex = st.selectbox("Sex", ["Select", "Male", "Female"], index=1)
    with col3: cp = st.number_input("Chest Pain Type (0-3)", 0, 3)
    with col1: trestbps = st.number_input("Resting BP", 80, 220)
    with col2: chol = st.number_input("Cholesterol (mg/dl)", 100, 600)
    with col3: fbs = st.number_input("Fasting Sugar >120 (1=True,0=False)", 0, 1)
    with col1: restecg = st.number_input("Resting ECG (0,1,2)", 0, 2)
    with col2: thalach = st.number_input("Max Heart Rate", 60, 220)
    with col3: exang = st.number_input("Exercise Angina (1=Yes,0=No)", 0, 1)
    with col1: oldpeak = st.number_input("ST Depression", 0.0, 7.0, 1.0, 0.1)
    with col2: slope = st.number_input("Slope (0,1,2)", 0, 2)
    with col3: ca = st.number_input("Major Vessels (0-3)", 0, 3)
    with col1: thal = st.number_input("Thalassemia (1,2,3)", 1, 3)

    if st.button("Analyze Heart Health", type="primary"):
        try:
            if sex == "Select":
                st.error("Please select a valid gender.")
                return

            import pandas as pd
            import numpy as np

            sex_numeric = 1 if sex == "Male" else 0
            input_df = pd.DataFrame([[age, sex_numeric, cp, trestbps, chol, fbs, restecg,
                                      thalach, exang, oldpeak, slope, ca, thal]],
                                    columns=['age','sex','cp','trestbps','chol','fbs','restecg',
                                             'thalach','exang','oldpeak','slope','ca','thal'])

            try:
                heart_disease_model = load_heart_model()
            except Exception:
                st.error("The trained heart model could not load. No output was generated.")
                return
            prediction = heart_disease_model.predict(input_df)[0]
            proba = heart_disease_model.predict_proba(input_df)[0]

            st.subheader("Model result")
            st.caption("These are model scores for this example, not a clinical assessment.")
            negative, positive = st.columns(2)
            negative.metric("Model score · Class 0", f"{proba[0]*100:.2f}%")
            positive.metric("Model score · Class 1", f"{proba[1]*100:.2f}%")

            st.divider()
            st.subheader("Explainable AI (SHAP) Visualization")
            st.caption("The waterfall explains the positive class. Each bar moves the model output up or down relative to its baseline.")
            import matplotlib.pyplot as plt
            import shap

            explainer = shap.TreeExplainer(heart_disease_model)
            shap_values = explainer.shap_values(input_df)

            # SHAP >=0.45 returns one trailing axis per output for multi-output models.
            positive_index = list(heart_disease_model.classes_).index(1)
            if isinstance(shap_values, list):
                safe_values = np.asarray(shap_values[positive_index])[0]
            else:
                values = np.asarray(shap_values)
                safe_values = values[0, :, positive_index] if values.ndim == 3 else values[0]
            base_values = np.atleast_1d(explainer.expected_value)
            base_value = float(base_values[positive_index] if len(base_values) > 1 else base_values[0])

            shap_explanation = shap.Explanation(
                values=safe_values,
                base_values=base_value,
                data=input_df.iloc[0],
                feature_names=input_df.columns.tolist()
            )

            st.session_state["shap_explanation"] = shap_explanation
            st.session_state["prediction"] = prediction

            # --- Waterfall Plot ---
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(shap_explanation, show=False)
            st.pyplot(fig)
            plt.close()

            # --- NEW CHART: Horizontal bar chart for Disease vs No Disease features ---
            st.subheader("Top factors for the positive class")

            shap_df = pd.DataFrame({
                'Feature': shap_explanation.feature_names,
                'Importance': np.abs(shap_explanation.values),
                'SHAP Value': shap_explanation.values
            }).sort_values(by='Importance', ascending=False)

            top_pos = shap_df[shap_df['SHAP Value'] > 0].head(5)
            top_neg = shap_df[shap_df['SHAP Value'] < 0].head(5)

            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(top_pos['Feature'], top_pos['SHAP Value'], color='#126356', label='Increases Disease Risk')
            ax.barh(top_neg['Feature'], top_neg['SHAP Value'], color='#758fcb', label='Reduces Disease Risk')
            ax.set_xlabel("SHAP Value (Impact on Model Output)", fontsize=12, color='white')
            ax.set_ylabel("Feature", fontsize=12, color='white')
            ax.set_title("Most Influential Features for Disease vs No Disease", fontsize=14, color='#126356', fontweight='bold')
            ax.legend(facecolor='#0E1117', labelcolor='white')
            ax.set_facecolor("#0E1117")
            fig.patch.set_facecolor("#0E1117")
            ax.tick_params(colors='white', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#126356')
            st.pyplot(fig)
            plt.close()
            # --- END NEW CHART ---

            # --- Text Summary ---
            st.subheader("How Features Influence the Prediction")

            exp = st.session_state["shap_explanation"]
            prediction_label = 'Heart Disease' if st.session_state["prediction"] == 1 else 'No Heart Disease'
            
            shap_df = pd.DataFrame({
                'Feature': exp.feature_names,
                'SHAP Value': exp.values,
                'Feature Value': exp.data
            })
            shap_df['Abs SHAP'] = shap_df['SHAP Value'].abs()
            shap_df = shap_df.sort_values(by='Abs SHAP', ascending=False)
            
            st.markdown(f"The model predicted **{prediction_label}**. Here's a breakdown of the most influential factors:")

            positive_impact_features = shap_df[shap_df['SHAP Value'] > 0]
            if not positive_impact_features.empty:
                st.markdown("#### Features Increasing the Likelihood of Heart Disease:")
                for _, row in positive_impact_features.head(3).iterrows():
                    st.write(f"- **{row['Feature']}** (Value: `{row['Feature Value']}`): This was a significant factor pushing the prediction towards disease.")

            negative_impact_features = shap_df[shap_df['SHAP Value'] < 0]
            if not negative_impact_features.empty:
                st.markdown("#### Features Decreasing the Likelihood of Heart Disease:")
                for _, row in negative_impact_features.head(3).iterrows():
                    st.write(f"- **{row['Feature']}** (Value: `{row['Feature Value']}`): This factor pushed the prediction away from disease.")

        except Exception as e:
            st.warning("The analysis or explanation is unavailable for this example.")


# --- Run the Page ---
if __name__ == "__main__":
    heart_disease_page()
