import logging

import streamlit as st

from demo_ui import explain, form_heading, intro, model_asset, result, show_explanation, tree_explainer

MODEL = "best_model.pkl"
LOG = logging.getLogger(__name__)


def label(value):
    return str(value).replace("_", " ").strip().capitalize()


def general_disease_page():
    intro("03", "General illness model", "Choose up to five fictional symptom keywords. The classifier returns a dataset label, not a diagnosis.")
    try:
        vocabulary = list(model_asset("symptom_list.pkl"))
    except Exception:
        LOG.exception("Could not load symptom vocabulary")
        st.error("The symptom vocabulary could not load.")
        return
    preset = [name for name in ("itching", "skin_rash") if name in vocabulary]
    with st.form("illness_sample", border=True):
        form_heading("Sample inputs", "Choose up to five keywords. The example already has two selected.")
        symptoms = st.multiselect("Fictional symptom keywords", vocabulary, default=preset or vocabulary[:1],
                                  max_selections=5, format_func=label)
        run = st.form_submit_button("Analyze Health Condition", type="primary")

    if not run:
        return
    if not symptoms:
        st.warning("Choose at least one fictional symptom to run the example.")
        return
    with st.spinner("Running the research model…"):
        try:
            import pandas as pd

            selected = set(symptoms)
            model = model_asset(MODEL)
            encoder = model_asset("label_encoder.pkl")
            column_names = list(model.feature_names_in_)
            if set(column_names) != set(vocabulary):
                raise ValueError("Symptom vocabulary does not match the trained model")
            sample = pd.DataFrame([[int(name in selected) for name in column_names]], columns=column_names)
            predicted = model.predict(sample)[0]
            class_index = list(model.classes_).index(predicted)
            score = float(model.predict_proba(sample)[0, class_index])
            output = label(encoder.inverse_transform([int(predicted)])[0])
        except Exception:
            LOG.exception("General illness sample prediction failed")
            st.error("The trained model could not run this example. No score was generated.")
            return
    result("Symptom model score", "The model selected this label from its training dataset’s classes.", [
        ("Model score for this label", f"{score:.2%}"),
    ], model_label=output)
    with st.spinner("Calculating feature contributions…"):
        try:
            base, contributions = explain(tree_explainer(MODEL), sample, [label(n) for n in column_names], class_index)
            values = {label(name): "Selected" if name in selected else "Not selected" for name in column_names}
            show_explanation(base, contributions, output, "model probability scale", score, feature_values=values)
        except Exception:
            LOG.exception("General illness SHAP explanation failed")
            st.warning("The model returned a label, but its explanation could not be verified for this example.")
