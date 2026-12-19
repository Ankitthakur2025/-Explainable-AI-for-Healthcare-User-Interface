import streamlit as st

from demo_ui import form_heading, intro, result


def calculate_bmi(weight_kg, height_cm):
    return weight_kg / (height_cm / 100) ** 2


def convert_us_to_metric(feet, inches, pounds):
    return (feet * 12 + inches) * 2.54, pounds * 0.45359237


def bmi_calculator_page():
    intro("04", "BMI calculator", "Try the arithmetic with an adult fictional sample. This calculator does not use a trained model or SHAP.")
    with st.container(border=True):
        form_heading("Sample inputs", "Choose Metric or US units, then enter an adult sample’s height and weight.")
        units = st.radio("Unit system", ["Metric", "US"], horizontal=True, key="bmi_units")
        with st.form(f"bmi_{units}", border=False):
            if units == "Metric":
                a, b = st.columns(2)
                height = a.number_input("Height (cm)", 1.0, 300.0, 170.0, step=0.1)
                weight = b.number_input("Weight (kg)", 0.1, 750.0, 70.0, step=0.1)
            else:
                a, b, c = st.columns(3)
                feet = a.number_input("Height (feet)", 0, 9, 5)
                inches = b.number_input("Height (inches)", 0, 11, 10)
                pounds = c.number_input("Weight (lb)", 0.1, 1650.0, 160.0, step=0.1)
                height, weight = convert_us_to_metric(feet, inches, pounds)
            run = st.form_submit_button("Calculate BMI", type="primary")

    if not run:
        return
    if height <= 0:
        st.warning("Enter a height greater than zero.")
        return
    bmi = calculate_bmi(weight, height)
    result("Calculated BMI", "An arithmetic result for this example, not an individual health assessment.", [
        ("BMI (kg/m²)", f"{bmi:.1f}"), ("Height used", f"{height:.1f} cm"), ("Weight used", f"{weight:.1f} kg"),
    ])
    st.html("""<div class="formula-card"><strong>How this number is calculated</strong>
<p>Divide weight in kilograms by height in meters squared. US units are converted before calculation.</p></div>""")
