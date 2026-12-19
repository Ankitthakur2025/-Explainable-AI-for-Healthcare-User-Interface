import streamlit as st

st.set_page_config(
    page_title="Explainable AI for Healthcare",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
<style>
[data-testid="stMainBlockContainer"] {max-width: 72rem; padding-top: 3rem;}
.hero {
    background: linear-gradient(125deg, #103733, #195c50);
    border-radius: 1.25rem;
    padding: clamp(1.25rem, 4vw, 3rem);
    color: #fff;
}
.hero h1 {color: #fff; font-size: clamp(2rem, 5vw, 3.45rem); line-height: 1.07; margin: .5rem 0 1rem;}
.hero p {color: #dcefeb; max-width: 42rem; margin: 0;}
.hero .eyebrow {font-size: .8rem; font-weight: 700; letter-spacing: .15em;}
.result-box {background: #eaf3f0; border-left: .3rem solid #126356; border-radius: .75rem; padding: 1rem 1.25rem;}
[data-testid="stMetric"] {padding: .75rem 1rem; border: 1px solid #cbded8; border-radius: .75rem;}
@media (max-width: 600px) {[data-testid="stMainBlockContainer"] {padding-left: 1rem; padding-right: 1rem;}}
</style>
""",
    unsafe_allow_html=True,
)

PAGES = ["Overview", "Heart Disease", "Diabetes", "General Illness", "BMI Calculator"]


def open_page(name):
    st.session_state["research_page"] = name


with st.sidebar:
    st.subheader("Research demo")
    selected = st.radio("Explore", PAGES, key="research_page")
    st.divider()
    st.caption("M.Sc. Computer Science dissertation • Built by Ankit")
    st.markdown("[View source on GitHub](https://github.com/Ankitthakur2025/-Explainable-AI-for-Healthcare-User-Interface)")

if selected == "Overview":
    st.markdown(
        """
<section class="hero">
  <p class="eyebrow">M.SC. COMPUTER SCIENCE · RESEARCH DEMO</p>
  <h1>Explainable AI for Healthcare</h1>
  <p>See how sample inputs become model outputs, then explore which features influenced an individual prediction with SHAP.</p>
</section>
""",
        unsafe_allow_html=True,
    )

st.info("Academic prototype, not clinically validated. Use fictional examples only. Do not enter personal health information or use results for diagnosis or treatment.")

if selected == "Overview":
    st.subheader("Explore the demo")
    cards = (
        ("Heart Disease", "Run a sample through the heart model and inspect the SHAP waterfall."),
        ("Diabetes", "Explore the diabetes classifier and its feature contributions."),
        ("General Illness", "See how a fictional symptom set maps to a dataset label."),
        ("BMI Calculator", "Compare the metric and US unit calculators."),
    )
    for start in (0, 2):
        for column, (title, description) in zip(st.columns(2), cards[start:start + 2]):
            with column, st.container(border=True):
                st.markdown(f"#### {title}")
                st.write(description)
                st.button(
                    f"Open {title}",
                    type="primary" if title == "Heart Disease" else "secondary",
                    on_click=open_page,
                    args=(title,),
                )
    st.subheader("About the research")
    st.write(
        "I compared 10 classifiers in my M.Sc. Computer Science dissertation at "
        "Dayalbagh Educational Institute and built this Streamlit interface to "
        "explore model outputs and explanations. SHAP describes the model's behavior, "
        "not medical causation."
    )
    st.caption("Built by Ankit · Python, Streamlit and SHAP")
elif selected == "Heart Disease":
    from heart_disease import heart_disease_page

    heart_disease_page()
elif selected == "Diabetes":
    from diabetes import diabetes_page

    diabetes_page()
elif selected == "General Illness":
    from general_disease import general_disease_page

    general_disease_page()
else:
    from bmi_calculator import bmi_calculator_page

    bmi_calculator_page()
