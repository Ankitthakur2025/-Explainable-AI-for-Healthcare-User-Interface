from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Explainable AI for Healthcare | Ankit", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
st.html(Path(__file__).with_name("interface.css"))

PAGES = ["Overview", "Heart Disease", "Diabetes", "General Illness", "BMI Calculator"]
MODULES = (
    ("01", "Heart Disease", "MODEL + SHAP", "See how a sample’s features move the heart model’s output."),
    ("02", "Diabetes", "MODEL + SHAP", "Explore a sample classification and the features behind it."),
    ("03", "General Illness", "SYMPTOM CLASSIFIER", "Map fictional symptoms to a dataset label and inspect the explanation."),
    ("04", "BMI Calculator", "METRIC + US UNITS", "Compare an adult sample’s BMI calculation in either unit system."),
)


def open_page(name):
    st.session_state["research_page"] = name


st.html("""
<div class="masthead">
  <div class="brand"><span class="brand-icon" aria-hidden="true">✳</span><div><strong>Explainable AI</strong><small>Healthcare research demo</small></div></div>
  <span class="masthead-note">M.Sc. Computer Science · Ankit</span>
</div>
""")
with st.container(key="research-nav"):
    selected = st.radio("Research demo navigation", PAGES, key="research_page", horizontal=True, label_visibility="collapsed")

if selected == "Overview":
    st.html("""
    <section class="research-hero" aria-labelledby="hero-heading">
      <div class="hero-copy">
        <div class="eyebrow"><span></span> M.SC. DISSERTATION PROJECT</div>
        <h1 id="hero-heading">See what drives a model’s prediction.</h1>
        <p>Explore how a healthcare model turns fictional inputs into a result, then use SHAP to see what moved the output up or down.</p>
        <div class="hero-tags"><span>Python</span><span>Streamlit</span><span>SHAP</span></div>
      </div>
      <figure class="feature-preview">
        <figcaption><div><small>FEATURE IMPACT</small><strong>How to read a SHAP chart</strong></div><span>ILLUSTRATIVE</span></figcaption>
        <div class="impact-chart" role="img" aria-label="Illustrative chart: two features push the model output higher and two push it lower. No patient data.">
          <span>Feature A</span><div class="axis"><i class="up" style="--bar:42%"></i></div>
          <span>Feature B</span><div class="axis"><i class="down" style="--bar:30%"></i></div>
          <span>Feature C</span><div class="axis"><i class="up" style="--bar:25%"></i></div>
          <span>Feature D</span><div class="axis"><i class="down" style="--bar:17%"></i></div>
        </div>
        <div class="impact-legend"><span><i></i> Lowers output</span><span><i></i> Raises output</span></div>
      </figure>
    </section>
    """)
    with st.container(key="overview-cta"):
        st.button("Try the heart demo →", type="primary", on_click=open_page, args=("Heart Disease",))
    st.html("""
    <section class="research-facts" aria-label="Project in brief">
      <div><strong>10</strong><span>classifiers compared in the dissertation</span></div>
      <div><strong>03</strong><span>model exploration demos</span></div>
      <div><strong>SHAP</strong><span>individual prediction explanations</span></div>
    </section>
    """)

st.html("""
<aside class="research-notice"><strong>For research and education only.</strong> Use fictional inputs. This prototype is not clinically validated and is not for diagnosis or treatment.</aside>
""")

if selected == "Overview":
    st.html("""
    <div class="section-heading"><span class="section-kicker">INTERACTIVE LAB</span><h2>Choose a demo</h2><p>Start with sample inputs, run the model, and look at the features that influenced its output.</p></div>
    """)
    for start in (0, 2):
        for column, (number, title, category, description) in zip(st.columns(2, gap="medium"), MODULES[start:start + 2]):
            with column, st.container(border=True, key=f"module-{number}"):
                st.html(f'<div class="module-meta"><span>{number}</span><small>{category}</small></div><h3>{title}</h3><p class="module-description">{description}</p>')
                st.button(f"Open {title} →", on_click=open_page, args=(title,))
    st.html("""
    <section class="research-about">
      <span class="section-kicker">THE RESEARCH</span>
      <h2>From model evaluation to explanation</h2>
      <p>I compared 10 classifiers in my M.Sc. Computer Science dissertation at Dayalbagh Educational Institute and built this interface to make their outputs easier to explore. SHAP explains the model’s behavior, not medical causation.</p>
    </section>
    """)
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

st.html("""
<footer class="research-footer"><span>Built by <strong>Ankit</strong></span><a href="https://github.com/Ankitthakur2025/-Explainable-AI-for-Healthcare-User-Interface">View source on GitHub ↗</a></footer>
""")
