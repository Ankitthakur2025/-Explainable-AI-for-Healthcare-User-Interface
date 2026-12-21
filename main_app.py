from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Explainable AI for Healthcare | Ankit", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
st.html(Path(__file__).with_name("interface.css"))

PAGES = ["Overview", "Heart Disease", "Diabetes", "General Illness", "BMI Calculator", "About"]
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
  <div class="brand"><span class="brand-icon" aria-hidden="true"></span><div><strong>Explainable AI</strong><small>Healthcare research demo</small></div></div>
  <span class="masthead-note"><span class="masthead-dot"></span> M.Sc. Research · Ankit</span>
</div>
""")
with st.container(key="research-nav"):
    selected = st.radio("Research demo navigation", PAGES, key="research_page", horizontal=True, label_visibility="collapsed")

if selected == "Overview":
    with st.container(key="lab-hero"):
        narrative, preview = st.columns([1.12, 1], gap="large", vertical_alignment="center")
        with narrative:
            st.html("""
            <div class="hero-copy">
              <div class="lab-brow"><span></span> RESEARCH LAB · BY ANKIT</div>
              <h1>Explainable AI<br><em>for Healthcare</em></h1>
              <p>Explore how a machine learning model reaches a prediction, and see which inputs move its score up or down.</p>
              <div class="lab-tags"><span>Python</span><span>Streamlit</span><span>SHAP</span></div>
            </div>
            """)
            st.button("Run the heart demo →", type="primary", on_click=open_page, args=("Heart Disease",))
        with preview:
            st.html("""
            <figure class="example-card" aria-labelledby="example-heading">
              <figcaption><span>DEMO PREVIEW</span><span>FICTIONAL CASE</span></figcaption>
              <div class="example-overview">
                <div><p class="example-kicker">HEART MODEL OUTPUT</p><strong id="example-heading">No heart disease</strong>
                  <span class="example-accessory">Model label, not a diagnosis</span></div>
                <div class="score-ring" aria-hidden="true"><span>55<small>%</small></span></div>
              </div>
              <div class="example-scores"><span><i></i> No heart disease <b>55%</b></span><span><i></i> Heart disease <b>45%</b></span></div>
              <div class="example-note"><span class="example-insight-icon" aria-hidden="true">↗</span><div><b>What influenced the result?</b><span>Explore the factors with SHAP in the demo.</span></div></div>
            </figure>
            """)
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
    <div class="section-heading"><span class="section-kicker">INTERACTIVE LAB</span><h2>Choose a demo</h2><p>Pick a sample and inspect its output. The three model demos include SHAP; BMI is a formula-based calculator.</p></div>
    """)
    for start in (0, 2):
        for column, (number, title, category, description) in zip(st.columns(2, gap="medium"), MODULES[start:start + 2]):
            with column, st.container(border=True, key=f"module-{number}"):
                st.html(f'<div class="module-meta"><span class="module-icon module-icon-{number}" aria-hidden="true"></span><small>{category}</small></div><h3>{title}</h3><p class="module-description">{description}</p>')
                st.button(f"Explore {title} →", on_click=open_page, args=(title,), width="stretch")
    st.html("""
    <section class="research-about">
      <div class="method-stages" aria-label="Research workflow"><span>01 · Evaluate</span><span>02 · Predict</span><span>03 · Explain</span></div>
      <span class="section-kicker">THE RESEARCH</span>
      <h2>From model evaluation to explanation</h2>
      <p>I compared 10 classifiers in my M.Sc. Computer Science dissertation at Dayalbagh Educational Institute and built this interface to make their outputs easier to explore. SHAP explains the model’s behavior, not medical causation.</p>
    </section>
    """)
    st.button("About this project →", on_click=open_page, args=("About",))
elif selected == "About":
    st.html("""
    <style>
      .about-case {display:grid; gap:clamp(.9rem,2.3vw,1.5rem); margin:.35rem 0 .9rem;}
      .about-case .about-hero {display:grid; grid-template-columns:minmax(0,1.45fr) minmax(0,.75fr); align-items:center; gap:clamp(1.25rem,3vw,2.5rem); padding:clamp(1.25rem,4vw,3rem); border-radius:1.35rem; background:radial-gradient(ellipse at 96% 5%,#176456 0%,transparent 56%),#112d3c; color:#f4fffc;}
      .about-case .about-hero h1 {color:#fff; font-size:clamp(2.1rem,5vw,3.65rem); line-height:1.04; letter-spacing:-.055em; padding:0; margin:.65rem 0 .85rem; max-width:16ch;}
      .about-case .about-hero p {color:#e2f3ed; max-width:55ch; margin:.5rem 0; line-height:1.65;}
      .about-case .about-hero .section-kicker {color:#a2f2d8;}
      .about-case .about-byline {font-size:.9rem; padding-top:.65rem;}
      .about-case .about-brief {border:1px solid #87c5b367; background:#0d2933a8; border-radius:1rem; padding:clamp(.85rem,2.4vw,1.4rem);}
      .about-case .about-brief dl {margin:.55rem 0 0;}
      .about-case .about-brief dl div {display:grid;grid-template-columns:minmax(4.5rem,auto) 1fr;align-items:center;gap:.85rem; padding:.65rem 0;border-bottom:1px solid #beeada34;}
      .about-case .about-brief dl div:last-child {border-bottom:0;padding-bottom:.15rem;}
      .about-case .about-brief dt,.about-case .about-brief dd {margin:0;}
      .about-case .about-brief dt {color:#9cebd1; font-size:1.3rem;font-weight:780;letter-spacing:-.04em;}
      .about-case .about-brief dd {color:#effaf6; font-size:.9rem; line-height:1.4;}
      .about-case .about-panel {border:1px solid #d5e2e0; border-radius:1rem; background:#fff; padding:clamp(1rem,2.8vw,1.5rem);}
      .about-case .about-panel h2 {color:#153b3b; letter-spacing:-.03em; font-size:clamp(1.22rem,2.4vw,1.55rem); padding:0; margin:0 0 .6rem;}
      .about-case .about-panel p {color:#36556a; margin:.25rem 0 0; line-height:1.55;}
      .about-case .about-flow {padding:.1rem 0;}
      .about-case .about-steps {list-style:none; padding:0; margin:.9rem 0 0; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.85rem;}
      .about-case .about-steps li {min-width:0; margin:0; border:1px solid #d5e2e0; border-radius:1rem; padding:1rem 1.1rem; background:#f4f9f6;}
      .about-case .about-steps li:nth-child(2) {background:#f1f7fb;}
      .about-case .about-steps li:nth-child(3) {background:#f5f5fa;}
      .about-case .about-steps h3 {color:#153b3b; font-size:1.04rem; padding:0; margin:.5rem 0 .3rem;}
      .about-case .about-details {display:grid; grid-template-columns:minmax(0,1.15fr) minmax(0,1fr); gap:clamp(.9rem,2.3vw,1.5rem);}
      .about-case .about-reading {padding:0; list-style:none; margin:.55rem 0 0; color:#36556a; line-height:1.55;}
      .about-case .about-reading li {margin:0; padding:.55rem 0; border-top:1px solid #e2ece8;}
      .about-case .about-reading strong {color:#153b3b;}
      .about-case .about-limit {border-left:4px solid #936319; background:#fff8e9;}
      @media(max-width:760px) { .about-case .about-hero,.about-case .about-steps,.about-case .about-details {grid-template-columns:minmax(0,1fr);} }
    </style>
    <div class="about-case">
      <section class="about-hero" aria-labelledby="about-heading">
        <div>
        <span class="section-kicker">ABOUT THE PROJECT · M.SC. COMPUTER SCIENCE</span>
        <h1 id="about-heading">What drives a model’s prediction?</h1>
        <p>A classifier can give you a label without showing why it chose it. I built this Streamlit demo so you can run a fictional case and see which inputs pushed the model’s score up or down.</p>
        <p class="about-byline"><strong>Built by Ankit</strong> · Dissertation, Dayalbagh Educational Institute</p>
        </div>
        <aside class="about-brief" aria-labelledby="about-brief-heading">
          <strong id="about-brief-heading" class="section-kicker">RESEARCH AT A GLANCE</strong>
          <dl>
            <div><dt>10</dt><dd>Classifiers compared</dd></div>
            <div><dt>3</dt><dd>Interactive model demos</dd></div>
            <div><dt>SHAP</dt><dd>Explanations for individual predictions</dd></div>
          </dl>
        </aside>
      </section>
      <section class="about-panel about-flow" aria-labelledby="about-workflow">
        <h2 id="about-workflow">From dissertation to demo</h2>
        <ol class="about-steps">
          <li><span class="section-kicker">01 · EVALUATE</span><h3>Compare models</h3><p>I used accuracy, precision, recall, F1 and confusion matrices to compare how the classifiers performed on the research datasets.</p></li>
          <li><span class="section-kicker">02 · PREDICT</span><h3>Run a fictional case</h3><p>The demos cover heart disease, diabetes and general illness. Each returns a model label. The separate BMI calculator uses a formula, not a trained model.</p></li>
          <li><span class="section-kicker">03 · EXPLAIN</span><h3>See what influenced the score</h3><p>I used SHAP to study patterns across examples and added charts and plain-language explanations for individual predictions.</p></li>
        </ol>
      </section>
      <div class="about-details">
        <section class="about-panel" aria-labelledby="about-shap">
          <h2 id="about-shap">How to read the SHAP charts</h2>
          <ul class="about-reading">
            <li><strong>Waterfall:</strong> Start at the baseline and follow the contributions to the output for this example.</li>
            <li><strong>Top Factors:</strong> Longer bars show larger effects. For the class shown, positive contributions raise the model output and negative ones lower it.</li>
          </ul>
        </section>
        <section class="about-panel" aria-labelledby="about-data">
          <h2 id="about-data">Datasets used in the research</h2>
          <ul class="about-reading">
            <li><strong>Heart disease:</strong> UCI Heart Disease.</li>
            <li><strong>Diabetes:</strong> Diabetes Prediction Dataset (Kaggle).</li>
            <li><strong>General illness:</strong> Disease Prediction Using Machine Learning (Kaggle).</li>
          </ul>
        </section>
      </div>
      <section class="about-panel about-limit" aria-labelledby="about-limits">
        <h2 id="about-limits">What the results can’t tell you</h2>
        <p>Dataset performance does not establish clinical reliability. SHAP explains the model’s output, not what causes an illness. A score is not your personal health risk. Use the fictional presets and don’t enter personal health information.</p>
      </section>
    </div>
    """)
    st.button("Try the heart example →", type="primary", on_click=open_page, args=("Heart Disease",))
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
