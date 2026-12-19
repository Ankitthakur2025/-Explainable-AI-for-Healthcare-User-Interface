"""Shared interface for the research app's interactive demos."""
from html import escape
from math import isclose, isfinite
from pathlib import Path
import pickle

import streamlit as st

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def model_asset(name):
    # Load only the demo's bundled, trusted model files.
    with (ROOT / "models" / name).open("rb") as file:
        return pickle.load(file)


def intro(number, title, description):
    st.html(f"""
<section class="tool-intro">
  <div class="tool-tag"><span class="tool-index">{escape(number)}</span><span class="section-kicker">INTERACTIVE LAB</span></div>
  <h1>{escape(title)}</h1>
  <p>{escape(description)}</p>
  <div class="tool-flow" aria-label="Demo steps">
    <span>1. Sample inputs</span><span>2. {"Result" if number == "04" else "Model prediction"}</span>
    {'' if number == '04' else '<span>3. SHAP explanation</span>'}
  </div>
</section>
""")


def form_heading(title, description):
    st.html(f"""
<div class="form-heading">
  <span class="section-kicker">STEP 01</span>
  <h2>{escape(title)}</h2>
  <p>{escape(description)}</p>
</div>
""")


def result(title, description, metrics, *, model_label=None):
    if model_label is None:
        st.html(f'<div class="output-heading"><span class="section-kicker">02 · OUTPUT</span><h2>{escape(title)}</h2><p>{escape(description)}</p></div>')
    else:
        st.html(f"""
<section class="prediction-label" aria-labelledby="predicted-label">
  <div class="prediction-meta"><span class="section-kicker">02 · MODEL PREDICTION</span><span>Fictional example</span></div>
  <h2 id="predicted-label">{escape(model_label)}</h2>
  <p>{escape(description)} A model prediction is not a medical diagnosis.</p>
</section>
""")
        st.caption(title)
    with st.container(key="result-metrics"):
        for col, (label, value) in zip(st.columns(len(metrics), gap="medium"), metrics):
            col.metric(label, value)


@st.cache_resource
def tree_explainer(name, pipeline=False):
    import shap

    model = model_asset(name)
    if pipeline:
        model = model.named_steps["classifier"]
    return shap.TreeExplainer(model)


def explain(explainer, sample, names, output_index=None):
    import numpy as np

    raw = explainer.shap_values(sample)
    base = np.atleast_1d(explainer.expected_value).reshape(-1)
    if isinstance(raw, list):  # Older SHAP output: one array per class.
        if output_index is None:
            raise ValueError("A multi-output model requires an explicit class")
        vector = np.asarray(raw[output_index])[0]
    else:
        values = np.asarray(raw)
        if values.ndim == 3 and output_index is not None:
            vector = values[0, :, output_index]
        elif values.ndim == 2:
            vector = values[0]
        else:
            raise ValueError("Unexpected SHAP output dimensions")
    baseline = float(base[output_index] if base.size > 1 and output_index is not None else base[0])
    vector = np.asarray(vector, dtype=float).reshape(-1)
    if len(names) != len(vector) or not np.isfinite(vector).all() or not isfinite(baseline):
        raise ValueError("Explanation could not be aligned to model features")
    return baseline, list(zip(names, map(float, vector)))


def waterfall(baseline, contributions, expected=None):
    # Keep the largest contributions; roll the rest into one bar without changing the sum.
    ranked = sorted(contributions, key=lambda item: abs(item[1]), reverse=True)
    visible = ranked[:8]
    if len(ranked) > 8:
        visible.append((f"{len(ranked) - 8} other features", sum(value for _, value in ranked[8:])))
    spans = []
    point = baseline
    for feature, delta in visible:
        spans.append((feature, delta, point, point + delta))
        point += delta
    if expected is not None and not isclose(point, expected, rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError("SHAP contributions did not reconcile with the explained output")
    lo = min([baseline] + [min(a, b) for _, _, a, b in spans])
    hi = max([baseline] + [max(a, b) for _, _, a, b in spans])
    width = max(hi - lo, 1e-8)
    def position(value):
        return 5 + 90 * (value - lo) / width
    rows = []
    for feature, delta, start, end in spans:
        left = min(position(start), position(end))
        bar = abs(position(end) - position(start))
        direction = "raises" if delta > 0 else "lowers" if delta < 0 else "neutral"
        signed = f"{delta:+.3f}" if delta != 0 else "0.000"
        rows.append(
            f'<tr><th scope="row">{escape(feature)}</th><td class="wf-track">'
            f'<span aria-hidden="true" class="wf-bar {direction}" style="left:{left:.3f}%;width:{bar:.3f}%"></span></td>'
            f'<td class="wf-delta {direction}">{signed}</td></tr>'
        )
    return point, "".join(rows)



def top_factors(contributions, target, scale, feature_values=None):
    nonzero = [(name, value) for name, value in contributions if value != 0]
    if not nonzero:
        st.info("No feature moved the explained output for this example.")
        return

    feature_values = feature_values or {}
    ranked = sorted(nonzero, key=lambda item: abs(item[1]), reverse=True)
    span = abs(ranked[0][1])

    def number(value):
        return f"{value:+.3f}" if abs(value) >= .0005 else f"{value:+.2g}"

    bars = []
    for feature, delta in ranked[:10]:
        size = 46 * abs(delta) / span
        left = 50 if delta > 0 else 50 - size
        direction = "raises" if delta > 0 else "lowers"
        bars.append(
            f'<tr><th scope="row">{escape(feature)}</th><td class="wf-track impact-zero">'
            f'<span aria-hidden="true" class="wf-bar {direction}" style="left:{left:.3f}%;width:{size:.3f}%"></span></td>'
            f'<td class="wf-delta {direction}">{number(delta)}</td></tr>'
        )

    def direction_list(raising):
        matches = [(name, value) for name, value in ranked if (value > 0) == raising][:3]
        if not matches:
            return "<p>No feature moved the output in this direction.</p>"
        items = []
        for name, delta in matches:
            sample_value = feature_values.get(name)
            example = f' <span class="factor-value">Input: {escape(str(sample_value))}</span>' if sample_value is not None else ""
            items.append(
                f'<li><strong>{escape(name)}</strong>{example}'
                f'<span class="factor-change">{number(delta)} SHAP</span></li>'
            )
        return "<ul>" + "".join(items) + "</ul>"

    st.html(f"""
<section class="shap-report top-factors" aria-labelledby="top-factors-title">
  <span class="section-kicker">04 · FEATURE IMPACT</span>
  <h2 id="top-factors-title">Top Factors</h2>
  <p>The largest contributions for <strong>{escape(target)}</strong> on the {escape(scale)}.
     Unlike the waterfall, every bar here starts at zero so you can compare magnitudes directly.</p>
  <table class="wf-table factors-table">
    <thead><tr><th scope="col">Feature</th><th scope="col"><span class="factor-axis"><span>Lower</span><span>0</span><span>Higher</span></span></th><th scope="col">SHAP</th></tr></thead>
    <tbody>{"".join(bars)}</tbody>
  </table>
</section>
<section class="shap-report factor-reading" aria-labelledby="factor-reading-title">
  <span class="section-kicker">05 · PLAIN-LANGUAGE EXPLANATION</span>
  <h2 id="factor-reading-title">How Features Influence the Prediction</h2>
  <p>For this example, these features moved the model’s score for <strong>{escape(target)}</strong> the most in each direction.
     The direction is specific to this model and these inputs, not a medical cause or a general rule.</p>
  <div class="factor-grid">
    <div><h3 class="raises">Pushes the score higher</h3>{direction_list(True)}</div>
    <div><h3 class="lowers">Pushes the score lower</h3>{direction_list(False)}</div>
  </div>
</section>
""")


def show_explanation(baseline, contributions, target, scale, expected=None, *, feature_values=None):
    final, rows = waterfall(baseline, contributions, expected)
    st.html(f"""
<section class="shap-report" aria-labelledby="shap-title">
  <span class="section-kicker">03 · MODEL EXPLANATION</span>
  <h2 id="shap-title">Explainable AI (SHAP) Visualization</h2>
  <p>Explaining <strong>{escape(target)}</strong> · {escape(scale)}.
     Each bar starts where the previous one ended. Its signed value shows how much that feature moved this example’s model output.</p>
  <div class="shap-summary">
    <div><span>Baseline</span><strong>{baseline:.3f}</strong></div>
    <div><span>Explained output</span><strong>{final:.3f}</strong></div>
  </div>
  <table class="wf-table">
    <thead><tr><th scope="col">Feature</th><th scope="col">Cumulative path</th><th scope="col">Change</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
  <p class="wf-legend"><span class="raises">+ Raises output</span><span class="lowers">− Lowers output</span><span>Model behavior, not medical causation.</span></p>
</section>
""")
    top_factors(contributions, target, scale, feature_values)
