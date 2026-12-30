from pathlib import Path
import pickle

import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def artifacts():
    # Only load the trusted files shipped with this project.
    def load(name):
        with (ROOT / f"{name}.pkl").open("rb") as stream:
            return pickle.load(stream)

    model = load("best_model")
    scaler = load("scaler")
    columns = load("model_features")
    selected = load("top_features")
    mapping = load("class_mapping")
    if list(scaler.feature_names_in_) != columns or model.n_features_in_ != len(selected):
        raise ValueError("Incompatible model and scaler files")
    return model, scaler, columns, selected, mapping


def prepare(rows):
    _, scaler, columns, selected, _ = artifacts()
    # StandardScaler works column by column. Only the selected eight reach XGBoost.
    full = pd.DataFrame([scaler.mean_] * len(rows), columns=columns)
    full[selected] = rows[selected].to_numpy()
    return scaler.transform(full)[:, [columns.index(key) for key in selected]]


def predict(rows):
    model, _, _, _, mapping = artifacts()
    inputs = prepare(rows)
    scores = pd.DataFrame(model.predict_proba(inputs), columns=[mapping[i] for i in model.classes_])
    return [mapping[i] for i in model.predict(inputs)], scores


def explain(values):
    model, _, _, _, mapping = artifacts()
    data = xgb.DMatrix(prepare(pd.DataFrame([values])))
    booster = model.get_booster()
    parts = booster.predict(data, pred_contribs=True)[0]
    winner = int(booster.predict(data)[0].argmax())
    return mapping[winner], parts[winner]


# Fictional examples, in the named order below. Case names never enter the model.
FIELDS = ("age", "bmi", "blood pressure", "max heart rate", "plasma glucose",
          "cholesterol", "skin_thickness", "chest pain type")
CASES = {
    "01   ·   Green":  (63, 35.0, 86, 147, 152.0, 185, 32, 0),
    "02   ·   Yellow": (73, 24.0, 139, 183, 132.0, 202, 27, 2),
    "03   ·   Orange": (46, 19.0, 132, 154, 89.0, 202, 24, 3),
    "04   ·   Red":    (38, 20.0, 106, 156, 104.0, 192, 37, 4),
}
COLORS = {"green": "#26bc93", "yellow": "#edc13e", "orange": "#ff893d", "red": "#f25c69"}


def restore():
    for key, value in zip(FIELDS, CASES[st.session_state.case]):
        st.session_state[key] = value


def measurements():
    st.subheader("Patient details")
    cols = st.columns(2)
    values = {}
    for i, key in enumerate(FIELDS):
        col = cols[i % 2]
        if key == "chest pain type":
            values[key] = col.selectbox("Chest pain type · code", range(5), key=key)
        else:
            label = "BMI" if key == "bmi" else key.replace("_", " ").capitalize()
            decimal = key in ("bmi", "plasma glucose")
            values[key] = col.number_input(label, min_value=0.0 if decimal else 0,
                                           step=0.01 if decimal else 1, key=key)
    return values


def results(values):
    classes, scores = predict(pd.DataFrame([values]))
    name = classes[0]
    score = scores.at[0, name]
    color = COLORS[name]
    changed = tuple(values.values()) != CASES[st.session_state.case]
    status = "Edited case" if changed else "Sample case"
    st.html(f"""
    <div style="background:#102c39;color:white;border-radius:18px;padding:24px">
      <div style="font-size:12px;letter-spacing:1.7px;color:#b9d6de">MODEL PREDICTION</div>
      <div style="font-size:36px;font-weight:700;margin:10px 0">
      <span style="color:{color}">●</span> {name.title()}</div>
      <div style="color:#d3e6ec">{score:.2%} probability &nbsp; · &nbsp; {status}</div>
    </div>""")
    st.subheader("Class probabilities")
    bars = ""
    for label, value in scores.iloc[0].items():
        bars += f"""
        <div style="display:flex;justify-content:space-between;margin-bottom:6px">
          <b>{label.title()}</b><span style="font-variant-numeric:tabular-nums">{value:.2%}</span>
        </div>
        <div style="height:9px;background:#899aaa33;border-radius:8px;margin-bottom:18px">
          <div style="width:{value:.5%};height:100%;background:{COLORS[label]};border-radius:8px"></div>
        </div>"""
    st.html(bars)
    st.caption("Predictions update when you change a value. Percentages describe the model output only.")


def main():
    st.set_page_config(page_title="Triage explorer", layout="wide")
    st.html("""<style>
    .stMainBlockContainer {max-width:1160px;padding-top:3.8rem;padding-bottom:2rem}
    .stMainBlockContainer h1 {letter-spacing:-1.5px;font-size:2.35rem;padding:0}
    .stMainBlockContainer h3 {font-size:1.18rem;padding:0}
    .stMainBlockContainer [data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px}
    .stMainBlockContainer [data-baseweb="select"] > div,
    .stMainBlockContainer [data-baseweb="input"] {border-radius:10px}
    .stMainBlockContainer .stButton button {border-radius:10px}
    </style>
    <div style="display:flex;align-items:center;gap:12px">
      <span style="background:#11786f;color:white;border-radius:10px;padding:6px 13px;font-size:24px;font-weight:bold">+</span>
      <div><div style="font-size:11px;letter-spacing:2px;font-weight:700;opacity:.72">XGBOOST &nbsp; / &nbsp; INTERACTIVE DEMO</div>
      <h1>Triage explorer</h1></div>
    </div>""")
    st.caption("Fictional cases for an ML demonstration. Do not use for patient care.")
    if "case" not in st.session_state:
        st.session_state.case = next(iter(CASES))
        restore()
    demo, evaluation, groups = st.tabs(["Explore a case", "Model comparison", "Subgroup analysis"])
    with demo:
        with st.container(border=True):
            picker, reset = st.columns([4, 1], vertical_alignment="bottom")
            picker.selectbox("Sample patient", list(CASES), key="case", on_change=restore)
            reset.button("Reset case", on_click=restore, width="stretch")
        left, right = st.columns([1.35, 1], gap="medium")
        with left.container(border=True):
            values = measurements()
        with right.container(border=True):
            results(values)
        contributions(values)
    with evaluation:
        compare()
    with groups:
        subgroups()


def contributions(values):
    with st.expander("Which inputs influenced this prediction?"):
        label, parts = explain(values)
        st.write(f"Each bar shows how one input moved the raw score for {label}. "
                 "Positive values raise it and negative values lower it.")
        scale = max(abs(parts[:-1]).max(), 0.01)
        for feature, score in sorted(zip(artifacts()[3], parts[:-1]), key=lambda item: -abs(item[1])):
            width = abs(score) / scale * 50
            start = 50 if score >= 0 else 50 - width
            color = "#18a68a" if score >= 0 else "#9382dd"
            st.html(f"""
            <div style="display:grid;grid-template-columns:36% 47% 17%;align-items:center;font-size:14px">
              <span>{feature.replace("_"," ").title()}</span>
              <div style="height:12px;background:linear-gradient(90deg,transparent 49.8%,#99aabb 50%,transparent 50.2%)">
              <div style="margin-left:{start}%;width:{width}%;background:{color};height:100%;border-radius:3px"></div></div>
              <span style="text-align:right">{score:+.3f}</span>
            </div>""")
        st.caption(f"Tree SHAP · Base score {parts[-1]:.3f} · Final raw score {parts.sum():.3f}. "
                   "These contributions describe the model in logit units. They do not establish cause.")


def compare():
    st.subheader("How did the six models compare?")
    st.caption("Notebook results · Stratified test split · 1,311 cases")
    rows = [
        ["Logistic regression", .8089, .9342, .9615],
        ["Logistic regression, selected features", .7889, .9182, .9231],
        ["L1 regularisation", .6964, .9068, .9615],
        ["L2 regularisation", .7620, .9355, 1.0],
        ["Random forest", .9567, .9956, 1.0],
        ["XGBoost", .9861, .9861, .9615],
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Model", "Macro F1", "Macro recall", "Red recall"]), hide_index=True)
    st.subheader("Where did XGBoost go wrong?")
    st.write("Random forest identified all 26 red cases. XGBoost identified 25 and classified one as green.")
    labels = ["Green", "Yellow", "Orange", "Red"]
    matrix = pd.DataFrame([[88,0,0,0],[0,1125,3,0],[0,1,68,0],[1,0,0,25]],
                          columns=labels, index=labels)
    st.caption("Rows show the dataset label. Columns show the prediction.")
    st.table(matrix)
    st.caption("These results stay fixed when you edit a sample case.")


def subgroups():
    st.subheader("How many red cases did each group include?")
    rows = [
        ['Age', 'Up to 40', 47, 7, 7, 1.0],
        ['Age', '41 to 65', 912, 19, 18, 0.9821],
        ['Age', 'Over 65', 352, 0, 0, 1.0],
        ['Gender code', '0', 619, 3, 3, 0.9819],
        ['Gender code', '1', 692, 23, 22, 0.9923],
    ]
    df = pd.DataFrame(rows, columns=["Grouping", "Group", "Cases", "Red cases", "Detected", "Macro F1"])
    df["Red recall"] = [f"{hits/n:.1%}" if n else "N/A" for n,hits in zip(df["Red cases"],df["Detected"])]
    st.dataframe(df, hide_index=True)
    st.write("None of the 352 cases over age 65 had a red label. We cannot estimate red recall for this group.")
    st.caption("Age and gender code are separate breakdowns of the same test set. "
               "Macro F1 averages over classes present in each group's labels or predictions. "
               "Small counts limit comparisons across groups.")


if __name__ == "__main__":
    main()
