from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "features.json").read_text())
LABELS = SPEC["labels"]


@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model(ROOT / "triage.ubj")
    return model


def prepare(rows):
    # StandardScaler transforms each feature independently.
    raw = rows[SPEC["features"]].to_numpy(dtype=float)
    return (raw - SPEC["mean"]) / SPEC["scale"]


def predict(rows):
    model = load_model()
    inputs = prepare(rows)
    scores = pd.DataFrame(model.predict_proba(inputs), columns=LABELS)
    return [LABELS[i] for i in model.predict(inputs)], scores


def explain(values):
    inputs = prepare(pd.DataFrame([values]))
    booster = load_model().get_booster()
    data = xgb.DMatrix(inputs)
    parts = booster.predict(data, pred_contribs=True)[0]
    winner = int(booster.predict(data)[0].argmax())
    return LABELS[winner], parts[winner]

