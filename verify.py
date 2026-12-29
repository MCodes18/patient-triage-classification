import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest
from inference import load_model, predict, SPEC, explain, prepare

csv = Path(sys.argv[1]) if len(sys.argv)>1 else Path("patient_priority.csv")
df = pd.read_csv(csv).drop(columns="Unnamed: 0").dropna(subset=["triage","gender"])
y = df.pop("triage").map({"green":0,"yellow":1,"orange":2,"red":3}).astype(int)
X = pd.get_dummies(df, columns=["smoking_status","Residence_type"])
train, test, _, actual = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
model = load_model()
selected = SPEC["features"]
ref = StandardScaler().fit(train)
matrix = ref.transform(test)[:, X.columns.get_indexer(selected)]
np.testing.assert_allclose(prepare(test), matrix, atol=1e-12)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
for cols in [list(X.columns), selected]:
    overlap = len(test[cols].merge(train[cols].drop_duplicates()))
    tree = DecisionTreeClassifier(max_depth=8, random_state=42).fit(train[cols], y.loc[train.index])
    print(len(cols), "features, overlap", overlap, "tree macro F1", f1_score(actual, tree.predict(test[cols]), average="macro"))
    assert overlap == 0
expected = model.predict(matrix)
labels, probs = predict(test[selected])
assert labels == [SPEC["labels"][i] for i in expected]
np.testing.assert_array_equal(probs.values, model.predict_proba(matrix))
report = classification_report(actual, expected, output_dict=True)
print(len(test), confusion_matrix(actual, expected))
metrics = [round(x,4) for x in (report["macro avg"]["f1-score"], report["macro avg"]["recall"], report["3"]["recall"])]
print(metrics)
assert metrics == [0.9861,0.9861,0.9615]
ui = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=60).run()
assert not ui.exception, ui.exception
from app import CASES, FIELDS
for case, values in CASES.items():
    ui.selectbox(key="case").select(case).run()
    assert not ui.exception, ui.exception
    assert tuple(ui.session_state[k] for k in FIELDS) == values
    name = case.split()[-1]
    assert any(name + "</div>" in h.proto.body for h in ui.get("html"))
    case_data = dict(zip(FIELDS, values))
    label, parts = explain(case_data)
    margin = model.predict(prepare(pd.DataFrame([case_data])), output_margin=True)[0]
    assert label == name.lower()
    np.testing.assert_allclose(parts.sum(), margin.max(), atol=1e-5)
    print("UI and SHAP passed",name)
ui.number_input(key="age").set_value(51).run()
assert any("Edited case" in h.proto.body for h in ui.get("html"))
ui.button[0].click().run()
assert ui.session_state["age"] == 38 and not ui.exception
print("Edit and reset passed")
