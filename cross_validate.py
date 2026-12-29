from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import pandas as pd
import numpy as np
import sys
from sklearn.model_selection import train_test_split

df = pd.read_csv(sys.argv[1]).drop(columns="Unnamed: 0").dropna(subset=["triage","gender"])
y = df.pop("triage").map({"green":0,"yellow":1,"orange":2,"red":3}).astype(int)
X = pd.get_dummies(df, columns=["smoking_status","Residence_type"])
train, test, target, actual = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
scores = []
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(train, target):
    scaler = StandardScaler().fit(train.iloc[a])
    x = scaler.transform(train.iloc[a])
    valid = scaler.transform(train.iloc[b])
    labels = target.iloc[a]
    forest = RandomForestClassifier(n_estimators=100, random_state=42).fit(x, labels)
    cols = np.argsort(-forest.feature_importances_)[:8]
    features, classes = SMOTE(random_state=42).fit_resample(x[:, cols], labels)
    clf = XGBClassifier(n_estimators=100, learning_rate=.1, max_depth=5, subsample=.8,
                        colsample_bytree=.8, random_state=42, n_jobs=3)
    clf.fit(features, classes)
    scores.append(f1_score(target.iloc[b], clf.predict(valid[:, cols]), average="macro"))
print("Fold scores", scores, "mean", np.mean(scores), "SD", np.std(scores))
