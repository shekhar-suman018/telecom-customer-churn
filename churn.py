"""Compare four churn pipelines on the IBM Telco sample."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
SEED = 42
REDUCED = ["tenure", "Contract", "MonthlyCharges", "InternetService",
           "TechSupport", "OnlineSecurity", "PaymentMethod", "PaperlessBilling"]


def load_sample(path):
    if path:
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Expected the original IBM CSV. Check the file and line endings.")
    data = pd.read_csv(BytesIO(raw))
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    target = data.pop("Churn").map({"Yes": 1, "No": 0})
    return data.drop(columns="customerID"), target


def build_pipeline(features, model):
    numeric = features.select_dtypes(include="number").columns.tolist()
    categories = features.columns.difference(numeric).tolist()
    transform = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore"), categories),
    ])
    return make_pipeline(transform, model)


def evaluate(features, target):
    train, test, y_train, y_test = train_test_split(
        features, target, stratify=target, test_size=0.25, random_state=SEED
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "Logistic regression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "Random forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=SEED
        ),
    }
    candidates = []
    for group, columns in [("Full", train.columns), ("Reduced", REDUCED)]:
        for name, model in models.items():
            pipeline = build_pipeline(train[columns], model)
            scores = cross_val_score(pipeline, train[columns], y_train, cv=folds, scoring="roc_auc")
            candidates.append((scores.mean(), group, columns, name, pipeline))

    # Rank by training-fold scores before evaluating any candidate on the test set.
    rows = []
    for cv_auc, group, columns, name, pipeline in sorted(candidates, key=lambda item: -item[0]):
        pipeline.fit(train[columns], y_train)
        probability = pipeline.predict_proba(test[columns])[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, probability >= 0.5).ravel()
        rows.append(dict(model=name, features=group, cv_auc=cv_auc,
                         test_auc=roc_auc_score(y_test, probability),
                         precision=tp / (tp + fp), recall=tp / (tp + fn),
                         tp=tp, fp=fp, fn=fn, tn=tn))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Use a local copy of the original IBM CSV")
    args = parser.parse_args()
    features, target = load_sample(args.csv)
    contracts = target.groupby(features["Contract"]).agg(["size", "sum", "mean"])
    print("Churn by contract")
    print(contracts.to_string(float_format="{:.2%}".format))
    results = evaluate(features, target)
    print("Models ranked by five-fold training ROC-AUC")
    print(results.to_string(index=False, float_format="{:.4f}".format))
    results.to_csv("results.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
