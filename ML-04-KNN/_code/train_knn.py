# train_knn.py
# เปรียบเทียบโมเดล baseline และระยะทาง KNN บนชุด validation
# จูนค่า k (1-25), metric (euclidean/manhattan) และ weights (uniform/distance)
# แล้วประเมินโมเดลที่ดีที่สุดบนชุดทดสอบครั้งเดียว

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
from prepare_data import ROOT, SEED


def run_experiments(splits):
    X_train, y_train, X_val, y_val, X_test, y_test, _ = splits
    labels = sorted(y_train.unique())

    # 1) เปรียบเทียบโมเดลพื้นฐานบนชุด validation
    baselines = {
        "Dummy (most_frequent)": DummyClassifier(strategy="most_frequent"),
        "KNN (Euclidean, k=5)": KNeighborsClassifier(n_neighbors=5, metric="euclidean"),
        "KNN (Manhattan, k=5)": KNeighborsClassifier(n_neighbors=5, metric="manhattan"),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
    }
    comp_rows = []
    for name, clf in baselines.items():
        clf.fit(X_train, y_train)
        pred = clf.predict(X_val)
        comp_rows.append({
            "model": name,
            "val_accuracy": round(accuracy_score(y_val, pred), 4),
            "val_macro_f1": round(f1_score(y_val, pred, average="macro"), 4),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(ROOT / "_evaluation" / "model_comparison.csv", index=False)

    # 2) ค้นหา k, metric และ weights ที่ให้ val_macro_f1 สูงสุด
    tuning_rows = []
    best_cfg = None
    for metric in ["euclidean", "manhattan"]:
        for weights in ["uniform", "distance"]:
            for k in range(1, 26):
                clf = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
                clf.fit(X_train, y_train)
                pred = clf.predict(X_val)
                acc = accuracy_score(y_val, pred)
                f1 = f1_score(y_val, pred, average="macro")
                row = {"metric": metric, "weights": weights, "k": k,
                       "val_accuracy": round(acc, 4), "val_macro_f1": round(f1, 4)}
                tuning_rows.append(row)
                if best_cfg is None or f1 > best_cfg["val_macro_f1"]:
                    best_cfg = row

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(ROOT / "_evaluation" / "k_tuning.csv", index=False)
    pd.DataFrame([best_cfg]).to_csv(ROOT / "_evaluation" / "best_k.csv", index=False)

    # 3) ประเมินโมเดลที่ดีที่สุดบนชุดทดสอบครั้งเดียว
    best_model = KNeighborsClassifier(
        n_neighbors=best_cfg["k"],
        metric=best_cfg["metric"],
        weights=best_cfg["weights"],
    ).fit(X_train, y_train)
    test_pred = best_model.predict(X_test)

    test_metrics = {
        "accuracy": round(accuracy_score(y_test, test_pred), 4),
        "precision_macro": round(precision_score(y_test, test_pred, average="macro"), 4),
        "recall_macro": round(recall_score(y_test, test_pred, average="macro"), 4),
        "f1_macro": round(f1_score(y_test, test_pred, average="macro"), 4),
    }
    pd.DataFrame([test_metrics]).to_csv(ROOT / "_evaluation" / "test_metrics.csv", index=False)
    pd.DataFrame(classification_report(y_test, test_pred, output_dict=True)).T.round(4).to_csv(
        ROOT / "_evaluation" / "classification_report.csv"
    )

    cm = confusion_matrix(y_test, test_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(ROOT / "_evaluation" / "confusion_matrix.csv")
    pd.DataFrame({"actual": y_test, "predicted": test_pred}).to_csv(
        ROOT / "_result" / "test_predictions.csv", index=False
    )

    return comp_df, tuning_df, test_metrics, cm, labels
