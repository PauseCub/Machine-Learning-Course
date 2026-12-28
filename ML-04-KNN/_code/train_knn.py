# train_knn.py
# ทดลอง KNN หลายค่า k บนชุด validation แล้วเลือกตัวที่ดีที่สุดมาทดสอบบน test set

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from prepare_data import ROOT

K_LIST = [3, 5, 7, 11, 15, 21]

def run_knn(data):
    X_train, y_train, X_val, y_val, X_test, y_test = data
    labels = sorted(y_train.unique())

    rows = []
    best_k = K_LIST[0]
    best_f1 = -1.0

    for k in K_LIST:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        pred_val = model.predict(X_val)
        acc = accuracy_score(y_val, pred_val)
        f1 = f1_score(y_val, pred_val, average="macro")
        rows.append({"k": k, "val_accuracy": round(acc, 4), "val_macro_f1": round(f1, 4)})
        if f1 > best_f1:
            best_f1 = f1
            best_k = k

    k_df = pd.DataFrame(rows)
    k_df.to_csv(ROOT / "_evaluation" / "k_comparison.csv", index=False)

    # ทดสอบโมเดลที่ดีที่สุดบนชุดทดสอบครั้งเดียว
    best_model = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
    pred_test = best_model.predict(X_test)

    test_acc = accuracy_score(y_test, pred_test)
    test_f1 = f1_score(y_test, pred_test, average="macro")
    pd.DataFrame([{"best_k": best_k, "test_accuracy": round(test_acc, 4), "test_macro_f1": round(test_f1, 4)}]).to_csv(
        ROOT / "_evaluation" / "experiment_summary.csv", index=False
    )
    pd.DataFrame(classification_report(y_test, pred_test, output_dict=True)).T.round(4).to_csv(
        ROOT / "_evaluation" / "test_report.csv"
    )
    cm = confusion_matrix(y_test, pred_test, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(ROOT / "_evaluation" / "confusion_matrix.csv")
    pd.DataFrame({"actual": y_test, "predicted": pred_test}).to_csv(ROOT / "_result" / "test_predictions.csv", index=False)

    return {"k_df": k_df, "best_k": best_k, "pred_test": pred_test, "y_test": y_test, "labels": labels, "cm": cm}
