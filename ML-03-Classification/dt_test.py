# dt_test.py
# ขั้นตอนที่ 6: ทดสอบโมเดลกับชุดทดสอบ (ข้อมูลที่โมเดลไม่เคยเห็น) ตอนท้ายครั้งเดียว
# ตัวชี้วัด (แบบ macro = คิดทีละระดับแล้วเฉลี่ย ให้ทุกระดับน้ำหนักเท่ากัน)
#   Accuracy  ทำนายถูกกี่ % ของทั้งหมด
#   Precision ที่ทำนายว่าเป็นระดับนี้ ถูกจริงกี่ %
#   Recall    ของจริงที่เป็นระดับนี้ ทำนายเจอกี่ %
#   F1-score  ค่าเฉลี่ยของ Precision และ Recall
# และตรวจเพิ่ม: แบ่งตามเวลา, ลองใส่คุณลักษณะเวลา, โมเดลพลาดตอนไหนของวัน
# รันเดี่ยวได้: python dt_test.py (ต้องรัน decision_tree.py และ fine_tune.py มาก่อน)
# Output: result_csv/06_*.csv, 06_tree_rules.txt, result_plot/06_*.png

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)
from load_data import make_folders, CSV_DIR, PLOT_DIR, MODEL_DIR
from preprocess import (HOURLY_FILE, FEATURES, LABEL, CLASS_NAMES, TARGET_SOURCE, SEED,
                        load_frames, to_level)

MODEL_FILES = {
    "Decision Tree (no limit)": "dt_base.pkl",
    "Decision Tree (tuned depth)": "dt_best.pkl",
    "KNN (k=5)": "knn.pkl",
    "Logistic Regression": "logreg.pkl",
}


def load_model(file_name):
    path = os.path.join(MODEL_DIR, file_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"ไม่พบ {path} กรุณารัน decision_tree.py และ fine_tune.py ก่อน")
    return joblib.load(path)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, name), dpi=150)
    plt.close(fig)


def test_all_models(X_test, y_test):
    """ทดสอบทุกโมเดล คืนตารางผล และผลทำนายของแต่ละโมเดล"""
    rows, predictions = [], {}
    for name, file_name in MODEL_FILES.items():
        model = load_model(file_name)
        pred = model.predict(X_test)
        predictions[name] = pred
        row = {"model": name,
               "accuracy": accuracy_score(y_test, pred),
               "precision": precision_score(y_test, pred, average="macro"),
               "recall": recall_score(y_test, pred, average="macro"),
               "f1": f1_score(y_test, pred, average="macro")}
        if isinstance(model, DecisionTreeClassifier):    # ต้นไม้บอกความลึกและจำนวนใบได้
            row["tree_depth"], row["tree_leaves"] = model.get_depth(), model.get_n_leaves()
        rows.append(row)
    return pd.DataFrame(rows).round(4), predictions


def plot_details(tuned, X_test, y_test, pred):
    """กราฟรายละเอียดของโมเดลที่เลือก"""
    # Confusion matrix: แถว = ของจริง คอลัมน์ = ที่ทำนาย (ช่องเส้นทแยง = ทำนายถูก)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=CLASS_NAMES, cmap="Blues", ax=ax)
    ax.set_title("Confusion matrix (tuned Decision Tree)")
    save(fig, "06_confusion_matrix.png")

    # ความสำคัญของคุณลักษณะ: ต้นไม้ใช้คุณลักษณะไหนตัดสินใจมากที่สุด
    importance = pd.Series(tuned.feature_importances_, index=FEATURES).sort_values()
    importance.round(4).sort_values(ascending=False).to_csv(
        os.path.join(CSV_DIR, "06_feature_importance.csv"), header=["importance"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(importance.index, importance.values, color="tab:blue")
    ax.set_xlabel("Importance"); ax.set_title("Feature importance (tuned Decision Tree)")
    save(fig, "06_feature_importance.png")

    # รูปต้นไม้ 3 ชั้นบน (ต้นไม้เต็มใหญ่เกินไป) value เรียงตามชื่อคลาส (High, Low, Medium)
    fig = plt.figure(figsize=(20, 9))
    plot_tree(tuned, feature_names=FEATURES, class_names=list(tuned.classes_),
              filled=True, rounded=True, max_depth=3, fontsize=8)
    plt.title("Decision Tree (top 3 levels)")
    save(fig, "06_tree_top.png")

    # กฎของต้นไม้เป็นข้อความ (2 ชั้นบน)
    with open(os.path.join(CSV_DIR, "06_tree_rules.txt"), "w", encoding="utf-8") as f:
        f.write(export_text(tuned, feature_names=FEATURES, max_depth=2))


def check_time_split(tuned):
    """สอนด้วยข้อมูล 80% แรกตามเวลา ทดสอบกับ 20% หลัง (เหมือนทำนายอนาคตจริง)"""
    hourly = pd.read_csv(HOURLY_FILE, index_col="datetime", parse_dates=True)
    cut = int(len(hourly) * 0.8)
    early, late = hourly.iloc[:cut], hourly.iloc[cut:]
    # สร้างป้ายกำกับใหม่ด้วยเกณฑ์จากช่วงแรกเท่านั้น
    low_t = early[TARGET_SOURCE].quantile(1 / 3)
    high_t = early[TARGET_SOURCE].quantile(2 / 3)
    model = clone(tuned).fit(early[FEATURES], to_level(early[TARGET_SOURCE], low_t, high_t))
    pred = model.predict(late[FEATURES])
    return accuracy_score(to_level(late[TARGET_SOURCE], low_t, high_t), pred)


def check_time_features(train, test, tuned):
    """ลองใส่ชั่วโมง วันในสัปดาห์ เดือน เข้าไปเป็นคุณลักษณะ เทียบที่ความลึกเท่ากัน 2 ค่า"""
    def add_time(frame):
        out = frame[FEATURES].copy()
        out["Hour"] = frame.index.hour
        out["DayOfWeek"] = frame.index.dayofweek
        out["Month"] = frame.index.month
        return out

    rows = []
    for depth in [tuned.get_depth() if tuned.max_depth is None else tuned.max_depth, 15]:
        no_time = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(train[FEATURES], train[LABEL])
        with_time = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(add_time(train), train[LABEL])
        rows.append({"max_depth": depth,
                     "accuracy_no_time": accuracy_score(test[LABEL], no_time.predict(test[FEATURES])),
                     "accuracy_with_time": accuracy_score(test[LABEL], with_time.predict(add_time(test)))})
    return pd.DataFrame(rows).round(4)


def plot_error_by_hour(test, pred):
    """สัดส่วนที่ทำนายผิดในแต่ละชั่วโมงของวัน (ใช้เวลาวิเคราะห์ผลเท่านั้น ไม่ได้ใช้ทำนาย)"""
    check = pd.DataFrame({"hour": test.index.hour, "correct": (pred == test[LABEL].values)})
    error = 1 - check.groupby("hour")["correct"].mean()
    error.round(4).to_csv(os.path.join(CSV_DIR, "06_error_by_hour.csv"), header=["error_rate"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(error.index, error.values * 100, color="tab:red")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Error rate (%)")
    ax.set_title("Prediction error rate by hour of day (test set)")
    save(fig, "06_error_by_hour.png")
    return error


def main():
    make_folders()
    train, test = load_frames()
    X_test, y_test = test[FEATURES], test[LABEL]

    # 1) ทดสอบทุกโมเดล
    results, predictions = test_all_models(X_test, y_test)
    results.to_csv(os.path.join(CSV_DIR, "06_test_results.csv"), index=False)
    print(results.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.2
    for i, metric in enumerate(["accuracy", "precision", "recall", "f1"]):
        ax.bar([p + i * width for p in range(len(results))], results[metric], width, label=metric)
    ax.set_xticks([p + 1.5 * width for p in range(len(results))])
    ax.set_xticklabels(results["model"], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.set_title("Test set results")
    save(fig, "06_compare_models.png")

    # 2) รายละเอียดของโมเดลที่เลือก (Decision Tree ที่ปรับความลึกแล้ว)
    tuned = load_model("dt_best.pkl")
    pred = predictions["Decision Tree (tuned depth)"]
    report = classification_report(y_test, pred, labels=CLASS_NAMES, output_dict=True)
    pd.DataFrame(report).T.round(4).to_csv(os.path.join(CSV_DIR, "06_class_report.csv"))
    print("\n" + classification_report(y_test, pred, labels=CLASS_NAMES, digits=3))
    print(pd.crosstab(y_test, pred, rownames=["จริง"], colnames=["ทำนาย"]).reindex(index=CLASS_NAMES, columns=CLASS_NAMES))
    plot_details(tuned, X_test, y_test, pred)

    # 3) ตรวจเพิ่มเติม
    time_acc = check_time_split(tuned)
    pd.DataFrame({"check": ["time split 80/20"], "accuracy": [round(time_acc, 4)]}
                 ).to_csv(os.path.join(CSV_DIR, "06_time_split_check.csv"), index=False)
    print("\nAccuracy เมื่อแบ่งตามเวลา:", round(time_acc, 4))

    time_features = check_time_features(train, test, tuned)
    time_features.to_csv(os.path.join(CSV_DIR, "06_time_feature_check.csv"), index=False)
    print("\nผลของการใส่คุณลักษณะเวลา:")
    print(time_features.to_string(index=False))

    error = plot_error_by_hour(test, pred)
    print("\nชั่วโมงที่พลาดมากสุด 3 อันดับ (%):")
    print((error.sort_values(ascending=False).head(3) * 100).round(1))
    print("\nบันทึกแล้ว -> result_csv/06_*.csv, 06_tree_rules.txt, result_plot/06_*.png")


if __name__ == "__main__":
    main()
