# plot_results.py
# สร้างกราฟสรุปผลลงโฟลเดอร์ _plot_result/ สำหรับใส่ในรายงานและ README.md

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from prepare_data import ROOT


def save_plot(name):
    plt.tight_layout()
    plt.savefig(ROOT / "_plot_result" / name, dpi=150, bbox_inches="tight")
    plt.close()


def plot_results(splits, comp_df, tuning_df, cm, labels):
    _, y_train, _, _, _, _, _ = splits

    # 1) สัดส่วนคลาส ECG_signal
    counts = y_train.value_counts().reindex(labels)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(counts.index, counts.values, color="tab:blue")
    ax.set_title("ECG Class Distribution (Train Set)")
    ax.set_xlabel("Class"); ax.set_ylabel("Count")
    save_plot("class_distribution.png")

    # 2) แนวโน้มค่า k (Euclidean uniform vs distance)
    sub = tuning_df[tuning_df["metric"] == "euclidean"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for w in ["uniform", "distance"]:
        grp = sub[sub["weights"] == w]
        ax.plot(grp["k"], grp["val_macro_f1"], marker="o", markersize=3, label=f"weights={w}")
    ax.set_title("K Selection on Validation Set (Euclidean)")
    ax.set_xlabel("k"); ax.set_ylabel("Validation Macro-F1")
    ax.legend()
    save_plot("k_comparison.png")

    # 3) เปรียบเทียบโมเดลพื้นฐาน
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(comp_df))
    w = 0.35
    ax.bar([i - w / 2 for i in x], comp_df["val_accuracy"], w, label="Val Accuracy")
    ax.bar([i + w / 2 for i in x], comp_df["val_macro_f1"], w, label="Val Macro-F1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(comp_df["model"], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.legend()
    ax.set_title("Baseline Models Comparison")
    save_plot("model_comparison.png")

    # 4) Confusion Matrix บนชุดทดสอบ
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(ax=ax, cmap="Blues")
    ax.set_title("Confusion Matrix (Tuned KNN - Test Set)")
    save_plot("confusion_matrix.png")
