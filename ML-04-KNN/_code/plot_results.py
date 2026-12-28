# plot_results.py
# วาดกราฟเปรียบเทียบค่า k และ Confusion Matrix ลง _plot_result/

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from prepare_data import ROOT

def plot_results(data, summary):
    k_df = summary["k_df"]
    cm = summary["cm"]
    labels = summary["labels"]

    # กราฟเทียบคะแนนตามค่า k
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(k_df["k"], k_df["val_macro_f1"], marker="o", label="Validation Macro-F1")
    ax.set_xlabel("k"); ax.set_ylabel("Score"); ax.set_title("KNN K Selection")
    ax.legend(); fig.tight_layout()
    fig.savefig(ROOT / "_plot_result" / "k_comparison.png", dpi=150)
    plt.close(fig)

    # กราฟ Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix (k={summary['best_k']})")
    fig.tight_layout()
    fig.savefig(ROOT / "_plot_result" / "confusion_matrix.png", dpi=150)
    plt.close(fig)
