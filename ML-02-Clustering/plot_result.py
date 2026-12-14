# plot_result.py
# ขั้นตอนที่ 6: อ่านไฟล์ผลลัพธ์ใน results/ แล้ววาดกราฟลง Photos/
#   1_cluster_pca_k3.png        PCA: ป้ายกำกับจริง เทียบกับผล K-Means (k=3)
#   2_cluster_pca_k2.png        PCA: ผล K-Means (k=2) พร้อมวงกลมกลุ่มเครียดสูงจริง
#   3_feature_boxplot.png       การกระจายของคุณลักษณะแยกตามระดับ stress
#   4_elbow_silhouette.png      Elbow และ Silhouette ของ k = 2..10
#   5_crosstab_k3.png           ตารางไขว้ stress x กลุ่ม (k=3)
#   6_crosstab_k2.png           ตารางไขว้ สูง/ไม่สูง x กลุ่ม (k=2)
#   7_evaluation.png            เปรียบเทียบตัวชี้วัดของโมเดลหลัก
#   8_tuning_scaler_k.png       ผลของ scaler และ k
#   9_tuning_params.png         ผลของ init, n_init, max_iter, algorithm
#   10_tuning_stability.png     ความเสถียรเมื่อเปลี่ยน random seed

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # วาดลงไฟล์ ไม่ต้องเปิดหน้าต่างกราฟ
import matplotlib.pyplot as plt
from preprocess import FEATURES, LABEL

RES, FIG = "results", "Photos"
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
NAMES = {0: "Low stress", 1: "Medium stress", 2: "High stress"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=150)
    plt.close(fig)


def plot_pca_k3():
    d = pd.read_csv(os.path.join(RES, "cluster_result.csv"))
    var = pd.read_csv(os.path.join(RES, "pca_variance.csv"))["explained_variance_ratio"].sum()
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for v, name in NAMES.items():
        m = d[LABEL] == v
        ax[0].scatter(d.PC1[m], d.PC2[m], s=8, c=COLORS[v], label=name, alpha=.7)
    for c in range(3):
        m = d.cluster_k3 == c
        ax[1].scatter(d.PC1[m], d.PC2[m], s=8, c=COLORS[c], label=f"Cluster {c}", alpha=.7)
    ax[0].set_title("True label (stress level)")
    ax[1].set_title("K-Means result (k=3)")
    ax[0].set_ylabel("PC2")
    for a in ax:
        a.set_xlabel("PC1"); a.legend(fontsize=8, markerscale=2)
    fig.suptitle(f"PCA: true label vs K-Means (PC1+PC2 explain {var*100:.1f}% of variance)")
    save(fig, "1_cluster_pca_k3.png")


def plot_pca_k2():
    d = pd.read_csv(os.path.join(RES, "cluster_result.csv"))
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in range(2):
        m = d.cluster_k2 == c
        ax.scatter(d.PC1[m], d.PC2[m], s=8, c=COLORS[c], label=f"Cluster {c}", alpha=.7)
    high = d[d[LABEL] == 2]
    ax.scatter(high.PC1, high.PC2, s=40, facecolors="none", edgecolors="black",
               linewidths=0.4, label="True high stress")
    ax.set_title("K-Means result (k=2)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=8)
    save(fig, "2_cluster_pca_k2.png")


def plot_feature_boxplot():
    raw = pd.read_csv(os.path.join(RES, "eeg_raw.csv"))
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(15, 4))
    for ax, col in zip(axes, FEATURES):
        ax.boxplot([raw[raw[LABEL] == v][col] for v in (0, 1, 2)])
        ax.set_xticklabels(["Low", "Medium", "High"])
        ax.set_title(col); ax.set_xlabel("Stress level")
    fig.suptitle("Feature distribution by stress level")
    save(fig, "3_feature_boxplot.png")


def plot_elbow():
    d = pd.read_csv(os.path.join(RES, "k_selection.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(d.k, d.inertia, "o-"); ax[0].set_title("Elbow method"); ax[0].set_ylabel("Inertia")
    ax[1].plot(d.k, d.silhouette, "o-", c="#2ca02c"); ax[1].set_title("Silhouette score")
    for a in ax:
        a.set_xlabel("k")
    save(fig, "4_elbow_silhouette.png")


def plot_crosstab(file_name, title, out_name, ylabel):
    ct = pd.read_csv(os.path.join(RES, file_name), index_col=0)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels([f"Cluster {c}" for c in ct.columns])
    ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > ct.values.max() / 2 else "black")
    ax.set_xlabel("K-Means cluster"); ax.set_ylabel(ylabel); ax.set_title(title)
    fig.colorbar(im)
    save(fig, out_name)


def plot_evaluation():
    ev = pd.read_csv(os.path.join(RES, "evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    for i in range(len(ev)):
        vals = ev.loc[i, metrics].astype(float).values
        pos = [p + i * width for p in range(len(metrics))]
        bars = ax.bar(pos, vals, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.01, f"{v:.2f}",
                    ha="center", fontsize=8)
    ax.set_xticks([p + width / 2 for p in range(len(metrics))]); ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.legend(fontsize=8)
    ax.set_title("Clustering evaluation (purity should be compared with its baseline)")
    save(fig, "7_evaluation.png")


def plot_tuning_scaler_k():
    d = pd.read_csv(os.path.join(RES, "tuning_scaler_k.csv"))
    base = pd.read_csv(os.path.join(RES, "evaluation.csv")).loc[0, "baseline_purity"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, g in d.groupby("scaler"):
        ax[0].plot(g.k, g.silhouette, "o-", label=name)
        ax[1].plot(g.k, g.ARI, "o-", label=name)
        ax[2].plot(g.k, g.purity, "o-", label=name)
    ax[2].axhline(base, ls="--", c="gray", label="majority baseline")
    ax[0].set_title("Silhouette (no label)")
    ax[1].set_title(f"ARI vs {LABEL} label")
    ax[2].set_title(f"Purity vs {LABEL} label")
    for a in ax:
        a.set_xlabel("k"); a.set_xticks(sorted(d.k.unique())); a.legend(fontsize=8)
    fig.suptitle("Tuning: effect of scaler and k (best setting of each)")
    save(fig, "8_tuning_scaler_k.png")


def plot_tuning_params():
    t = pd.read_csv(os.path.join(RES, "tuning_result.csv"))
    t = t[(t.scaler == "standard") & (t.k == 3)]
    params = ["init", "n_init", "max_iter", "algorithm"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        m = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in m.index]
        axes[0, i].bar(names, m.inertia, color="tab:blue")
        axes[0, i].set_title(f"{p} -> inertia (lower better)")
        axes[1, i].bar(names, m.silhouette, color="tab:red")
        axes[1, i].set_title(f"{p} -> silhouette (higher better)")
    fig.suptitle("Tuning: average effect of each parameter (standard scaler, k=3)")
    save(fig, "9_tuning_params.png")


def plot_tuning_stability():
    st = pd.read_csv(os.path.join(RES, "tuning_stability.csv"))
    groups, names = [], []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            groups.append(st[(st.init == init) & (st.n_init == n_init)])
            names.append(f"{init}\nn_init={n_init}")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].boxplot([g.inertia for g in groups]); ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set_title("Inertia over 10 random seeds (lower better)")
    ax[1].boxplot([g.ARI for g in groups]); ax[1].set_xticklabels(names, fontsize=8)
    ax[1].set_title(f"ARI vs {LABEL} over 10 random seeds")
    fig.suptitle("Tuning: stability of init and n_init (standard scaler, k=3)")
    save(fig, "10_tuning_stability.png")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    plot_pca_k3(); plot_pca_k2(); plot_feature_boxplot(); plot_elbow()
    plot_crosstab("crosstab_k3.csv", "stress vs cluster (k=3)", "5_crosstab_k3.png", "True stress level")
    plot_crosstab("crosstab_k2.csv", "high / not-high vs cluster (k=2)", "6_crosstab_k2.png", "True label")
    plot_evaluation(); plot_tuning_scaler_k(); plot_tuning_params(); plot_tuning_stability()
    print("บันทึกกราฟ 10 รูปลงโฟลเดอร์ Photos/ แล้ว")
