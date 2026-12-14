# plot_result.py
# ขั้นตอนที่ 6: อ่านไฟล์ผลลัพธ์ใน results/ แล้ววาดกราฟลง figures/
#   1_cluster_pca_k3.png    PCA: ป้ายกำกับจริง เทียบกับผล K-Means (k=3)
#   2_elbow_silhouette.png  Elbow และ Silhouette ของ k = 2..10
#   3_tuning_scaler_k.png   ผลของ scaler และ k ต่อ Silhouette, ARI, Purity

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # วาดลงไฟล์ ไม่ต้องเปิดหน้าต่าง
import matplotlib.pyplot as plt
from preprocess import LABEL

RES, FIG = "results", "figures"
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
NAMES = {0: "Low stress", 1: "Medium stress", 2: "High stress"}


def plot_pca():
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
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "1_cluster_pca_k3.png"), dpi=150); plt.close(fig)


def plot_elbow():
    d = pd.read_csv(os.path.join(RES, "k_selection.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(d.k, d.inertia, "o-"); ax[0].set_title("Elbow method"); ax[0].set_ylabel("Inertia")
    ax[1].plot(d.k, d.silhouette, "o-", c="#2ca02c"); ax[1].set_title("Silhouette score")
    for a in ax: a.set_xlabel("k")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "2_elbow_silhouette.png"), dpi=150); plt.close(fig)


def plot_tuning():
    d = pd.read_csv(os.path.join(RES, "tuning_scaler_k.csv"))
    y = pd.read_csv(os.path.join(RES, "cluster_result.csv"))[LABEL]
    baseline = y.value_counts(normalize=True).max()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, g in d.groupby("scaler"):
        ax[0].plot(g.k, g.silhouette, "o-", label=name)
        ax[1].plot(g.k, g.ari, "o-", label=name)
        ax[2].plot(g.k, g.purity, "o-", label=name)
    ax[2].axhline(baseline, ls="--", c="gray", label="majority baseline")
    ax[0].set_title("Silhouette (no label)")
    ax[1].set_title(f"ARI vs {LABEL} label")
    ax[2].set_title(f"Purity vs {LABEL} label")
    for a in ax:
        a.set_xlabel("k"); a.set_xticks(range(2, 7)); a.legend(fontsize=8)
    fig.suptitle("Tuning: effect of scaler and k")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "3_tuning_scaler_k.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    plot_pca(); plot_elbow(); plot_tuning()
    print("บันทึกแล้ว -> figures/1_cluster_pca_k3.png, 2_elbow_silhouette.png, 3_tuning_scaler_k.png")
