# evaluation.py
# ขั้นตอนที่ 4: ประเมินผลการจัดกลุ่ม K-Means
#
# ตัวชี้วัดภายใน (ไม่ต้องใช้ป้ายกำกับ ดูว่ากลุ่มแน่นและแยกกันดีแค่ไหน)
#   - Silhouette          ยิ่งสูงยิ่งดี (ช่วง -1 ถึง 1)
#   - Davies-Bouldin      ยิ่งต่ำยิ่งดี
#   - Calinski-Harabasz   ยิ่งสูงยิ่งดี
# ตัวชี้วัดภายนอก (เทียบกับป้ายกำกับจริง stress)
#   - ARI     ความตรงกันของการแบ่งกลุ่ม (0 = เท่าการสุ่ม, 1 = ตรงกันหมด)
#   - NMI     ข้อมูลร่วมระหว่างกลุ่มกับป้ายกำกับ (0 ถึง 1)
#   - Purity  สัดส่วนที่ถูกต้องเมื่อให้แต่ละกลุ่มเป็นป้ายกำกับส่วนใหญ่ของมัน
#   - Baseline purity  Purity ที่ได้จากการเดาป้ายกำกับส่วนใหญ่ทั้งชุด ใช้เทียบว่าดีกว่าเดาหรือไม่
#
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv, results/crosstab_k3.csv, results/crosstab_k2.csv

import os
import pandas as pd
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)
from preprocess import FEATURES, LABEL

OUT_DIR = "results"


def purity_score(true_label, cluster):
    """Purity: แต่ละกลุ่มเลือกป้ายกำกับที่พบมากที่สุด แล้วนับว่าตรงกี่ตัวอย่าง"""
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, true_label, cluster, name):
    """คำนวณตัวชี้วัดทั้งหมดของผลการจัดกลุ่มหนึ่งชุด คืนค่าเป็น dict หนึ่งแถว"""
    baseline = true_label.value_counts(normalize=True).max()
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
        "baseline_purity": baseline,
    }


if __name__ == "__main__":
    X = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))[FEATURES]
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    label_3 = result[LABEL]                                             # stress 0/1/2
    label_2 = result[LABEL].map(lambda s: "high" if s == 2 else "not-high")  # เครียดสูง หรือไม่

    scores = pd.DataFrame([
        evaluate(X, label_3, result["cluster_k3"], "KMeans k=3 vs stress (0/1/2)"),
        evaluate(X, label_2, result["cluster_k2"], "KMeans k=2 vs high/not-high"),
    ]).round(4)
    scores.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    # ตารางไขว้: ป้ายกำกับจริง (แถว) x กลุ่มที่ได้ (คอลัมน์) ดูว่าแต่ละกลุ่มปนกันอย่างไร
    ct3 = pd.crosstab(label_3, result["cluster_k3"], rownames=["stress"], colnames=["cluster"])
    ct2 = pd.crosstab(label_2, result["cluster_k2"], rownames=["label"], colnames=["cluster"])
    ct3.to_csv(os.path.join(OUT_DIR, "crosstab_k3.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))

    print("=== Evaluation ===")
    print(scores.to_string(index=False))
    print("\n=== stress vs cluster (k=3) ===")
    print(ct3)
    print("\n=== high/not-high vs cluster (k=2) ===")
    print(ct2)
    print("\nบันทึกแล้ว -> results/evaluation.csv, crosstab_k3.csv, crosstab_k2.csv")
