# evaluation.py
# ขั้นตอนที่ 4: ประเมินผลการจัดกลุ่ม K-Means บนข้อมูล EEG (ป้ายกำกับ = ระดับความเครียด)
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
# Input : data/eeg_dataset.csv
# Output: results/evaluation.csv, results/crosstab_k3.csv, results/crosstab_k2.csv

import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)

DATA_PATH = "data/eeg_dataset.csv"
OUT_DIR = "results"
FEATURES = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]   # คุณลักษณะ EEG ที่ใช้จัดกลุ่ม
SEED = 42


def purity_score(true_label, cluster):
    """Purity: แต่ละกลุ่มเลือกป้ายกำกับที่พบมากที่สุด แล้วนับว่าตรงกี่ตัวอย่าง"""
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, true_label, cluster, name):
    """คำนวณตัวชี้วัดทั้งหมดของผลการจัดกลุ่มหนึ่งชุด คืนค่าเป็น dict หนึ่งแถว"""
    baseline = true_label.value_counts(normalize=True).max()   # สัดส่วนป้ายกำกับที่พบมากสุด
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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    # ปรับสเกลให้ทุกคุณลักษณะมีค่าเฉลี่ย 0 และส่วนเบี่ยงเบนมาตรฐาน 1
    X = StandardScaler().fit_transform(df[FEATURES])

    # ป้ายกำกับ 3 ระดับ: stress 0 = ต่ำ, 1 = กลาง, 2 = สูง
    label_3 = df["stress"]
    # ป้ายกำกับ 2 กลุ่ม: เครียดสูง เทียบกับ ไม่สูง (คล้ายกับการแยก "ผิดปกติ/ปกติ")
    label_2 = df["stress"].map(lambda s: "high" if s == 2 else "not-high")

    # จัดกลุ่ม K-Means สองแบบ ใช้ค่าตั้งต้นเดียวกันเพื่อให้ผลทำซ้ำได้
    cluster_k3 = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit_predict(X)
    cluster_k2 = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(X)

    scores = pd.DataFrame([
        evaluate(X, label_3, cluster_k3, "KMeans k=3 vs stress (0/1/2)"),
        evaluate(X, label_2, cluster_k2, "KMeans k=2 vs high/not-high"),
    ]).round(4)
    scores.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    # ตารางไขว้: ป้ายกำกับจริง (แถว) กับกลุ่มที่ได้ (คอลัมน์) ใช้ดูว่าแต่ละกลุ่มปนกันอย่างไร
    ct3 = pd.crosstab(label_3, cluster_k3, rownames=["stress"], colnames=["cluster"])
    ct2 = pd.crosstab(label_2, cluster_k2, rownames=["label"], colnames=["cluster"])
    ct3.to_csv(os.path.join(OUT_DIR, "crosstab_k3.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))

    print("=== Evaluation ===")
    print(scores.to_string(index=False))
    print("\n=== stress vs cluster (k=3) ===")
    print(ct3)
    print("\n=== high/not-high vs cluster (k=2) ===")
    print(ct2)


if __name__ == "__main__":
    main()
