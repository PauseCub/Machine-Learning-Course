# tune_kmean.py
# ขั้นตอนที่ 5: ปรับค่า K-Means ทดสอบ scaler (standard, minmax, robust) x k = 2..6
# ใช้คุณลักษณะดิบจาก results/eeg_raw.csv แล้วปรับสเกลใหม่ทีละแบบ
# Input : results/eeg_raw.csv
# Output: results/tuning_scaler_k.csv

import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score, normalized_mutual_info_score)
from preprocess import FEATURES, LABEL, SEED

OUT_DIR = "results"
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def purity_score(y, c):
    return pd.crosstab(c, y).max(axis=1).sum() / len(y)


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))
    y = df[LABEL]

    rows = []
    for name, Scaler in SCALERS.items():
        X = Scaler().fit_transform(df[FEATURES])
        for k in range(2, 7):
            labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
            rows.append({"scaler": name, "k": k,
                         "silhouette": silhouette_score(X, labels),
                         "davies_bouldin": davies_bouldin_score(X, labels),
                         "ari": adjusted_rand_score(y, labels),
                         "nmi": normalized_mutual_info_score(y, labels),
                         "purity": purity_score(y, labels)})

    res = pd.DataFrame(rows).round(4)
    res.to_csv(os.path.join(OUT_DIR, "tuning_scaler_k.csv"), index=False)
    print(res.to_string(index=False))
    print("\nบันทึกแล้ว -> results/tuning_scaler_k.csv")
