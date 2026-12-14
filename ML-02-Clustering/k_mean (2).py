# k_mean.py
# ขั้นตอนที่ 3: เลือกค่า k แล้วจัดกลุ่มด้วย K-Means
#   - ทดสอบ k = 2..10 ด้วย Elbow (inertia) และ Silhouette
#   - จัดกลุ่มจริง 2 แบบ: k=3 (เทียบ stress 3 ระดับ) และ k=2 (เทียบ สูง/ไม่สูง)
#   - ลดมิติด้วย PCA เป็น 2 แกนไว้วาดกราฟ
# Input : results/eeg_features.csv
# Output: results/k_selection.csv, results/cluster_result.csv, results/pca_variance.csv

import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from preprocess import FEATURES, LABEL, SEED

OUT_DIR = "results"


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    X = df[FEATURES]

    # --- เลือกค่า k ---
    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_)})
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT_DIR, "k_selection.csv"), index=False)

    # --- จัดกลุ่มจริง ---
    result = df[[LABEL]].copy()
    result["cluster_k3"] = KMeans(3, n_init=10, random_state=SEED).fit_predict(X)
    result["cluster_k2"] = KMeans(2, n_init=10, random_state=SEED).fit_predict(X)

    # --- PCA 2 มิติ สำหรับวาดกราฟ ---
    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(X)
    result["PC1"], result["PC2"] = Z[:, 0], Z[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)
    pd.DataFrame({"component": ["PC1", "PC2"],
                  "explained_variance_ratio": pca.explained_variance_ratio_}
                 ).to_csv(os.path.join(OUT_DIR, "pca_variance.csv"), index=False)

    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\nPCA อธิบายความแปรปรวนรวม: %.1f%%" % (pca.explained_variance_ratio_.sum() * 100))
    print("บันทึกแล้ว -> results/k_selection.csv, cluster_result.csv, pca_variance.csv")
