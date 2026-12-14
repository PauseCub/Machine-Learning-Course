# tune_kmean.py
# ขั้นตอนที่ 5: ทดลองปรับค่าของ K-Means เพื่อดูว่าผลการจัดกลุ่มเปลี่ยนหรือไม่
#
# การทดลองที่ 1 - Grid search (ลองทุกชุดค่าผสม รวม 540 ชุด)
#   scaler    : standard, minmax, robust   (วิธีปรับสเกลก่อนจัดกลุ่ม)
#   n_clusters: 2, 3, 4, 5, 6
#   init      : k-means++, random          (วิธีเลือกจุดศูนย์กลางเริ่มต้น)
#   n_init    : 1, 10, 20                  (จำนวนครั้งที่สุ่มเริ่มต้นใหม่)
#   max_iter  : 10, 100, 300               (จำนวนรอบสูงสุดที่ปรับจุดศูนย์กลาง)
#   algorithm : lloyd, elkan               (วิธีคำนวณภายใน)
#
# การทดลองที่ 2 - ทดสอบความเสถียร
#   รันค่าเดิมซ้ำ 10 ครั้งด้วย random seed ต่างกัน ดูว่า init และ n_init ทำให้ผลแกว่งแค่ไหน
#
# เลือกค่าที่ดีที่สุดด้วย Silhouette (ไม่ใช้ป้ายกำกับ เพราะเป็นการเรียนรู้แบบไม่มีผู้สอน)
# ส่วน ARI / NMI / Purity ใช้ตรวจสอบเท่านั้น
#
# Input : results/eeg_raw.csv
# Output: results/tuning_result.csv, tuning_scaler_k.csv,
#         tuning_stability.csv, tuning_stability_summary.csv

import os
import time
import itertools
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score, normalized_mutual_info_score)
from preprocess import FEATURES, LABEL, SEED
from evaluation import purity_score

OUT_DIR = "results"
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]


def run_one(X, y, k, init, n_init, max_iter, algorithm, seed):
    """รัน K-Means หนึ่งชุดค่า แล้วคืนค่าตัวชี้วัดเป็น dict"""
    start = time.time()
    model = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter,
                   algorithm=algorithm, random_state=seed)
    labels = model.fit_predict(X)
    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": time.time() - start,
        "silhouette": silhouette_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "ARI": adjusted_rand_score(y, labels),
        "NMI": normalized_mutual_info_score(y, labels),
        "purity": purity_score(y, labels),
    }


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))
    y = df[LABEL]

    # ปรับสเกลข้อมูลล่วงหน้าทีละแบบ จะได้ไม่ต้องคำนวณซ้ำทุกรอบ
    X_by_scaler = {name: S().fit_transform(df[FEATURES]) for name, S in SCALERS.items()}

    # ---------- การทดลองที่ 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    for scaler, k, init, n_init, max_iter, algo in itertools.product(
            SCALERS, K_LIST, INIT_LIST, N_INIT_LIST, MAX_ITER_LIST, ALGORITHM_LIST):
        row = {"scaler": scaler, "k": k, "init": init, "n_init": n_init,
               "max_iter": max_iter, "algorithm": algo}
        row.update(run_one(X_by_scaler[scaler], y, k, init, n_init, max_iter, algo, SEED))
        rows.append(row)
    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)
    print("ทดสอบทั้งหมด", len(tuning), "ชุดค่า")

    # ค่าที่ดีที่สุดของแต่ละ (scaler, k) เลือกจาก Silhouette สูงสุด
    # ถ้าเท่ากัน (หลายชุดให้กลุ่มเหมือนกัน) เลือกชุดที่ n_init และ max_iter มากกว่า เพราะเสถียรกว่า
    best = (tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
                  .drop_duplicates(["scaler", "k"])
                  .sort_values(["scaler", "k"]).reset_index(drop=True))
    best.to_csv(os.path.join(OUT_DIR, "tuning_scaler_k.csv"), index=False)
    print("\nค่าที่ดีที่สุดของแต่ละ scaler และ k (เลือกด้วย Silhouette):")
    print(best[["scaler", "k", "init", "n_init", "max_iter", "algorithm",
                "silhouette", "ARI", "purity"]].to_string(index=False))

    # ---------- การทดลองที่ 2: ความเสถียรด้วย 10 seed ----------
    print("\n=== Experiment 2: Stability (10 seeds, standard, k=3) ===")
    rows = []
    for init, n_init, seed in itertools.product(INIT_LIST, N_INIT_LIST, range(10)):
        row = {"init": init, "n_init": n_init, "seed": seed}
        row.update(run_one(X_by_scaler["standard"], y, 3, init, n_init, 300, "lloyd", seed))
        rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        ARI_mean=("ARI", "mean"), ARI_std=("ARI", "std")).round(4)
    summary.to_csv(os.path.join(OUT_DIR, "tuning_stability_summary.csv"))
    print(summary)
    print("\nบันทึกแล้ว -> results/tuning_result.csv, tuning_scaler_k.csv, "
          "tuning_stability.csv, tuning_stability_summary.csv")
