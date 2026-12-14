# preprocess.py
# ขั้นตอนที่ 2: เตรียมข้อมูล เลือกคุณลักษณะ EEG และปรับสเกล
# Input : results/eeg_raw.csv
# Output: results/eeg_features.csv  (คุณลักษณะที่ปรับสเกลแล้ว + ป้ายกำกับ stress)

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

OUT_DIR = "results"
# คุณลักษณะที่ใช้จัดกลุ่ม: สถิติพื้นฐานของสัญญาณ EEG
# (ไม่ใช้ subject_id, age ฯลฯ เพราะไม่ใช่ตัวสัญญาณ)
FEATURES = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
LABEL = "stress"        # ใช้เทียบผลตอนประเมินเท่านั้น ไม่นำเข้าการเรียนรู้
SEED = 42


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))

    # จัดการค่าที่ขาด: ข้อมูลชุดนี้ไม่มี แต่ลบแถวที่ขาดไว้เผื่อใช้กับข้อมูลชุดอื่น
    df = df.dropna(subset=FEATURES + [LABEL])

    # ปรับสเกลให้ทุกคุณลักษณะมีค่าเฉลี่ย 0 และส่วนเบี่ยงเบนมาตรฐาน 1
    # เพราะ K-Means ใช้ระยะทาง คุณลักษณะที่ค่าใหญ่กว่า (eeg_max) จะครอบงำถ้าไม่ปรับ
    X = StandardScaler().fit_transform(df[FEATURES])
    out = pd.DataFrame(X, columns=FEATURES)
    out[LABEL] = df[LABEL].to_numpy()
    out.to_csv(os.path.join(OUT_DIR, "eeg_features.csv"), index=False)

    print("คุณลักษณะที่ใช้:", FEATURES)
    print(out.describe().loc[["mean", "std"]].round(3))
    print("\nบันทึกแล้ว -> results/eeg_features.csv")
