# load_data.py
# ขั้นตอนที่ 1: โหลดข้อมูล EEG แล้วตรวจสอบคุณภาพเบื้องต้น
# Input : EEG-dataset/eeg_dataset.csv
# Output: results/eeg_raw.csv  (สำเนาข้อมูลที่ตรวจแล้ว ใช้เป็นต้นทางของขั้นตอนถัดไป)

import os
import pandas as pd

DATA_PATH = os.path.join("EEG-dataset", "eeg_dataset.csv")
OUT_DIR = "results"


def load_data(path=DATA_PATH):
    """อ่านไฟล์ CSV และหยุดพร้อมแจ้งเตือนถ้าหาไฟล์ไม่เจอ"""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"ไม่พบ {path} กรุณาดาวน์โหลดจาก Kaggle แล้ววางไว้ในโฟลเดอร์ EEG-dataset/")
    return pd.read_csv(path)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()

    print("ขนาดข้อมูล (แถว, คอลัมน์):", df.shape)
    print("จำนวนค่าที่ขาดหายทั้งหมด:", int(df.isna().sum().sum()))
    print("จำนวนแถวที่ซ้ำ:", int(df.duplicated().sum()))
    print("\nสัดส่วนป้ายกำกับ stress (0 ต่ำ, 1 กลาง, 2 สูง):")
    print(df["stress"].value_counts().sort_index())

    df.to_csv(os.path.join(OUT_DIR, "eeg_raw.csv"), index=False)
    print("\nบันทึกแล้ว -> results/eeg_raw.csv")
