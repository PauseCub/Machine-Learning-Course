# preprocess.py
# ขั้นตอนที่ 2: ลบค่าว่าง, เฉลี่ยข้อมูลเป็นรายชั่วโมง, แบ่ง train/test และสร้างป้ายกำกับ 3 ระดับ
# หลักการสำคัญ: แบ่ง train/test ก่อนหาจุดตัด (quantile) เสมอ เพื่อไม่ให้ข้อมูลชุดทดสอบรั่วไหล (data leakage)
# รันเดี่ยวได้: python preprocess.py (ต้องรัน load_data.py มาก่อน)
# Input : data_/household_power_consumption.txt
# Output: result_csv/02_hourly.csv, 02_train.csv, 02_test.csv, 02_thresholds.csv

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from load_data import load_raw, make_folders, CSV_DIR

# ไฟล์ผลลัพธ์ที่ไฟล์อื่น (plot_data, decision_tree, fine_tune, dt_test) นำไปใช้ต่อ
HOURLY_FILE = os.path.join(CSV_DIR, "02_hourly.csv")
TRAIN_FILE = os.path.join(CSV_DIR, "02_train.csv")
TEST_FILE = os.path.join(CSV_DIR, "02_test.csv")
THRESHOLD_FILE = os.path.join(CSV_DIR, "02_thresholds.csv")

# คุณลักษณะที่ใช้สอนโมเดล (ไม่ใช้เวลา และตัด Global_intensity ออกเพราะสัมพันธ์กับคำตอบ 0.999)
FEATURES = [
    "Global_reactive_power",
    "Voltage",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
TARGET_SOURCE = "Global_active_power"   # ใช้สร้างเฉลยเท่านั้น ไม่ส่งเข้าเป็นคุณลักษณะ
LABEL = "usage_level"
CLASS_NAMES = ["Low", "Medium", "High"]
TEST_SIZE = 0.2
SEED = 42


def to_level(power_series, low_t, high_t):
    """แปลงค่ากำลังไฟฟ้า (kW) เป็นระดับ Low / Medium / High ตามจุดตัดที่กำหนด"""
    return pd.cut(
        power_series,
        bins=[-float("inf"), low_t, high_t, float("inf")],
        labels=CLASS_NAMES,
    ).astype(str)


def load_frames():
    """โหลดตาราง train และ test ที่มีเวลาเป็น index"""
    train = pd.read_csv(TRAIN_FILE, index_col="datetime", parse_dates=True)
    test = pd.read_csv(TEST_FILE, index_col="datetime", parse_dates=True)
    return train, test


def load_train_test():
    """คืนค่า X_train, X_test, y_train, y_test พร้อมส่งเข้าโมเดล"""
    train, test = load_frames()
    return train[FEATURES], test[FEATURES], train[LABEL], test[LABEL]


def main():
    make_folders()
    raw = load_raw()

    # 1) ลบแถวที่มีค่าว่าง แล้วเฉลี่ยเป็นรายชั่วโมง (h)
    clean = raw.dropna()
    hourly = clean.resample("h").mean().dropna()
    hourly.to_csv(HOURLY_FILE, index_label="datetime")

    # 2) แบ่ง train 80% / test 20% ก่อนคำนวณเกณฑ์แบ่งระดับ เพื่อป้องกัน data leakage
    train, test = train_test_split(hourly, test_size=TEST_SIZE, random_state=SEED)
    train = train.copy()
    test = test.copy()

    # 3) หาจุดตัด 3 ส่วนเท่าๆ กัน (33% และ 67%) จากชุด train เท่านั้น
    low_t = float(train[TARGET_SOURCE].quantile(1 / 3))
    high_t = float(train[TARGET_SOURCE].quantile(2 / 3))

    train[LABEL] = to_level(train[TARGET_SOURCE], low_t, high_t)
    test[LABEL] = to_level(test[TARGET_SOURCE], low_t, high_t)

    train.to_csv(TRAIN_FILE, index_label="datetime")
    test.to_csv(TEST_FILE, index_label="datetime")
    pd.DataFrame({
        "name": ["low_medium", "medium_high"],
        "value": [round(low_t, 4), round(high_t, 4)],
    }).to_csv(THRESHOLD_FILE, index=False)

    print(f"ข้อมูลรายชั่วโมงทั้งหมด: {len(hourly):,} แถว")
    print(f"แบ่ง train: {len(train):,} แถว | test: {len(test):,} แถว")
    print(f"เกณฑ์แบ่งระดับ (จาก train): Low <= {low_t:.3f} kW | Medium <= {high_t:.3f} kW | High > {high_t:.3f} kW")
    print("\nสัดส่วนคลาสใน train:")
    print(train[LABEL].value_counts().reindex(CLASS_NAMES))
    print("\nบันทึกแล้ว -> result_csv/02_hourly.csv, 02_train.csv, 02_test.csv, 02_thresholds.csv")


if __name__ == "__main__":
    main()
