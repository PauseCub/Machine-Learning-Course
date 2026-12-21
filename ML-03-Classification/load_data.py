# load_data.py
# ขั้นตอนที่ 1: โหลดข้อมูลการใช้ไฟฟ้าของบ้านหนึ่งหลัง แล้วตรวจดูข้อมูลเบื้องต้น
# ข้อมูลวัดทุก 1 นาที ตั้งแต่ ธ.ค. 2006 ถึง พ.ย. 2010
# รันเดี่ยวได้: python load_data.py
# Input : data_/household_power_consumption.txt
# Output: result_csv/01_data_summary.csv

import os
import pandas as pd

# ที่อยู่โฟลเดอร์ต่างๆ (ไฟล์อื่นดึงไปใช้ร่วมกัน)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data_", "household_power_consumption.txt")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")       # ตารางผลลัพธ์ .csv
PLOT_DIR = os.path.join(BASE_DIR, "result_plot")     # กราฟ .png
MODEL_DIR = os.path.join(BASE_DIR, "model")          # โมเดลที่สอนแล้ว .pkl


def make_folders():
    """สร้างโฟลเดอร์ผลลัพธ์ถ้ายังไม่มี"""
    for folder in [CSV_DIR, PLOT_DIR, MODEL_DIR]:
        os.makedirs(folder, exist_ok=True)


def load_raw(path=DATA_PATH):
    """อ่านข้อมูลดิบ คืนตารางที่มีเวลาเป็น index"""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"ไม่พบ {path} กรุณาดาวน์โหลดข้อมูลแล้ววางไว้ในโฟลเดอร์ data_/")

    # ไฟล์คั่นคอลัมน์ด้วย ; และใช้ ? แทนค่าที่วัดไม่ได้ จึงบอก pandas ให้มองเป็นค่าว่าง (NaN)
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False)

    # รวมคอลัมน์วันที่และเวลาเป็นคอลัมน์เดียว แล้วใช้เป็น index
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    return df.drop(columns=["Date", "Time"]).set_index("datetime")


def main():
    make_folders()
    raw = load_raw()

    n_missing = int(raw.isna().any(axis=1).sum())   # จำนวนแถวที่มีค่าว่างอย่างน้อย 1 ช่อง
    summary = {
        "จำนวนแถว": len(raw),
        "จำนวนคอลัมน์": raw.shape[1],
        "เวลาเริ่มต้น": raw.index.min(),
        "เวลาสิ้นสุด": raw.index.max(),
        "แถวที่มีค่าว่าง": n_missing,
        "สัดส่วนแถวที่มีค่าว่าง (%)": round(n_missing / len(raw) * 100, 2),
    }
    pd.Series(summary, name="value").to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"),
                                            index_label="item")
    for key, value in summary.items():
        print(key, ":", value)
    print("\nบันทึกแล้ว -> result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()
