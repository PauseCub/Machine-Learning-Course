# run_all.py
# รันทั้งโปรเจกต์ตามลำดับด้วยคำสั่งเดียว
#   1) src/make_figures.py  เลือก k, ปรับ scaler x k, สร้างกราฟ -> Photos/, results/tuning_scaler_k.csv
#   2) src/evaluation.py    ประเมินผลโมเดลหลัก               -> results/evaluation.csv, crosstab_*.csv
# วิธีรัน: python run_all.py  (ต้องรันจากโฟลเดอร์โปรเจกต์ เพราะสคริปต์อ้างอิง path แบบ relative)

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent                  # โฟลเดอร์โปรเจกต์
STEPS = ["src/make_figures.py", "src/evaluation.py"]

(ROOT / "Photos").mkdir(exist_ok=True)                  # กันกรณีโฟลเดอร์ยังไม่ถูกสร้าง
(ROOT / "results").mkdir(exist_ok=True)

for step in STEPS:
    print(f"\n========== {step} ==========")
    # check=True: ถ้าขั้นใดผิดพลาดจะหยุดทันที ไม่รันขั้นถัดไปด้วยผลที่ไม่ครบ
    subprocess.run([sys.executable, step], cwd=ROOT, check=True)

print("\nเสร็จสิ้น: ดูตารางผลใน results/ และกราฟใน Photos/")
