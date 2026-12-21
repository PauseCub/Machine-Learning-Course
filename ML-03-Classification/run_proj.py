# run_proj.py
# รันทั้งโปรเจกต์ตามลำดับด้วยคำสั่งเดียว: python run_proj.py
# ลำดับสำคัญ เพราะไฟล์หลังใช้ผลลัพธ์ของไฟล์ก่อนหน้า

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["load_data.py", "preprocess.py", "plot_data.py",
         "decision_tree.py", "fine_tune.py", "dt_test.py"]

for step in STEPS:
    print(f"\n========== {step} ==========")
    # check=True: ถ้าขั้นใดผิดพลาดจะหยุดทันที ไม่รันต่อด้วยผลที่ไม่ครบ
    subprocess.run([sys.executable, step], cwd=ROOT, check=True)

print("\nเสร็จสิ้น: ดูตารางใน result_csv/ กราฟใน result_plot/ และโมเดลใน model/")
