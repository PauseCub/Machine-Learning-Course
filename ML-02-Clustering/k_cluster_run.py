# k_cluster_run.py
# รันทั้งโปรเจกต์ตามลำดับด้วยคำสั่งเดียว:
# load_data -> preprocess -> k_mean -> evaluation -> tune_kmean -> plot_result
# วิธีรัน: python k_cluster_run.py

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["load_data.py", "preprocess.py", "k_mean.py",
         "evaluation.py", "tune_kmean.py", "plot_result.py"]

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)

for step in STEPS:
    print(f"\n========== {step} ==========")
    # check=True: ถ้าขั้นใดผิดพลาดจะหยุดทันที ไม่รันต่อด้วยผลที่ไม่ครบ
    subprocess.run([sys.executable, step], cwd=ROOT, check=True)

print("\nเสร็จสิ้น: ดูตารางผลใน results/ และกราฟใน figures/")
