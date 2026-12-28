# KNN_main.py
# รันโปรเจกต์ ML-04-KNN ทั้งหมดในคำสั่งเดียว (รูปแบบเดียวกับของอาจารย์)
# วิธีรัน: python KNN_main.py

from pathlib import Path
import sys

CODE_FOLDER = Path(__file__).resolve().parent / "_code"
sys.path.insert(0, str(CODE_FOLDER))

from main import main

if __name__ == "__main__":
    main()
