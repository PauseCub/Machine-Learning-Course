# KNN_main.py
# ตัวรันหลักของ ML-04-KNN (ใช้ชื่อไฟล์และโครงสร้างโฟลเดอร์ตามสไตล์ของอาจารย์)
# วิธีรัน: python KNN_main.py

from pathlib import Path
import sys

# เพิ่ม _code เข้า sys.path เพื่อให้รันจากโฟลเดอร์อื่นได้โดยไม่ติด import error
CODE_FOLDER = Path(__file__).resolve().parent / "_code"
sys.path.insert(0, str(CODE_FOLDER))

from main import main

if __name__ == "__main__":
    # สั่งรันตั้งแต่เตรียมข้อมูล เทียบ/จูน KNN ไปจนถึงสร้างตารางและกราฟ
    main()
