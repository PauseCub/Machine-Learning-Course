# ML-04-KNN

จำแนกสัญญาณไฟฟ้าหัวใจ (ECG) จาก `ECGCvdata.csv` (1,200 แถว, 4 คลาส: `ARR`, `AFF`, `CHF`, `NSR`) ด้วย K-Nearest Neighbors (KNN) โดยใช้ชื่อไฟล์และโครงสร้างโฟลเดอร์ตามสไตล์ของอาจารย์

## โครงสร้างไฟล์

```text
ML-04-KNN/
├── KNN_main.py          # รันทั้งโปรเจกต์
├── _code/
│   ├── main.py          # ประสานงานทุกขั้นตอน
│   ├── prepare_data.py  # เติมค่าว่าง แบ่ง 60/20/20 แบบ stratified และทำ StandardScaler
│   ├── train_knn.py     # เทียบ baseline/metric จูน k และประเมินบน test set
│   └── plot_results.py  # วาดกราฟสรุปผลลง _plot_result/
├── _data/               # เก็บ ECGCvdata.csv
├── _evaluation/         # ตารางตัวชี้วัดและผลการจูน
├── _plot_result/        # กราฟ .png
├── _result/             # ผลทำนายบนชุดทดสอบ
└── requirements.txt
```

## วิธีรัน

```bash
pip install -r requirements.txt
python KNN_main.py
```
