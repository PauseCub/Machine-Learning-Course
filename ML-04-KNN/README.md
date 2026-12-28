# ML-04-KNN

จำแนกสัญญาณไฟฟ้าหัวใจ (ECG) จาก `ECGCvdata.csv` (1,200 แถว, 4 คลาสสมดุล: `ARR`, `AFF`, `CHF`, `NSR`) ด้วย K-Nearest Neighbors (KNN) โดยใช้ชื่อไฟล์และโครงสร้างโฟลเดอร์ตามสไตล์ของอาจารย์

## โครงสร้างไฟล์

```text
ML-04-KNN/
├── KNN_main.py          # รันทั้งโปรเจกต์
├── _code/
│   ├── main.py          # ประสานงานทุกขั้นตอน
│   ├── prepare_data.py  # เติมค่าว่าง แบ่ง 60/20/20 แบบ stratified และทำ StandardScaler
│   ├── train_knn.py     # เทียบ baseline/metric จูน k และประเมินบน test set
│   └── plot_results.py  # วาดกราฟสรุปผลลง _plot_result/
├── _data/               # เก็บ ECGCvdata.csv (ไม่จำเป็นต้องอัปขึ้น GitHub)
├── _evaluation/         # ตารางตัวชี้วัดและผลการจูน
├── _plot_result/        # กราฟ .png
├── _result/             # ผลทำนายบนชุดทดสอบ
└── requirements.txt
```

## สรุปผลการทดลอง (เบื้องต้นจากชุดข้อมูล ECG)

- แบ่งข้อมูลแบบ `stratified` 60/20/20 (`train` 720, `validation` 240, `test` 240 แถว) เติมค่าว่างด้วย `median` และทำ `StandardScaler` จากชุด `train` เท่านั้น
- ค้นหา `k` และ `weights` บนชุด `validation` แล้วประเมินบนชุด `test` ครั้งเดียว (ดูตัวเลขล่าสุดได้ใน `_evaluation/test_metrics.csv` และ `_evaluation/confusion_matrix.csv`)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="_plot_result/k_comparison.png" width="100%" /><br/>
      <b>การเลือกค่า k บนชุด Validation</b>
    </td>
    <td align="center" width="50%">
      <img src="_plot_result/confusion_matrix.png" width="100%" /><br/>
      <b>Confusion Matrix บนชุดทดสอบ</b>
    </td>
  </tr>
</table>

## วิธีรัน

```bash
pip install -r requirements.txt
python KNN_main.py
```
