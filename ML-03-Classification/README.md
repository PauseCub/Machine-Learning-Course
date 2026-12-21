# ML-03: การจำแนกระดับการใช้ไฟฟ้าของบ้านด้วย Decision Tree

สอนคอมพิวเตอร์ให้ทำนายว่าชั่วโมงหนึ่งบ้านใช้ไฟ **Low / Medium / High** โดยดูจากมิเตอร์ย่อย กำลังไฟรีแอกทีฟ และแรงดันไฟ (ไม่ใช้เวลาเป็นคุณลักษณะ) เปรียบเทียบ **Decision Tree**, **KNN** และ **Logistic Regression** ด้วย 5-fold Cross-validation แล้วปรับความลึก (`max_depth`) ของ Decision Tree

## ข้อมูลและการตั้งค่า

| รายการ | ค่า |
|---|---|
| ชุดข้อมูล | Individual Household Electric Power Consumption (UCI) |
| ข้อมูลดิบ | 2,075,259 แถว บ้านหนึ่งหลัง วัดทุก 1 นาที (ธ.ค. 2006 – พ.ย. 2010) |
| ค่าที่ขาด | 25,979 แถว (1.25%) ลบออก |
| เฉลี่ยรายชั่วโมง | 34,168 แถว |
| ป้ายกำกับ | แบ่ง `Global_active_power` เป็น 3 ส่วนเท่ากันจากชุด train: Low ≤ 0.406 kW, Medium ≤ 1.386 kW, High สูงกว่านั้น |
| คุณลักษณะ | `Global_reactive_power`, `Voltage`, `Sub_metering_1`, `2`, `3` (ไม่ใช้เวลา) |
| ที่ไม่ใช้ | `Global_active_power` (ต้นทางเฉลย) และ `Global_intensity` (สัมพันธ์ 0.999 กัน data leakage) |
| แบ่งข้อมูล | train 80% (27,334) / test 20% (6,834) แบบสุ่ม |

## โครงสร้างไฟล์

```text
ML-03-Classification/
├── model/              # โมเดลที่บันทึกไว้ (.pkl)
├── result_csv/         # ตารางผลลัพธ์ .csv
├── result_plot/        # กราฟ .png
├── data_/              # วางไฟล์ household_power_consumption.txt ที่นี่ (ไม่ขึ้น GitHub)
├── load_data.py        # ขั้นตอนที่ 1: โหลดข้อมูลดิบ ตรวจค่าว่าง และสร้างโฟลเดอร์ผลลัพธ์
├── preprocess.py       # ขั้นตอนที่ 2: ลบค่าว่าง เฉลี่ยรายชั่วโมง แบ่ง train/test สร้างป้ายกำกับ
├── plot_data.py        # ขั้นตอนที่ 3: วาดกราฟสำรวจข้อมูลก่อนสอนโมเดล
├── decision_tree.py    # ขั้นตอนที่ 4: เปรียบเทียบ Decision Tree, KNN, Logistic Regression (CV)
├── fine_tune.py        # ขั้นตอนที่ 5: ปรับ max_depth (1-20) และบันทึกโมเดลที่ดีที่สุด
├── dt_test.py          # ขั้นตอนที่ 6: ทดสอบบนชุดทดสอบครั้งเดียว และตรวจเพิ่มเรื่องเวลา
├── run_proj.py         # รันทั้งโปรเจกต์ตามลำดับในคำสั่งเดียว
└── requirements.txt    # ไลบรารีที่ใช้
```

## ผลลัพธ์บนชุดทดสอบ

| โมเดล | Accuracy | Precision | Recall | F1 (macro) |
|---|---:|---:|---:|---:|
| Decision Tree ไม่จำกัดความลึก | 0.669 | 0.668 | 0.670 | 0.669 |
| **Decision Tree (ลึก 8 ชั้น)** | **0.752** | **0.762** | **0.754** | **0.741** |
| KNN (k=5) | 0.724 | 0.724 | 0.725 | 0.718 |
| Logistic Regression | 0.734 | 0.736 | 0.735 | 0.723 |

**สรุป:** Decision Tree ที่จำกัดความลึก 8 ชั้นได้ความแม่นยำ **75.2%** สูงกว่าต้นไม้ไม่จำกัดความลึก (66.9%) และลดขนาดจาก 6,487 ใบเหลือ 165 ใบ เมื่อแบ่งตามเวลา (80% แรกสอน / 20% หลังทดสอบ) ได้ Accuracy 73.0% *(กราฟ EDA เพิ่มเติมดูได้ใน `result_plot/`)*

<table>
  <tr>
    <td align="center" width="50%">
      <img src="result_plot/06_confusion_matrix.png" width="100%" /><br/>
      <b>Confusion Matrix (tuned)</b><br/>
      แยก Low กับ High ได้ดี (สลับกันแค่ 113 จาก 6,834 แถว) ส่วน Medium แยกยากสุด
    </td>
    <td align="center" width="50%">
      <img src="result_plot/06_feature_importance.png" width="100%" /><br/>
      <b>Feature Importance (tuned)</b><br/>
      <code>Sub_metering_3</code> (เครื่องทำน้ำอุ่น/แอร์) สำคัญที่สุด (0.695)
    </td>
  </tr>
</table>

## การปรับค่า Decision Tree

| การตั้งค่า | รายละเอียด | ผลต่อโมเดล |
|---|---|---|
| `max_depth` | ทดลอง 1–20 ชั้น ด้วย 5-fold CV | ลึกเกินไปจะ over
