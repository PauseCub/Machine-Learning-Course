# ML-03: การจำแนกระดับการใช้ไฟฟ้าของบ้านด้วย Decision Tree

สอนคอมพิวเตอร์ให้ทำนายว่าชั่วโมงหนึ่งบ้านใช้ไฟ **ต่ำ / กลาง / สูง** โดยดูจากมิเตอร์ย่อยและแรงดันไฟ (ไม่ใช้เวลาเป็นคุณลักษณะ) เปรียบเทียบ Decision Tree, KNN และ Logistic Regression แล้วปรับความลึกของ Decision Tree

**งานทั้งหมดอยู่ใน Notebook เดียว: `ML03_Power_Classification.ipynb`** เปิดบน GitHub ได้เลย จะเห็นคำอธิบาย โค้ด ผลลัพธ์ และกราฟครบทุกขั้นตอน

## สิ่งที่ทำ

```mermaid
flowchart LR
    A["ศึกษาหลักการ"] --> B["โหลดข้อมูลและลบค่าว่าง"]
    B --> C["เฉลี่ยรายชั่วโมง"]
    C --> D["แบ่ง train / test"]
    D --> E["สร้างป้ายกำกับ 3 ระดับ"]
    E --> F["เปรียบเทียบ 3 โมเดล (CV)"]
    F --> G["ปรับความลึกต้นไม้"]
    G --> H["ทดสอบและวิเคราะห์"]
```

## ข้อมูลและการตั้งค่า

| รายการ | ค่า |
|---|---|
| ชุดข้อมูล | Individual Household Electric Power Consumption (UCI) |
| ข้อมูลดิบ | 2,075,259 แถว บ้านหนึ่งหลัง วัดทุก 1 นาที (ธ.ค. 2006 – พ.ย. 2010) |
| ค่าที่ขาด | 25,979 แถว (1.25%) ลบออก |
| เฉลี่ยรายชั่วโมง | 34,168 แถว |
| ป้ายกำกับ | แบ่ง `Global_active_power` เป็น 3 ส่วนเท่ากัน: Low ≤ 0.406 kW, Medium ≤ 1.386 kW, High สูงกว่านั้น (เกณฑ์หาจากชุดสอน) |
| คุณลักษณะ | `Global_reactive_power`, `Voltage`, `Sub_metering_1`, `2`, `3` |
| ที่ไม่ใช้ | `Global_active_power` (ต้นทางของป้ายกำกับ) และ `Global_intensity` (สัมพันธ์ 0.999 จะเฉลยคำตอบ) |
| แบ่งข้อมูล | สอน 80% (27,334) / ทดสอบ 20% (6,834) แบบสุ่ม |

## ผลลัพธ์ (ชุดทดสอบ)

| โมเดล | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Decision Tree ไม่จำกัดความลึก | 0.669 | 0.668 | 0.670 | 0.669 |
| **Decision Tree (ลึก 8 ชั้น)** | **0.752** | **0.762** | **0.754** | **0.741** |
| KNN (k=5) | 0.724 | 0.724 | 0.725 | 0.718 |
| Logistic Regression | 0.734 | 0.736 | 0.735 | 0.723 |

![Accuracy กับความลึกของต้นไม้](images/3_depth_curve.png)

ต้นไม้ที่ไม่จำกัดความลึกจำชุดสอนได้ 100% แต่ทำนายข้อมูลใหม่ได้แค่ 67% (overfit) พอจำกัดความลึก 8 ชั้น ผลดีขึ้นและต้นไม้เล็กลงมาก (165 ใบ จากเดิม 6,487 ใบ)

![Confusion matrix](images/4_confusion_matrix.png)

ระดับ Low กับ High แยกได้ดี สลับกันแค่ 113 จาก 6,834 ตัวอย่าง ส่วน Medium แยกยากที่สุด (Recall 0.486)

![ความสำคัญของคุณลักษณะ](images/5_feature_importance.png)

Sub_metering_3 (เครื่องทำน้ำอุ่นและแอร์) สำคัญที่สุด (0.695)

## สรุป

Decision Tree ลึก 8 ชั้นจำแนกระดับการใช้ไฟได้ถูก 75.2% โดยไม่ใช้เวลาเป็นคุณลักษณะ เมื่อแบ่งตามเวลา (สอนช่วงแรก ทดสอบช่วงหลัง) ได้ 73.0% ข้อจำกัดคือข้อมูลมาจากบ้านเพียงหลังเดียว และปรับค่าเฉพาะความลึก แนวทางต่อไปคือลอง Random Forest หรือเพิ่มคุณลักษณะจากชั่วโมงก่อนหน้า

## วิธีรัน (Windows)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\jupyter notebook ML03_Power_Classification.ipynb
```

ดาวน์โหลดข้อมูลจาก UCI แล้ววางไฟล์ไว้ที่ `data/household_power_consumption.txt` (ไฟล์ 127 MB ไม่อยู่ใน repository เพราะใหญ่กว่าขีดจำกัด 100 MB ของ GitHub) จากนั้นกด Run All

## อ้างอิง

[1] Hebrail, G., & Berard, A. (2012). Individual household electric power consumption. UCI Machine Learning Repository.

[2] Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth.

[3] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
