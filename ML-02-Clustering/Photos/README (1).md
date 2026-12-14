# การจัดกลุ่มข้อมูล EEG ด้วย K-Means (EEG Clustering)

โปรเจกต์นี้ใช้ K-Means จัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (EEG) แบบไม่ใช้ป้ายกำกับ แล้วนำป้ายกำกับระดับความเครียด (`stress`) มาเทียบภายหลังเพื่อดูว่ากลุ่มที่ได้สอดคล้องกับสภาวะจริงหรือไม่ ผลลัพธ์บันทึกเป็นไฟล์ .csv และแสดงเป็นกราฟ

## ความสำคัญของการจัดกลุ่ม

สัญญาณ EEG มีปริมาณมากและติดป้ายกำกับได้ยากเพราะต้องใช้ผู้เชี่ยวชาญ การจัดกลุ่มช่วยสำรวจว่าข้อมูลแบ่งเป็นรูปแบบใดได้บ้างโดยไม่ต้องมีป้ายกำกับ และบอกได้ว่าคุณลักษณะที่เลือกมีข้อมูลเพียงพอต่อการแยกสภาวะหรือไม่ ก่อนลงทุนสร้างแบบจำลองแบบมีผู้สอน

## ข้อมูลและการตั้งค่าการทดลอง

| รายการ | ค่า |
|---|---|
| ชุดข้อมูล | EEG Emotion and Stress Recognition (Kaggle, `eeg_dataset.csv`) |
| จำนวนตัวอย่าง | 2,000 แถว ไม่มีค่าที่ขาดหาย |
| คุณลักษณะที่ใช้ | `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` |
| ป้ายกำกับ (ใช้ตอนประเมินเท่านั้น) | `stress` = 0 ต่ำ, 1 กลาง, 2 สูง (แต่ละระดับราว 1 ใน 3) |
| การปรับสเกล | StandardScaler (เปรียบเทียบกับ MinMax และ Robust) |
| อัลกอริทึม | K-Means, `n_init=10`, `random_state=42` |
| เลือกค่า k | Elbow (inertia) และ Silhouette, k = 2–10 |
| การแสดงผล | PCA 2 มิติ (PC1+PC2 อธิบายความแปรปรวน 57.6%) |

## แผนภาพการทำงาน

```mermaid
flowchart TD
    A["eeg_dataset.csv"] --> B["เลือกคุณลักษณะ EEG 4 ตัว"]
    B --> C["ปรับสเกล StandardScaler"]
    C --> D["เลือก k: Elbow + Silhouette"]
    D --> E["จัดกลุ่มด้วย K-Means"]
    E --> F["ประเมิน: Silhouette, DBI, ARI, NMI, Purity"]
    F --> G["ปรับ scaler x k แล้ววาดกราฟ"]
    G --> H["บันทึก results/*.csv และ figures/*.png"]
```

## โครงสร้างโปรเจกต์

```text
ML-02-Clustering/
├── k_cluster_run.py      # รันทุกขั้นตอนตามลำดับ
├── load_data.py          # ขั้นที่ 1: โหลดและตรวจข้อมูล -> results/eeg_raw.csv
├── preprocess.py         # ขั้นที่ 2: เลือกคุณลักษณะ + ปรับสเกล -> results/eeg_features.csv
├── k_mean.py             # ขั้นที่ 3: เลือก k + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py         # ขั้นที่ 4: ตัวชี้วัด -> results/evaluation.csv
├── tune_kmean.py         # ขั้นที่ 5: ปรับ scaler x k -> results/tuning_scaler_k.csv
├── plot_result.py        # ขั้นที่ 6: อ่าน csv -> figures/*.png
├── requirements.txt      # ไลบรารีที่ใช้
├── EEG-dataset/          # ข้อมูลดิบ eeg_dataset.csv
├── results/              # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/              # กราฟ .png ทั้งหมด
```

## ผลการจัดกลุ่ม

โมเดลหลัก: StandardScaler, K-Means k = 3 (ตรงกับจำนวนระดับของ `stress`)

| โมเดล | เทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
|---|---|---:|---:|---:|---:|---:|
| K-Means, k = 3 | stress 3 ระดับ | 0.185 | 1.612 | 0.000 | 0.001 | 0.359 |

ค่า Purity ที่ได้เท่ากับการเดาแบบเลือกกลุ่มส่วนใหญ่ (0.35) และ ARI/NMI ใกล้ศูนย์ แปลว่ากลุ่มที่ได้ไม่สัมพันธ์กับระดับความเครียด

![PCA: label จริง เทียบกับผล K-Means](figures/1_cluster_pca_k3.png)

**PCA: label จริง เทียบกับ K-Means (k = 3)** จุดของแต่ละระดับความเครียดปะปนกันทั้งหมด ไม่มีกลุ่มที่แยกชัด

### การเลือกค่า k

![Elbow และ Silhouette](figures/2_elbow_silhouette.png)

เส้น Elbow ลดลงต่อเนื่องโดยไม่มีจุดหักศอกชัดเจน ส่วน Silhouette สูงสุดที่ k = 5 แต่ยังอยู่เพียง 0.193 ซึ่งต่ำ แสดงว่าข้อมูลไม่มีโครงสร้างกลุ่มที่ชัดเจน

## การปรับค่า K-Means

ทดสอบ scaler (standard, minmax, robust) ร่วมกับ k = 2–6

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลที่พบ |
|---|---|---|
| `scaler` | standard, minmax, robust | Silhouette ต่างกันเล็กน้อย (0.18–0.20) ส่วน ARI อยู่ใกล้ศูนย์ทุกแบบ |
| `n_clusters` | 2, 3, 4, 5, 6 | Purity เพิ่มขึ้นตาม k เพียงเพราะจำนวนกลุ่มมากขึ้น ไม่ใช่เพราะแยกได้ดีขึ้น |

![ผลของ scaler และ k](figures/3_tuning_scaler_k.png)

**ข้อสรุป:** การปรับ scaler และค่า k ไม่ทำให้กลุ่มสอดคล้องกับป้ายกำกับมากขึ้น ปัญหาน่าจะอยู่ที่ตัวข้อมูลและคุณลักษณะ ไม่ใช่ตัวพารามิเตอร์

## ติดตั้งบน Windows

ใช้ Python 3.10 ขึ้นไป รันคำสั่งใน PowerShell ที่โฟลเดอร์โปรเจกต์

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ดาวน์โหลดข้อมูลจาก Kaggle แล้ววาง `eeg_dataset.csv` ไว้ใน `EEG-dataset/` จากนั้นรัน

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

## สรุปและวิเคราะห์ผล

K-Means จัดกลุ่มข้อมูลชุดนี้ได้ แต่กลุ่มที่ได้ไม่สอดคล้องกับระดับความเครียด (ARI ≈ 0, Purity ≈ ค่าเดาสุ่ม) ซึ่งอธิบายได้หลายทาง

- คุณลักษณะสถิติพื้นฐาน 4 ตัวอาจมีข้อมูลเกี่ยวกับความเครียดไม่พอ
- ค่าสหสัมพันธ์ระหว่างคุณลักษณะกับ `stress` ใกล้ศูนย์ทั้งหมด (ไม่เกิน 0.05) และ label กระจายเท่ากันเกือบพอดี ซึ่งบ่งว่าข้อมูลอาจเป็นข้อมูลสังเคราะห์ที่ label ไม่ผูกกับสัญญาณ
- K-Means สมมติกลุ่มทรงกลมและอาศัยระยะทาง จึงไม่เหมาะถ้าโครงสร้างจริงซับซ้อน

**ข้อจำกัดและแนวทางต่อไป:** สกัดคุณลักษณะที่เชื่อมกับสรีรวิทยามากขึ้น เช่น band power (delta, theta, alpha, beta) จากสัญญาณดิบ ลองอัลกอริทึมอื่น เช่น Gaussian Mixture หรือ Agglomerative และทดสอบกับชุดข้อมูลที่ label มีความสัมพันธ์กับสัญญาณจริง

## เอกสารอ้างอิง

[1] EEG Emotion and Stress Recognition Dataset, Kaggle (freshersstaff/eeg-emotion-and-stress-recognition-dataset)
