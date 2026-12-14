# การจัดกลุ่มข้อมูล EEG ด้วย K-Means (EEG Clustering)

โปรเจกต์นี้ใช้ K-Means จัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (EEG) แบบไม่ใช้ป้ายกำกับ แล้วนำป้ายกำกับระดับความเครียด (`stress`) มาเทียบภายหลังเพื่อดูว่ากลุ่มที่ได้สอดคล้องกับสภาวะจริงหรือไม่ ผลลัพธ์บันทึกเป็นไฟล์ .csv และแสดงเป็นกราฟ

## ความสำคัญของการจัดกลุ่ม

สัญญาณ EEG มีปริมาณมากและติดป้ายกำกับได้ยากเพราะต้องใช้ผู้เชี่ยวชาญ การจัดกลุ่มช่วยสำรวจว่าข้อมูลแบ่งเป็นรูปแบบใดได้บ้างโดยไม่ต้องมีป้ายกำกับ และบอกได้ว่าคุณลักษณะที่เลือกมีข้อมูลเพียงพอต่อการแยกสภาวะหรือไม่ ก่อนลงทุนสร้างแบบจำลองแบบมีผู้สอน

## หลักการทำงานของ K-Means

K-Means แบ่งข้อมูลเป็น k กลุ่มโดยอาศัยระยะทาง ทำซ้ำตามขั้นตอนนี้

1. เลือกจุดศูนย์กลางเริ่มต้น k จุด (`init`: k-means++ หรือสุ่ม)
2. จัดแต่ละตัวอย่างเข้ากลุ่มที่จุดศูนย์กลางอยู่ใกล้ที่สุด
3. คำนวณจุดศูนย์กลางของแต่ละกลุ่มใหม่จากค่าเฉลี่ยของสมาชิก
4. ทำข้อ 2–3 ซ้ำจนกลุ่มไม่เปลี่ยน หรือครบ `max_iter` รอบ

ค่า **inertia** คือผลรวมระยะทางกำลังสองจากแต่ละจุดถึงจุดศูนย์กลางกลุ่ม ยิ่งต่ำยิ่งแน่น เนื่องจากผลขึ้นกับจุดเริ่มต้น จึงรันหลายรอบ (`n_init`) แล้วเลือกรอบที่ inertia ต่ำสุด และเพราะใช้ระยะทาง จึงต้องปรับสเกลคุณลักษณะก่อนเสมอ

## ผลลัพธ์ที่คาดว่าจะได้

ก่อนทดลองคาดไว้ว่า ถ้าสัญญาณ EEG สะท้อนระดับความเครียด กลุ่มที่ได้จะมี ARI และ NMI สูงกว่าการสุ่มอย่างเห็นได้ชัด และ Purity สูงกว่าการเดาป้ายกำกับส่วนใหญ่ อย่างไรก็ตามคุณลักษณะที่ใช้มีเพียงสถิติพื้นฐาน 4 ตัว จึงคาดว่าการแยกอาจไม่ชัดเจนนัก (ผลจริงดูหัวข้อ "สรุปและวิเคราะห์ผล")

## ข้อมูลและการตั้งค่าการทดลอง

| รายการ | ค่า |
|---|---|
| ชุดข้อมูล | EEG Emotion and Stress Recognition (Kaggle, `eeg_dataset.csv`) |
| จำนวนตัวอย่าง | 2,000 แถว ไม่มีค่าที่ขาดหาย |
| คุณลักษณะที่ใช้ | `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` |
| ป้ายกำกับ (ใช้ตอนประเมินเท่านั้น) | `stress` = 0 ต่ำ, 1 กลาง, 2 สูง (แต่ละระดับราว 1 ใน 3) |
| การปรับสเกล | StandardScaler (เปรียบเทียบกับ MinMax และ Robust ในขั้นปรับค่า) |
| อัลกอริทึม | K-Means, `n_init=10`, `random_state=42` |
| เลือกค่า k | Elbow (inertia) และ Silhouette, k = 2–10 |
| โมเดลหลัก | k = 3 (เทียบ stress 3 ระดับ) และ k = 2 (เทียบ เครียดสูง/ไม่สูง) |
| การแสดงผล | PCA 2 มิติ (PC1+PC2 อธิบายความแปรปรวน 57.6%) |

## แผนภาพการทำงาน

```mermaid
flowchart TD
    A["EEG-dataset/eeg_dataset.csv"] --> B["load_data: โหลดและตรวจข้อมูล"]
    B --> C["preprocess: เลือกคุณลักษณะ + StandardScaler"]
    C --> D["k_mean: เลือก k ด้วย Elbow + Silhouette"]
    D --> E["k_mean: จัดกลุ่ม K-Means (k=3, k=2) + PCA"]
    E --> F["evaluation: Silhouette, DBI, CH, ARI, NMI, Purity"]
    F --> G["tune_kmean: ปรับ scaler, k, init, n_init, max_iter, algorithm"]
    G --> H["plot_result: วาดกราฟลง Photos/"]
    H --> I["วิเคราะห์และสรุปผล"]
```

## โครงสร้างโปรเจกต์

```text
ML-02-Clustering/
├── k_cluster_run.py      # รันทุกขั้นตอนตามลำดับ
├── load_data.py          # ขั้นที่ 1: โหลดและตรวจข้อมูล -> results/eeg_raw.csv
├── preprocess.py         # ขั้นที่ 2: เลือกคุณลักษณะ + ปรับสเกล -> results/eeg_features.csv
├── k_mean.py             # ขั้นที่ 3: เลือก k + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py         # ขั้นที่ 4: ตัวชี้วัด -> results/evaluation.csv, crosstab_*.csv
├── tune_kmean.py         # ขั้นที่ 5: ปรับค่า -> results/tuning_*.csv
├── plot_result.py        # ขั้นที่ 6: อ่าน csv -> Photos/*.png
├── requirements.txt      # ไลบรารีที่ใช้
├── EEG-dataset/          # ข้อมูลดิบ eeg_dataset.csv
├── results/              # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── Photos/               # กราฟ .png ทั้งหมด
```

## ผลการจัดกลุ่ม

| โมเดล | เทียบกับ | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI | Purity | Purity ของการเดาส่วนใหญ่ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| K-Means, k = 3 | stress 3 ระดับ | 0.185 | 1.612 | 455.3 | 0.000 | 0.001 | 0.359 | 0.350 |
| K-Means, k = 2 | เครียดสูง / ไม่สูง | 0.188 | 1.897 | 479.1 | 0.000 | 0.000 | 0.651 | 0.651 |

Purity ของทั้งสองโมเดลเท่ากับหรือเกือบเท่าการเดาป้ายกำกับส่วนใหญ่ และ ARI/NMI ใกล้ศูนย์ แปลว่ากลุ่มที่ได้ไม่สัมพันธ์กับระดับความเครียด

![PCA: label จริง เทียบกับผล K-Means (k = 3)](Photos/1_cluster_pca_k3.png)

**PCA: label จริง เทียบกับ K-Means (k = 3)** จุดของแต่ละระดับความเครียดปะปนกันทั้งหมด ไม่มีกลุ่มที่แยกชัด

![PCA ผล K-Means (k = 2)](Photos/2_cluster_pca_k2.png)

**PCA: K-Means (k = 2)** วงกลมคือตัวอย่างที่เครียดสูงจริง กระจายอยู่ทั้งสองกลุ่ม

![ตารางไขว้ k = 3](Photos/5_crosstab_k3.png)
![ตารางไขว้ k = 2](Photos/6_crosstab_k2.png)

**ตารางไขว้** ทุกระดับความเครียดกระจายอยู่ในทุกกลุ่มใกล้เคียงกัน

![เปรียบเทียบตัวชี้วัด](Photos/7_evaluation.png)

![การกระจายของคุณลักษณะแยกตามระดับความเครียด](Photos/3_feature_boxplot.png)

**การกระจายของคุณลักษณะ** ทั้งสามระดับความเครียดมีช่วงค่าและค่ากลางใกล้เคียงกันในทุกคุณลักษณะ จึงอธิบายได้ว่าทำไม K-Means แยกไม่ได้

### การเลือกค่า k

![Elbow และ Silhouette](Photos/4_elbow_silhouette.png)

เส้น Elbow ลดลงต่อเนื่องโดยไม่มีจุดหักศอกชัดเจน ส่วน Silhouette สูงสุดที่ k = 5 แต่มีค่าเพียง 0.193 ซึ่งต่ำ แสดงว่าข้อมูลไม่มีโครงสร้างกลุ่มที่ชัดเจน

## การปรับค่า K-Means

ทดสอบ grid search ครบ 540 ชุดค่า (3 scaler x 5 ค่า k x 2 init x 3 n_init x 3 max_iter x 2 algorithm) และทดสอบความเสถียรด้วย random seed 10 ค่า

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลที่พบ (standard, k = 3) |
|---|---|---|
| `scaler` | standard, minmax, robust | Silhouette ต่างกันเล็กน้อย (0.18–0.20) ARI ใกล้ศูนย์ทุกแบบ |
| `n_clusters` | 2, 3, 4, 5, 6 | Purity เพิ่มตาม k เพียงเพราะกลุ่มมากขึ้น ไม่ใช่เพราะแยกได้ดีขึ้น |
| `init` | k-means++, random | inertia เฉลี่ยใกล้เคียงกัน (5,503 และ 5,498) |
| `n_init` | 1, 10, 20 | ค่ามากขึ้นให้ inertia ต่ำลงและเสถียรขึ้น (ส่วนเบี่ยงเบนมาตรฐานของ inertia กับ k-means++ ลดจาก 13.3 เหลือ 1.0) |
| `max_iter` | 10, 100, 300 | 10 รอบยังไม่ลู่เข้าเต็มที่ ส่วน 100 กับ 300 ให้ผลเท่ากัน |
| `algorithm` | lloyd, elkan | ให้ผลเหมือนกันทุกประการ |

ทั้ง 540 ชุดค่ามี ARI อยู่ระหว่าง -0.0008 ถึง 0.0012 และ Purity ระหว่าง 0.350 ถึง 0.369

![ผลของ scaler และ k](Photos/8_tuning_scaler_k.png)
![ผลของแต่ละพารามิเตอร์](Photos/9_tuning_params.png)
![ความเสถียรของ init และ n_init](Photos/10_tuning_stability.png)

**ข้อสรุป:** การปรับค่าทำให้ผลนิ่งและเสถียรขึ้น (โดยเฉพาะ `n_init`) แต่ไม่ทำให้กลุ่มสอดคล้องกับป้ายกำกับมากขึ้น ปัญหาน่าจะอยู่ที่ตัวข้อมูลและคุณลักษณะ ไม่ใช่ตัวพารามิเตอร์

## ติดตั้งบน Windows

ใช้ Python 3.10 ขึ้นไป รันคำสั่งใน PowerShell ที่โฟลเดอร์โปรเจกต์

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

ข้อมูลอยู่ใน `EEG-dataset/eeg_dataset.csv` แล้ว (ดาวน์โหลดต้นฉบับได้จาก Kaggle) จากนั้นรัน

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

## สรุปและวิเคราะห์ผล

ผลไม่เป็นไปตามที่คาดไว้ K-Means จัดกลุ่มข้อมูลชุดนี้ได้ แต่กลุ่มที่ได้ไม่สอดคล้องกับระดับความเครียด (ARI ≈ 0, Purity ≈ ค่าเดาส่วนใหญ่) ซึ่งอธิบายได้หลายทาง

- คุณลักษณะสถิติพื้นฐาน 4 ตัวอาจมีข้อมูลเกี่ยวกับความเครียดไม่พอ
- ค่าสหสัมพันธ์ระหว่างคุณลักษณะกับ `stress` ใกล้ศูนย์ทั้งหมด (ไม่เกิน 0.05) และป้ายกำกับกระจายเท่ากันเกือบพอดี ซึ่งชี้ว่าข้อมูลอาจเป็นข้อมูลสังเคราะห์ที่ป้ายกำกับไม่ผูกกับสัญญาณ
- K-Means สมมติกลุ่มทรงกลมและอาศัยระยะทาง จึงไม่เหมาะถ้าโครงสร้างจริงซับซ้อน

**ข้อจำกัดและแนวทางต่อไป:** สกัดคุณลักษณะที่เชื่อมกับสรีรวิทยามากขึ้น เช่น band power (delta, theta, alpha, beta) จากสัญญาณดิบ ลองอัลกอริทึมอื่น เช่น Gaussian Mixture หรือ Agglomerative และทดสอบกับชุดข้อมูลที่ป้ายกำกับมีความสัมพันธ์กับสัญญาณจริง

## เอกสารอ้างอิง

[1] EEG Emotion and Stress Recognition Dataset, Kaggle (freshersstaff/eeg-emotion-and-stress-recognition-dataset)

[2] Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory, 28*(2), 129–137.

[3] Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65.

[4] Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification, 2*, 193–218.

[5] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
