# prepare_data.py
# เตรียมข้อมูลสัญญาณหัวใจ (ECGCvdata.csv): ลบคอลัมน์รหัส เติมค่าว่าง ทำ scaling และแบ่ง 60/20/20

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LABEL_COL = "ECG_signal"
SEED = 42

def prepare_data():
    path = ROOT / "_data" / "ECGCvdata.csv"
    df = pd.read_csv(path)

    # ตรวจคุณภาพข้อมูลเบื้องต้น
    df.isna().sum().rename("missing_rows").to_csv(ROOT / "_evaluation" / "missing_values.csv")
    pd.Series({
        "rows": len(df),
        "columns": df.shape[1],
        "missing_total": int(df.isna().sum().sum()),
    }, name="value").to_csv(ROOT / "_evaluation" / "data_quality.csv", index_label="item")

    # เลือกเฉพาะฟีเจอร์ตัวเลข (ไม่เอา RECORD และคลาสคำตอบ)
    feat_cols = [c for c in df.columns if c not in ["RECORD", LABEL_COL]]
    feat_cols = df[feat_cols].select_dtypes(include="number").columns.tolist()
    X, y = df[feat_cols], df[LABEL_COL]

    # แบ่ง 60% train / 20% validation / 20% test แบบคงสัดส่วนคลาส
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=SEED)

    # เติมค่าว่างและปรับสเกล โดย fit จาก train เท่านั้น (กัน data leakage)
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_train_s = scl.fit_transform(imp.fit_transform(X_train))
    X_val_s = scl.transform(imp.transform(X_val))
    X_test_s = scl.transform(imp.transform(X_test))

    pd.DataFrame({
        "split": ["train", "validation", "test"],
        "rows": [len(y_train), len(y_val), len(y_test)],
    }).to_csv(ROOT / "_evaluation" / "data_splits.csv", index=False)

    y.value_counts().sort_index().rename("count").to_csv(
        ROOT / "_evaluation" / "class_distribution.csv", index_label="class"
    )

    return X_train_s, y_train.reset_index(drop=True), X_val_s, y_val.reset_index(drop=True), X_test_s, y_test.reset_index(drop=True)
