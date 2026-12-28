# prepare_data.py
# โหลด ECGCvdata.csv จัดการค่าว่าง แบ่ง train/validation/test (60/20/20) แบบ stratified
# และปรับสเกลด้วย StandardScaler (fit เฉพาะ train เพื่อป้องกัน data leakage)

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LABEL_COL = "ECG_signal"
DROP_COLS = ["RECORD", LABEL_COL]
SEED = 42


def prepare_data():
    """คืนค่า (X_train, y_train, X_val, y_val, X_test, y_test, feature_names)"""
    data_path = ROOT / "_data" / "ECGCvdata.csv"
    df = pd.read_csv(data_path)

    # บันทึกสรุปคุณภาพข้อมูลเบื้องต้นลง _evaluation/
    missing_series = df.isna().sum().rename("missing_rows")
    missing_series.to_csv(ROOT / "_evaluation" / "missing_values.csv")

    quality = pd.Series({
        "rows": len(df),
        "columns": df.shape[1],
        "missing_total": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }, name="value")
    quality.to_csv(ROOT / "_evaluation" / "data_quality.csv", index_label="item")

    # เลือกเฉพาะคุณลักษณะตัวเลข (ตัดรหัสแถวและคลาสเป้าหมายออก)
    feat_cols = [c for c in df.columns if c not in DROP_COLS]
    feat_cols = df[feat_cols].select_dtypes(include="number").columns.tolist()
    X, y = df[feat_cols], df[LABEL_COL]

    # แบ่ง 60/20/20 แบบ stratified เพื่อคงสัดส่วนทั้ง 4 คลาส (ARR, AFF, CHF, NSR)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=SEED
    )

    # เติมค่าว่างด้วย median และปรับสเกลโดย fit บน train เท่านั้น
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_sc = pd.DataFrame(scaler.fit_transform(imputer.fit_transform(X_train)), columns=feat_cols)
    X_val_sc = pd.DataFrame(scaler.transform(imputer.transform(X_val)), columns=feat_cols)
    X_test_sc = pd.DataFrame(scaler.transform(imputer.transform(X_test)), columns=feat_cols)

    # บันทึกขนาดแต่ละชุดไว้ตรวจทาน
    splits_info = pd.DataFrame({
        "split": ["train", "validation", "test"],
        "rows": [len(y_train), len(y_val), len(y_test)],
    })
    splits_info.to_csv(ROOT / "_evaluation" / "data_splits.csv", index=False)

    return (
        X_train_sc, y_train.reset_index(drop=True),
        X_val_sc, y_val.reset_index(drop=True),
        X_test_sc, y_test.reset_index(drop=True),
        feat_cols,
    )
