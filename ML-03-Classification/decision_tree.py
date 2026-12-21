# decision_tree.py
# ขั้นตอนที่ 4: สอนโมเดลพื้นฐาน 3 แบบ แล้วเปรียบเทียบกัน (ยังไม่ปรับค่า)
#   - Decision Tree      ตั้งคำถามแบบ "ถ้า...แล้ว..." ต่อกันเป็นชั้นๆ (ค่าเริ่มต้น ไม่จำกัดความลึก)
#   - KNN (k=5)          ดู 5 ตัวอย่างที่ใกล้ที่สุดแล้วโหวต
#   - Logistic Regression ใช้สมการเส้นตรงคำนวณความน่าจะเป็นของแต่ละระดับ
# เปรียบเทียบด้วย Cross-validation 5 ส่วน "บนชุดสอนเท่านั้น"
# (ยังไม่แตะชุดทดสอบ เพราะถ้าเลือกโมเดลจากชุดทดสอบ ผลจะดูดีเกินจริง)
# รันเดี่ยวได้: python decision_tree.py (ต้องรัน preprocess.py มาก่อน)
# Output: result_csv/04_model_compare.csv, result_plot/04_model_compare.png,
#         model/dt_base.pkl, knn.pkl, logreg.pkl

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score
from load_data import make_folders, CSV_DIR, PLOT_DIR, MODEL_DIR
from preprocess import load_train_test, SEED


def get_models():
    """คืนโมเดล 3 แบบ ในรูป {ชื่อ: (ชื่อไฟล์, โมเดล)}"""
    # KNN และ Logistic Regression ต้องปรับสเกลก่อน เพราะ KNN วัดระยะทาง
    # (Voltage ราว 240 จะกลบค่าอื่นที่เล็กกว่า) ส่วน Decision Tree ไม่ต้อง เพราะแค่เทียบค่ากับจุดตัด
    return {
        "Decision Tree": ("dt_base.pkl", DecisionTreeClassifier(random_state=SEED)),
        "KNN (k=5)": ("knn.pkl", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))),
        "Logistic Regression": ("logreg.pkl", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    }


def main():
    make_folders()
    X_train, X_test, y_train, y_test = load_train_test()

    rows = []
    for name, (file_name, model) in get_models().items():
        # CV 5 ส่วน: แบ่งชุดสอนเป็น 5 ส่วน สลับเอา 1 ส่วนไปตรวจสอบ ที่เหลือใช้สอน แล้วเฉลี่ย
        cv_acc = cross_val_score(model, X_train, y_train, cv=5).mean()
        model.fit(X_train, y_train)                       # สอนใหม่ด้วยชุดสอนทั้งหมด
        train_acc = model.score(X_train, y_train)
        joblib.dump(model, os.path.join(MODEL_DIR, file_name))
        rows.append({"model": name, "cv_accuracy": cv_acc, "train_accuracy": train_acc})
        print(f"{name}: CV accuracy = {cv_acc:.3f}, train accuracy = {train_acc:.3f}")

    # ถ้า train accuracy สูงกว่า CV accuracy มาก แปลว่า overfit (จำชุดสอนมากเกินไป)
    tree = joblib.load(os.path.join(MODEL_DIR, "dt_base.pkl"))
    print("\nDecision Tree ค่าเริ่มต้น: ลึก", tree.get_depth(), "ชั้น,", tree.get_n_leaves(), "ใบ")

    result = pd.DataFrame(rows).round(4)
    result.to_csv(os.path.join(CSV_DIR, "04_model_compare.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(result["model"], result["cv_accuracy"], color=["tab:blue", "tab:orange", "tab:green"])
    for i, v in enumerate(result["cv_accuracy"]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
    ax.set_ylim(0, 1); ax.set_ylabel("CV accuracy (train set)")
    ax.set_title("Model comparison (5-fold cross-validation)")
    fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "04_model_compare.png"), dpi=150)
    print("\nบันทึกแล้ว -> result_csv/04_model_compare.csv, result_plot/04_model_compare.png, model/*.pkl")


if __name__ == "__main__":
    main()
