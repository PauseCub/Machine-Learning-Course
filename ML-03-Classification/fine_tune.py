# fine_tune.py
# ขั้นตอนที่ 5: ปรับค่าของ Decision Tree โดยลองความลึก (max_depth) ตั้งแต่ 1 ถึง 20
#   max_depth = ความลึกสูงสุดของต้นไม้ ลึกเกินไปจะจำชุดสอนมากเกินไป (overfit)
# ดู 2 ค่าในแต่ละความลึก: ความแม่นยำบนชุดสอน และบนชุดตรวจสอบ (Cross-validation)
# ถ้าชุดสอนสูงขึ้นเรื่อยๆ แต่ชุดตรวจสอบหยุดสูงหรือตกลง แปลว่าเริ่ม overfit
# เลือกความลึกที่ CV สูงที่สุด
# รันเดี่ยวได้: python fine_tune.py (ต้องรัน preprocess.py มาก่อน)
# Output: result_csv/05_depth_table.csv, 05_best_depth.csv,
#         result_plot/05_depth_curve.png, model/dt_best.pkl

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from load_data import make_folders, CSV_DIR, PLOT_DIR, MODEL_DIR
from preprocess import load_train_test, SEED

BEST_MODEL_FILE = os.path.join(MODEL_DIR, "dt_best.pkl")


def main():
    make_folders()
    X_train, X_test, y_train, y_test = load_train_test()

    rows = []
    for depth in range(1, 21):
        tree = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        cv_acc = cross_val_score(tree, X_train, y_train, cv=5).mean()    # ชุดตรวจสอบ
        train_acc = tree.fit(X_train, y_train).score(X_train, y_train)   # ชุดสอน
        rows.append({"depth": depth, "train_acc": train_acc, "cv_acc": cv_acc})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(CSV_DIR, "05_depth_table.csv"), index=False)

    # เลือกความลึกที่ CV accuracy สูงที่สุด
    best_depth = int(table.loc[table["cv_acc"].idxmax(), "depth"])
    pd.DataFrame({"best_depth": [best_depth], "cv_accuracy": [table["cv_acc"].max()]}
                 ).to_csv(os.path.join(CSV_DIR, "05_best_depth.csv"), index=False)
    print(table.to_string(index=False))
    print("\nความลึกที่ CV accuracy สูงที่สุด:", best_depth)

    # สอนต้นไม้ด้วยความลึกที่เลือก แล้วบันทึกไว้ให้ dt_test.py ใช้ต่อ
    best_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=SEED).fit(X_train, y_train)
    joblib.dump(best_tree, BEST_MODEL_FILE)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(table["depth"], table["train_acc"], "o-", label="Train")
    ax.plot(table["depth"], table["cv_acc"], "s-", label="Cross-validation")
    ax.axvline(best_depth, color="gray", ls="--", label=f"best depth = {best_depth}")
    ax.set_xlabel("max_depth"); ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs tree depth"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "05_depth_curve.png"), dpi=150)
    print("บันทึกแล้ว -> result_csv/05_*.csv, result_plot/05_depth_curve.png, model/dt_best.pkl")


if __name__ == "__main__":
    main()
