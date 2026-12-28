# main.py
# ประสานงานทุกขั้นตอนของโปรเจกต์ ML-04-KNN ตามลำดับ
# Output: _result/, _evaluation/, _plot_result/

from prepare_data import ROOT, prepare_data
from train_knn import run_experiments
from plot_results import plot_results


def main():
    # สร้างโฟลเดอร์ผลลัพธ์ล่วงหน้าหากยังไม่มี
    for folder in ["_result", "_evaluation", "_plot_result"]:
        (ROOT / folder).mkdir(exist_ok=True)

    # 1) เตรียมข้อมูล ECG (เติมค่าว่าง, ทำ scaling, แบ่ง train/validation/test แบบ stratified)
    splits = prepare_data()

    # 2) เปรียบเทียบ baseline/metric และจูนค่า k + weights บน validation แล้ววัดผลบน test ครั้งเดียว
    summary_df, tuning_df, test_metrics, cm, labels = run_experiments(splits)

    # 3) บันทึกกราฟสรุปผลลง _plot_result/
    plot_results(splits, summary_df, tuning_df, cm, labels)

    print("เสร็จสิ้น ดูผลได้ที่ _result/, _evaluation/ และ _plot_result/")
    print("Test metrics:", test_metrics)


if __name__ == "__main__":
    main()
