# main.py
# เรียกทำงานตามลำดับ: เตรียมข้อมูล -> เทรน/เทียบ KNN -> วาดกราฟ

from prepare_data import ROOT, prepare_data
from train_knn import run_knn
from plot_results import plot_results

def main():
    for folder in ["_result", "_evaluation", "_plot_result"]:
        (ROOT / folder).mkdir(exist_ok=True)

    # 1) โหลดข้อมูล ECG และแบ่ง train / validation / test
    data = prepare_data()

    # 2) ลองค่า k และบันทึกตารางผลลัพธ์ลง _evaluation/ และ _result/
    summary = run_knn(data)

    # 3) สร้างกราฟลง _plot_result/
    plot_results(data, summary)

    print("เสร็จสิ้น! ดูผลได้ที่ _evaluation/, _result/ และ _plot_result/")

if __name__ == "__main__":
    main()
