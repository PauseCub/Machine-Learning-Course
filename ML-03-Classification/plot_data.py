# plot_data.py
# ขั้นตอนที่ 3: ดูข้อมูลด้วยกราฟก่อนสร้างโมเดล
#   02_usage_by_hour.png    การใช้ไฟเฉลี่ยในแต่ละชั่วโมงของวัน
#   02_power_histogram.png  การกระจายของ Global_active_power พร้อมเส้นแบ่งระดับ
#   02_features_by_level.png คุณลักษณะแต่ละตัวในแต่ละระดับการใช้ไฟ
#   02_correlation.png      ความสัมพันธ์ระหว่างคอลัมน์ (ดูว่าทำไมต้องตัด Global_intensity)
# รันเดี่ยวได้: python plot_data.py (ต้องรัน preprocess.py มาก่อน)

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")                    # วาดลงไฟล์ ไม่ต้องเปิดหน้าต่างกราฟ
import matplotlib.pyplot as plt
from load_data import make_folders, PLOT_DIR
from preprocess import (HOURLY_FILE, THRESHOLD_FILE, FEATURES, LABEL, CLASS_NAMES,
                        TARGET_SOURCE, load_frames)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, name), dpi=150)
    plt.close(fig)


def main():
    make_folders()
    hourly = pd.read_csv(HOURLY_FILE, index_col="datetime", parse_dates=True)
    train, _ = load_frames()
    th = pd.read_csv(THRESHOLD_FILE).set_index("name")["value"]

    # กราฟ 1: ค่าเฉลี่ยกำลังไฟแยกตามชั่วโมง (0-23)
    by_hour = hourly.groupby(hourly.index.hour)[TARGET_SOURCE].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(by_hour.index, by_hour.values, color="tab:blue")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Average Global_active_power (kW)")
    ax.set_title("Average power usage by hour of day")
    save(fig, "02_usage_by_hour.png")

    # กราฟ 2: ฮิสโตแกรมของกำลังไฟ พร้อมเส้นแบ่งระดับ
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(train[TARGET_SOURCE], bins=60, color="tab:gray")
    ax.axvline(th["low_medium"], color="tab:green", ls="--", label=f"Low | Medium ({th['low_medium']:.2f} kW)")
    ax.axvline(th["medium_high"], color="tab:red", ls="--", label=f"Medium | High ({th['medium_high']:.2f} kW)")
    ax.set_xlabel("Global_active_power (kW)"); ax.set_ylabel("Number of hours")
    ax.set_title("Distribution of power usage and class thresholds"); ax.legend()
    save(fig, "02_power_histogram.png")

    # กราฟ 3: boxplot ของคุณลักษณะแยกตามระดับ (ไม่แสดงค่าผิดปกติเพื่อให้อ่านง่าย)
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(16, 4))
    for ax, col in zip(axes, FEATURES):
        ax.boxplot([train[train[LABEL] == c][col] for c in CLASS_NAMES], showfliers=False)
        ax.set_xticklabels(CLASS_NAMES); ax.set_title(col, fontsize=10)
    fig.suptitle("Features by usage level")
    save(fig, "02_features_by_level.png")

    # กราฟ 4: ความสัมพันธ์ระหว่างคอลัมน์ทุกตัว (ใกล้ 1 = ขึ้นลงตามกันเกือบหมด)
    corr = hourly.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.values[i, j]) > 0.6 else "black")
    fig.colorbar(im); ax.set_title("Correlation between columns")
    save(fig, "02_correlation.png")

    print("Global_active_power กับ Global_intensity สัมพันธ์กัน:",
          round(corr.loc[TARGET_SOURCE, "Global_intensity"], 3))
    print("บันทึกกราฟ 4 รูปลง result_plot/ แล้ว")


if __name__ == "__main__":
    main()
