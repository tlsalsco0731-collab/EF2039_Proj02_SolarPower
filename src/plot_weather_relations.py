# src/plot_weather_relations.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PROC_DIR = Path("data") / "processed"
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """전처리된 train.csv를 읽어서 분석용 DataFrame 반환"""
    df = pd.read_csv(PROC_DIR / "train.csv")

    # 혹시 몰라서 컬럼 이름 한번 찍어 보기 (필요 없으면 주석처리해도 됨)
    print("Columns in train.csv:")
    print(df.columns.tolist())

    # 야간 데이터(복사량 0) 제거 – 발전량/상관성 거의 없어서 노이즈
    if "IRRADIATION" in df.columns:
        df = df[df["IRRADIATION"] > 0].copy()

    return df


def scatter_with_trend(df, x_col, y_col, filename, xlabel=None, ylabel=None, title=None):
    """산점도 + 1차 추세선 저장"""
    # NaN 제거
    mask = df[[x_col, y_col]].notna().all(axis=1)
    df = df.loc[mask].copy()

    print(f"{x_col} vs {y_col} -> {len(df)} samples")
    print(f"  {x_col} range: {df[x_col].min():.3f} ~ {df[x_col].max():.3f}")
    print(f"  {y_col} range: {df[y_col].min():.3f} ~ {df[y_col].max():.3f}")

    plt.figure(figsize=(6, 4))

    # 산점도
    plt.scatter(df[x_col], df[y_col], s=8, alpha=0.3)

    # 1차 회귀선
    x = df[x_col].values
    y = df[y_col].values

    if len(x) > 1:
        coeffs = np.polyfit(x, y, 1)  # 1차 직선 적합
        x_line = np.linspace(x.min(), x.max(), 200)
        y_line = np.polyval(coeffs, x_line)
        plt.plot(
            x_line,
            y_line,
            color="red",
            linewidth=3,
            zorder=3,
            label=f"Trend: y = {coeffs[0]:.3f}x + {coeffs[1]:.3f}",
        )
        plt.legend()

    plt.xlabel(xlabel or x_col)
    plt.ylabel(ylabel or y_col)
    plt.title(title or f"{y_col} vs {x_col}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=200)
    plt.close()


def hourly_profile(df, value_col, filename, ylabel=None, title=None):
    """하루 시간대별 평균 프로파일 (예: 시간별 평균 AC 전력)"""
    df = df.copy()
    if "DATE_TIME" in df.columns:
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
        df["hour"] = df["DATE_TIME"].dt.hour
    elif "hour" in df.columns:
        # 우리가 전처리에서 hour feature를 이미 만들어놨다면 그거 사용
        df["hour"] = df["hour"]
    else:
        raise ValueError("No DATE_TIME or hour column found in data.")

    profile = df.groupby("hour")[value_col].mean().reset_index()

    plt.figure(figsize=(6, 4))
    plt.plot(profile["hour"], profile[value_col], marker="o")
    plt.xlabel("Hour of day")
    plt.ylabel(ylabel or value_col)
    plt.title(title or f"Average {value_col} by hour")
    plt.grid(True)
    plt.xticks(range(0, 24, 2))
    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=200)
    plt.close()


def main():
    df = load_data()

    # 혹시 AC_POWER 단위가 너무 크면 kW로 스케일 다운
    if df["AC_POWER"].max() > 10000:
        df["AC_POWER_KW"] = df["AC_POWER"] / 1000.0
        y_col_power = "AC_POWER_KW"
        y_label_power = "AC Power (kW)"
    else:
        y_col_power = "AC_POWER"
        y_label_power = "AC Power"
    
    # 1) 복사량 vs AC 전력
    if "IRRADIATION" in df.columns:
        scatter_with_trend(
            df,
            x_col="IRRADIATION",
            y_col=y_col_power,
            filename="ac_vs_irradiation.png",
            xlabel="Irradiation (W/m^2)",
            ylabel=y_label_power,
            title="AC Power vs Irradiation",
        )

    # 2) 모듈 온도 vs AC 전력
    if "MODULE_TEMPERATURE" in df.columns:
        scatter_with_trend(
            df,
            x_col="MODULE_TEMPERATURE",
            y_col=y_col_power,
            filename="ac_vs_module_temp.png",
            xlabel="Module temperature (°C)",
            ylabel=y_label_power,
            title="AC Power vs Module temperature",
        )

    # 3) 대기 온도 vs AC 전력
    if "AMBIENT_TEMPERATURE" in df.columns:
        scatter_with_trend(
            df,
            x_col="AMBIENT_TEMPERATURE",
            y_col=y_col_power,
            filename="ac_vs_ambient_temp.png",
            xlabel="Ambient temperature (°C)",
            ylabel=y_label_power,
            title="AC Power vs Ambient temperature",
        )

    # 4) 시간대별 평균 프로파일
    hourly_profile(
        df,
        value_col=y_col_power,
        filename="ac_hourly_profile.png",
        ylabel=y_label_power,
        title="Average AC Power by Hour (train set)",
    )

    print("Saved weather relationship plots to:", PLOT_DIR)


if __name__ == "__main__":
    main()
