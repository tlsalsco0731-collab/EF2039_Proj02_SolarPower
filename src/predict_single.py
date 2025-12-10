# src/predict_single.py

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

PROC_DIR = Path("data") / "processed"
MODEL_DIR = Path("models")


def main():
    # 1. test.csv에서 feature 목록 가져오기
    test = pd.read_csv(PROC_DIR / "test.csv")
    feature_cols = [c for c in test.columns if c != "AC_POWER"]

    print("Feature columns used by the model:")
    print(feature_cols)

    # 2. test 데이터에서 한 행을 샘플로 선택 (여기서는 100번째 행)
    sample = test.iloc[100].copy()

    # (원하면 여기서 sample["hour"] 같은 값들을 수정해서 실험해도 됨)

    # 3. 모델이 기대하는 feature 순서대로 입력 벡터 만들기
    X = sample[feature_cols].values.reshape(1, -1)
    y_true = sample["AC_POWER"]

    # 4. 학습된 Random Forest 모델 불러오기
    model = joblib.load(MODEL_DIR / "rf_baseline.joblib")

    # 5. 예측
    y_pred = model.predict(X)[0]

    print("\n=== Example Prediction ===")
    print("Input features (selected row from test.csv):")
    print(sample[feature_cols])
    print(f"\nTrue AC_POWER     : {y_true:.2f}")
    print(f"Predicted AC_POWER: {y_pred:.2f}")


if __name__ == "__main__":
    main()
