# src/predict_save.py

import pandas as pd
import joblib
from pathlib import Path

PROC_DIR = Path("data") / "processed"
MODEL_DIR = Path("models")

def main():
    # 1. test 데이터 읽기
    test = pd.read_csv(PROC_DIR / "test.csv")
    feature_cols = [c for c in test.columns if c != "AC_POWER"]

    X_test = test[feature_cols].values
    y_true = test["AC_POWER"].values

    # 2. 학습된 모델 불러오기 (Random Forest 예시)
    rf = joblib.load(MODEL_DIR / "rf_baseline.joblib")

    # 3. 예측
    y_pred = rf.predict(X_test)

    # 4. test 데이터프레임에 예측값 추가
    test["AC_POWER_PRED_RF"] = y_pred

    # 5. 저장
    out_path = PROC_DIR / "test_with_pred_rf.csv"
    test.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()
