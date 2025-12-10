# src/train_baseline.py

import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

PROC_DIR = Path("data") / "processed"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def load_splits():
    train = pd.read_csv(PROC_DIR / "train.csv")
    val = pd.read_csv(PROC_DIR / "val.csv")
    test = pd.read_csv(PROC_DIR / "test.csv")

    feature_cols = [c for c in train.columns if c != "AC_POWER"]

    X_train, y_train = train[feature_cols].values, train["AC_POWER"].values
    X_val, y_val = val[feature_cols].values, val["AC_POWER"].values
    X_test, y_test = test[feature_cols].values, test["AC_POWER"].values

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_cols


def evaluate(y_true, y_pred, prefix=""):
    """
    Compute MAE, RMSE, R2.
    (RMSE는 오래된 scikit-learn 버전 호환을 위해
    mean_squared_error -> 제곱근을 직접 취해서 계산한다.)
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)   # squared 인자 없이 MSE 계산
    rmse = mse ** 0.5                          # 제곱근 => RMSE
    r2 = r2_score(y_true, y_pred)
    print(f"[{prefix}] MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")
    return mae, rmse, r2



def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_cols = load_splits()

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    print("== Random Forest Baseline ==")
    evaluate(y_val, y_val_pred, prefix="Validation")
    evaluate(y_test, y_test_pred, prefix="Test")

    # save model
    joblib.dump(model, MODEL_DIR / "rf_baseline.joblib")


if __name__ == "__main__":
    main()
