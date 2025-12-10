# src/train_mlp.py

import numpy as np
import pandas as pd
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROC_DIR = Path("data") / "processed"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


class SolarDataset(Dataset):
    """PyTorch Dataset for tabular solar power data."""

    def __init__(self, df: pd.DataFrame, target_col: str = "AC_POWER"):
        feature_cols = [c for c in df.columns if c != target_col]
        self.X = torch.from_numpy(df[feature_cols].values).float()
        self.y = torch.from_numpy(df[target_col].values).float().unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MLPRegressor(nn.Module):
    """Simple fully-connected neural network for regression."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def load_splits():
    train = pd.read_csv(PROC_DIR / "train.csv")
    val = pd.read_csv(PROC_DIR / "val.csv")
    test = pd.read_csv(PROC_DIR / "test.csv")

    feature_cols = [c for c in train.columns if c != "AC_POWER"]
    return train, val, test, feature_cols


def evaluate_regression(y_true, y_pred):
    """
    MAE, RMSE, R2 계산 함수.
    (scikit-learn 구버전 호환을 위해 RMSE는 mse의 제곱근으로 직접 계산)
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)  # squared 인자 없이 MSE
    rmse = mse ** 0.5                         # 제곱근 -> RMSE
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2



def main():
    train_df, val_df, test_df, feature_cols = load_splits()

    train_ds = SolarDataset(train_df)
    val_ds = SolarDataset(val_df)
    test_ds = SolarDataset(test_df)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLPRegressor(input_dim=len(feature_cols)).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    num_epochs = 50

    best_val_rmse = float("inf")
    best_state_dict = None

    for epoch in range(num_epochs):
        # ---- training ----
        model.train()
        running_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            preds = model(X_batch)
            loss = criterion(preds, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(X_batch)

        train_loss = running_loss / len(train_ds)

        # ---- validation ----
        model.eval()
        all_true, all_pred = [], []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                preds = model(X_batch)

                all_true.append(y_batch.cpu().numpy())
                all_pred.append(preds.cpu().numpy())

        y_true = np.concatenate(all_true).ravel()
        y_pred = np.concatenate(all_pred).ravel()

        val_mae, val_rmse, val_r2 = evaluate_regression(y_true, y_pred)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state_dict = model.state_dict()

        print(
            f"Epoch {epoch+1:03d} | "
            f"TrainLoss={train_loss:.4f} | "
            f"Val MAE={val_mae:.3f}, RMSE={val_rmse:.3f}, R2={val_r2:.3f}"
        )

    # ----- Test with best model -----
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    model.eval()
    all_true, all_pred = [], []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            preds = model(X_batch)
            all_true.append(y_batch.cpu().numpy())
            all_pred.append(preds.cpu().numpy())

    y_true = np.concatenate(all_true).ravel()
    y_pred = np.concatenate(all_pred).ravel()

    test_mae, test_rmse, test_r2 = evaluate_regression(y_true, y_pred)
    print("== MLP Test Performance ==")
    print(f"MAE={test_mae:.3f}, RMSE={test_rmse:.3f}, R2={test_r2:.3f}")

    # Save model weights
    torch.save(model.state_dict(), MODEL_DIR / "mlp_solar.pth")


if __name__ == "__main__":
    main()
