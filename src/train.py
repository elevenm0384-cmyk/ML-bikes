"""模型训练主脚本：基线线性回归 + LightGBM。"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# 添加 src 到路径以便导入
sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_engineering import build_feature_matrices
from model_lgb import train_lgb, predict_lgb

# ==================== 配置 ====================
RANDOM_STATE = 42
VAL_SIZE = 0.2  # 验证集比例（按时间顺序取最后部分）
USE_LOG_TRANSFORM = True  # 是否对 cnt 做 log1p 变换
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

# ==================== 加载数据 ====================
print("Loading features...")
X_train, y_train, X_test = build_feature_matrices()
print(f"X_train: {X_train.shape}, y_train: {y_train.shape}, X_test: {X_test.shape}")

# ==================== 按时间顺序划分验证集 ====================
# 假设原始数据按时间排序（通常如此，若不放心可显式排序）
n = len(X_train)
n_val = int(n * VAL_SIZE)
X_val = X_train.iloc[-n_val:]
y_val = y_train.iloc[-n_val:]
X_train = X_train.iloc[:-n_val]
y_train = y_train.iloc[:-n_val]
print(f"Train size: {len(X_train)}, Val size: {len(X_val)}")

# ==================== 目标变换 ====================
if USE_LOG_TRANSFORM:
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)
    target_transform = "log1p"
else:
    y_train_log = y_train
    y_val_log = y_val
    target_transform = "identity"
print(f"Target transform: {target_transform}")

# ==================== 1. 基线模型：线性回归 ====================
print("\n--- Training Linear Regression (baseline) ---")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

lr = LinearRegression()
lr.fit(X_train_scaled, y_train_log)
y_pred_lr_log = lr.predict(X_val_scaled)
if USE_LOG_TRANSFORM:
    y_pred_lr = np.expm1(y_pred_lr_log)
    y_val_raw = y_val
else:
    y_pred_lr = y_pred_lr_log
    y_val_raw = y_val
mse_lr = mean_squared_error(y_val_raw, y_pred_lr)
print(f"Linear Regression MSE on validation: {mse_lr:.2f}")

# 保存线性回归模型及 scaler（便于对比）
joblib.dump(lr, MODEL_DIR / "linear_regression.pkl")
joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

# ==================== 2. 主模型：LightGBM ====================
print("\n--- Training LightGBM (main model) ---")
params = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "num_leaves": 63,
    "max_depth": -1,
    "learning_rate": 0.05,
    "n_estimators": 1000,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "min_child_samples": 20,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}

lgb_model = train_lgb(
    X_train,
    y_train_log,
    X_val,
    y_val_log,
    params=params,
    early_stopping_rounds=50,
    verbose=100,
)

# 验证集预测
y_pred_lgb_log = predict_lgb(lgb_model, X_val)
if USE_LOG_TRANSFORM:
    y_pred_lgb = np.expm1(y_pred_lgb_log)
else:
    y_pred_lgb = y_pred_lgb_log
mse_lgb = mean_squared_error(y_val_raw, y_pred_lgb)
print(f"LightGBM MSE on validation: {mse_lgb:.2f}")

# 保存 LightGBM 模型
joblib.dump(lgb_model, MODEL_DIR / "final_model.pkl")
print(f"Model saved to {MODEL_DIR / 'final_model.pkl'}")

# ==================== 3. 模型对比摘要 ====================
print("\n=== Model Performance Summary ===")
print(f"Linear Regression  MSE: {mse_lr:.2f}")
print(f"LightGBM           MSE: {mse_lgb:.2f}")
print(f"Improvement: {100 * (mse_lr - mse_lgb) / mse_lr:.1f}%")

# 保存性能摘要
summary = pd.DataFrame(
    {
        "model": ["LinearRegression", "LightGBM"],
        "val_mse": [mse_lr, mse_lgb],
        "transform": [target_transform, target_transform],
    }
)
summary.to_csv(MODEL_DIR / "model_performance.csv", index=False)
print("\nPerformance summary saved to models/model_performance.csv")

# ==================== 4. 可选：生成测试预测（供④步使用） ====================
# 此处仅演示，实际由 predict.py 负责
if __name__ == "__main__":
    print("\nTraining completed. To generate submission, run src/predict.py")