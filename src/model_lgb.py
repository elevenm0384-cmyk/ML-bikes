"""LightGBM 模型封装，用于共享单车租借量预测。"""

import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_squared_error


def train_lgb(
    X_train,
    y_train,
    X_val,
    y_val,
    params=None,
    early_stopping_rounds=50,
    verbose=100,
    random_state=42,
):
    """
    训练 LightGBM 回归模型。

    Parameters
    ----------
    X_train, y_train : 训练集
    X_val, y_val : 验证集（用于早停）
    params : dict, 可选
        LightGBM 参数字典，若为 None 则使用默认推荐参数。
    early_stopping_rounds : int
        早停轮数。
    verbose : int
        训练日志输出间隔。
    random_state : int
        随机种子。

    Returns
    -------
    lgb.Booster
        训练好的模型。
    """
    if params is None:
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
            "random_state": random_state,
            "verbose": -1,
        }

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, val_data],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds),
            lgb.log_evaluation(verbose),
        ],
    )

    return model


def predict_lgb(model, X):
    """LightGBM 预测接口。"""
    return model.predict(X, num_iteration=model.best_iteration)


if __name__ == "__main__":
    # 简单自检（需先运行 train.py 生成模型）
    print("LightGBM 模块加载成功。")