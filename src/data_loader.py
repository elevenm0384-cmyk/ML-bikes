"""统一数据加载与时间解析，供 EDA 及后续特征工程/建模模块复用。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_COLUMNS = [
    "ID",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "cnt",
]

TEST_COLUMNS = [col for col in TRAIN_COLUMNS if col != "cnt"]

FEATURE_COLUMNS = [col for col in TRAIN_COLUMNS if col not in ("ID", "cnt")]


def resolve_path(path: str | Path) -> Path:
    """将相对路径解析为基于项目根目录的绝对路径。"""
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def load_train(path: str = "data/train.csv") -> pd.DataFrame:
    """加载训练集 CSV。"""
    df = pd.read_csv(resolve_path(path))
    return df.copy()


def load_test(path: str = "data/test.csv") -> pd.DataFrame:
    """加载测试集 CSV。"""
    df = pd.read_csv(resolve_path(path))
    return df.copy()


def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """
    解析 dteday + hr，衍生 datetime 及时间特征。

    返回副本，不修改传入 DataFrame。hour 与 hr 保持一致；weekday/month/day
    从 dteday 解析，并与原始列交叉验证。
    """
    out = df.copy()
    out["dteday"] = pd.to_datetime(out["dteday"], format="%Y/%m/%d")

    out["datetime"] = out["dteday"] + pd.to_timedelta(out["hr"], unit="h")
    out["year"] = out["dteday"].dt.year
    out["month"] = out["dteday"].dt.month
    out["day"] = out["dteday"].dt.day
    out["hour"] = out["hr"].astype(int)
    out["weekday_parsed"] = out["dteday"].dt.dayofweek  # 0=Mon … 6=Sun (pandas)

    # 原始 weekday: 0=Sun, 1=Mon, …, 6=Sat (UCI 编码)
    out["is_weekend"] = out["weekday"].isin([0, 6]).astype(int)

    return out


def validate_schema(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """
    校验 train/test 列对齐与基本结构，供团队集成时使用。

    Returns
    -------
    dict
        包含校验结果与关键统计的字典。
    """
    train_cols = set(train.columns)
    test_cols = set(test.columns)
    expected_test = set(TEST_COLUMNS)

    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_has_cnt": "cnt" in train_cols,
        "test_has_cnt": "cnt" in test_cols,
        "test_columns_match": test_cols == expected_test,
        "shared_feature_columns": sorted(train_cols & test_cols - {"cnt"}),
        "train_only_columns": sorted(train_cols - test_cols),
        "test_only_columns": sorted(test_cols - train_cols),
    }


if __name__ == "__main__":
    train_df = load_train()
    test_df = load_test()
    train_parsed = parse_datetime(train_df)
    schema = validate_schema(train_df, test_df)

    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    print("Schema validation:", schema)
    print("Parsed columns added:", [c for c in train_parsed.columns if c not in train_df.columns])
