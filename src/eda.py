"""共享单车租借量 EDA 入口：数据质量检查、可视化与摘要报告生成。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from data_loader import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    load_test,
    load_train,
    parse_datetime,
    validate_schema,
)

FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
SUMMARY_PATH = PROJECT_ROOT / "report" / "eda_summary.md"

WEATHER_LABELS = {
    1: "晴/少云",
    2: "雾/多云",
    3: "雪/雨",
    4: "极端天气",
}

WEEKDAY_LABELS = {
    0: "周日",
    1: "周一",
    2: "周二",
    3: "周三",
    4: "周四",
    5: "周五",
    6: "周六",
}


def setup_plot_style() -> None:
    """统一绘图风格。"""
    sns.set_theme(style="whitegrid", font="Microsoft YaHei")
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["savefig.dpi"] = 300


def ensure_output_dirs() -> None:
    """创建报告输出目录。"""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)


def check_data_quality(train: pd.DataFrame) -> dict:
    """在训练集上执行数据质量检查（不含 test 目标统计）。"""
    numeric_cols = train.select_dtypes(include="number").columns.tolist()
    categorical_cols = [
        "season",
        "yr",
        "mnth",
        "hr",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
    ]

    missing = train.isna().sum()
    missing_rate = (missing / len(train)).round(6)

    outlier_counts = {}
    for col in numeric_cols:
        if col == "ID":
            continue
        q1 = train[col].quantile(0.25)
        q3 = train[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_counts[col] = int(((train[col] < lower) | (train[col] > upper)).sum())

    cardinality = {col: int(train[col].nunique()) for col in categorical_cols if col in train.columns}

    num = train.select_dtypes(include="number")
    corr_with_cnt = num.corr(numeric_only=True)["cnt"].drop("cnt", errors="ignore").sort_values(
        ascending=False, key=abs
    )
    leakage_suspects = corr_with_cnt[corr_with_cnt.abs() > 0.95].index.tolist()

    cnt_skew = float(stats.skew(train["cnt"]))
    cnt_kurt = float(stats.kurtosis(train["cnt"]))

    return {
        "shape": train.shape,
        "dtypes": train.dtypes.astype(str).to_dict(),
        "missing_count": missing.to_dict(),
        "missing_rate": missing_rate.to_dict(),
        "duplicate_rows": int(train.duplicated().sum()),
        "outlier_counts_iqr": outlier_counts,
        "cardinality": cardinality,
        "cnt_skew": cnt_skew,
        "cnt_kurtosis": cnt_kurt,
        "cnt_mean": float(train["cnt"].mean()),
        "cnt_median": float(train["cnt"].median()),
        "cnt_std": float(train["cnt"].std()),
        "corr_with_cnt": corr_with_cnt.to_dict(),
        "leakage_suspects": leakage_suspects,
        "weathersit_counts": train["weathersit"].value_counts().sort_index().to_dict(),
        "temp_atemp_corr": float(train["temp"].corr(train["atemp"])),
    }


def plot_cnt_distribution(train: pd.DataFrame, quality: dict) -> Path:
    """cnt 分布直方图 + KDE。"""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(train["cnt"], kde=True, bins=50, ax=ax, color="#4C72B0")
    ax.axvline(quality["cnt_mean"], color="red", linestyle="--", label=f"均值={quality['cnt_mean']:.1f}")
    ax.axvline(quality["cnt_median"], color="green", linestyle="--", label=f"中位数={quality['cnt_median']:.1f}")
    ax.set_title("目标变量 cnt 分布")
    ax.set_xlabel("租借量 (cnt)")
    ax.set_ylabel("频数")
    ax.legend(title=f"偏度={quality['cnt_skew']:.2f}")
    path = FIGURES_DIR / "01_cnt_distribution.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_hour_vs_cnt(train: pd.DataFrame) -> Path:
    """hour 与 cnt 箱线图。"""
    fig, ax = plt.subplots(figsize=(12, 6))
    order = list(range(24))
    sns.boxplot(data=train, x="hr", y="cnt", order=order, ax=ax, color="#55A868", fliersize=2)
    hour_mean = train.groupby("hr", observed=True)["cnt"].mean()
    ax2 = ax.twinx()
    ax2.plot(order, hour_mean.reindex(order).values, color="#C44E52", marker="o", label="小时均值")
    ax2.set_ylabel("均值 (cnt)")
    ax.set_title("小时 (hr) 与租借量关系")
    ax.set_xlabel("小时 (0-23)")
    ax.set_ylabel("租借量 (cnt)")
    path = FIGURES_DIR / "02_hour_vs_cnt.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_temp_vs_cnt(train: pd.DataFrame) -> Path:
    """温度与 cnt 分箱均值曲线。"""
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.linspace(train["temp"].min(), train["temp"].max(), 20)
    train_binned = train.assign(temp_bin=pd.cut(train["temp"], bins=bins))
    binned_mean = (
        train_binned.groupby("temp_bin", observed=True)["cnt"]
        .mean()
        .reset_index()
    )
    binned_mean["temp_mid"] = binned_mean["temp_bin"].apply(lambda x: x.mid)
    ax.scatter(train["temp"], train["cnt"], alpha=0.15, s=8, color="#4C72B0", label="原始样本")
    ax.plot(
        binned_mean["temp_mid"],
        binned_mean["cnt"],
        color="#C44E52",
        linewidth=2,
        marker="o",
        label="分箱均值",
    )
    ax.set_title("温度 (temp) 与租借量关系")
    ax.set_xlabel("归一化温度 (temp)")
    ax.set_ylabel("租借量 (cnt)")
    ax.legend()
    path = FIGURES_DIR / "03_temp_vs_cnt.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_weather_vs_cnt(train: pd.DataFrame) -> Path:
    """weathersit 分组箱线图。"""
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df = train.assign(
        weather_label=train["weathersit"].map(WEATHER_LABELS).astype("category")
    )
    order = [WEATHER_LABELS[k] for k in sorted(WEATHER_LABELS)]
    sns.boxplot(
        data=plot_df,
        x="weather_label",
        y="cnt",
        hue="weather_label",
        order=order,
        ax=ax,
        palette="Set2",
        legend=False,
    )
    ax.set_title("天气 (weathersit) 与租借量关系")
    ax.set_xlabel("天气类型")
    ax.set_ylabel("租借量 (cnt)")
    path = FIGURES_DIR / "04_weather_vs_cnt.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_weekday_hour_heatmap(train: pd.DataFrame) -> Path:
    """weekday × hour 租借量热力图。"""
    pivot = (
        train.pivot_table(index="weekday", columns="hr", values="cnt", aggfunc="mean")
        .reindex(index=sorted(train["weekday"].unique()))
    )
    pivot.index = [WEEKDAY_LABELS.get(i, str(i)) for i in pivot.index]
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(pivot, cmap="YlOrRd", annot=False, ax=ax, cbar_kws={"label": "平均 cnt"})
    ax.set_title("星期 × 小时 租借量热力图")
    ax.set_xlabel("小时 (hr)")
    ax.set_ylabel("星期")
    path = FIGURES_DIR / "05_weekday_hour_heatmap.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_correlation_matrix(train: pd.DataFrame) -> Path:
    """数值特征相关矩阵。"""
    num_cols = [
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
    corr = train[num_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("数值特征相关矩阵")
    path = FIGURES_DIR / "06_correlation_matrix.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_workingday_holiday_cnt(train: pd.DataFrame) -> Path:
    """工作日/假日与 cnt 对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    wd = train.assign(
        workingday_label=train["workingday"].map({0: "非工作日", 1: "工作日"})
    )
    sns.boxplot(
        data=wd,
        x="workingday_label",
        y="cnt",
        hue="workingday_label",
        ax=axes[0],
        palette="Pastel1",
        legend=False,
    )
    axes[0].set_title("工作日 vs 租借量")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("租借量 (cnt)")

    hd = train.assign(holiday_label=train["holiday"].map({0: "普通日", 1: "假日"}))
    sns.boxplot(
        data=hd,
        x="holiday_label",
        y="cnt",
        hue="holiday_label",
        ax=axes[1],
        palette="Pastel2",
        legend=False,
    )
    axes[1].set_title("假日 vs 租借量")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")

    path = FIGURES_DIR / "07_workingday_holiday_cnt.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_summary(
    train: pd.DataFrame,
    test: pd.DataFrame,
    schema: dict,
    quality: dict,
    figure_paths: list[Path],
) -> str:
    """生成 EDA 摘要 Markdown。"""
    peak_hours = (
        train.groupby("hr", observed=True)["cnt"]
        .mean()
        .sort_values(ascending=False)
        .head(3)
    )
    peak_hours_text = "、".join(f"{int(h)}点(均值{v:.0f})" for h, v in peak_hours.items())

    weather_counts = quality["weathersit_counts"]
    weather4_pct = weather_counts.get(4, 0) / len(train) * 100

    top_corr = sorted(
        quality["corr_with_cnt"].items(), key=lambda x: abs(x[1]), reverse=True
    )[:5]
    top_corr_text = "\n".join(f"- `{col}`: {val:.3f}" for col, val in top_corr)

    figure_index = "\n".join(
        f"- `{p.name}`: { _figure_description(p.name) }" for p in figure_paths
    )

    missing_nonzero = {
        k: v for k, v in quality["missing_count"].items() if v > 0
    }

    content = f"""# EDA 摘要

> 自动生成于 `src/eda.py`。供报告撰写与特征工程同学参考。

## 1. 数据概览

| 数据集 | 行数 | 列数 | 说明 |
|--------|------|------|------|
| train.csv | {schema['train_rows']} | {train.shape[1]} | 含目标列 `cnt` |
| test.csv | {schema['test_rows']} | {test.shape[1]} | 无 `cnt`，仅预测 |

**特征列（建模用，不含 ID/cnt）**：`{', '.join(FEATURE_COLUMNS)}`

**train/test 列对齐**：{'通过' if schema['test_columns_match'] else '未通过，请检查'}

## 2. 数据质量

- **缺失值**：{('无缺失' if not missing_nonzero else missing_nonzero)}
- **重复行**：{quality['duplicate_rows']} 条
- **IQR 异常值（仅记录，未删除）**：{quality['outlier_counts_iqr']}
- **类别基数**：{quality['cardinality']}
- **泄漏扫描**：`ID` 不得作为特征；与 cnt 高度相关 (|r|>0.95) 的列：{quality['leakage_suspects'] or '无'}
- **temp 与 atemp 相关系数**：{quality['temp_atemp_corr']:.3f}（高度相关，特征工程时二选一或做正则）

## 3. 目标变量 cnt

| 统计量 | 值 |
|--------|-----|
| 均值 | {quality['cnt_mean']:.2f} |
| 中位数 | {quality['cnt_median']:.2f} |
| 标准差 | {quality['cnt_std']:.2f} |
| 偏度 | {quality['cnt_skew']:.2f} |
| 峰度 | {quality['cnt_kurtosis']:.2f} |

**分布形态**：右偏（偏度 > 0），存在长尾高租借量时段。后续建模可考虑 `log1p(cnt)` 变换或 Poisson/Tweedie 类损失，但评价指标为 MSE，需与团队统一策略。

**与 cnt 相关性 Top 5**：

{top_corr_text}

## 4. 关键发现

1. **小时效应显著**：租借高峰出现在 {peak_hours_text}，呈现典型通勤双峰模式。
2. **温度非线性**：temp 与 cnt 呈倒 U 型趋势，过冷/过热时租借量下降（见图 03）。
3. **天气影响**：weathersit 越差 cnt 越低；weathersit=4（极端天气）仅 {weather_counts.get(4, 0)} 条（{weather4_pct:.2f}%），样本极少，建模时需注意。
4. **年份效应**：yr=1（2012）整体租借量高于 2011，存在业务增长趋势。
5. **工作日模式**：workingday=1 时 hour 模式更明显；周末峰值更平缓（见图 05、07）。

## 5. 给特征工程同学的建议

1. **时间特征（必做）**：`hour`, `weekday`, `month`, `workingday`；建议加周期编码 `sin/cos(hour)`。
2. **天气特征**：保留 `temp`, `hum`, `windspeed`, `weathersit`；`atemp` 与 `temp` 冗余，建议只保留其一。
3. **交互特征**：`hour × workingday`、`temp × hum`、`weather × hour` 可能有增益。
4. **禁止特征**：`ID` 及任何依赖 test 标签的统计量。
5. **接口**：请直接使用 `data_loader.load_train/load_test` + `parse_datetime()`，保证 train/test 处理一致。

## 6. 图表索引

{figure_index}

---
**下游模块入口**

```python
from data_loader import load_train, load_test, parse_datetime

train = parse_datetime(load_train())
test = parse_datetime(load_test())
```
"""
    return content


def _figure_description(name: str) -> str:
    """返回图表一句话说明。"""
    descriptions = {
        "01_cnt_distribution.png": "cnt 分布直方图与 KDE，含均值/中位数/偏度",
        "02_hour_vs_cnt.png": "24 小时箱线图及小时均值曲线",
        "03_temp_vs_cnt.png": "温度散点与分箱均值，展示非线性关系",
        "04_weather_vs_cnt.png": "四种天气类型下的 cnt 箱线图",
        "05_weekday_hour_heatmap.png": "星期×小时平均租借量热力图",
        "06_correlation_matrix.png": "数值特征 Pearson 相关矩阵",
        "07_workingday_holiday_cnt.png": "工作日/假日与 cnt 对比",
    }
    return descriptions.get(name, "EDA 可视化")


def run_eda() -> None:
    """执行完整 EDA 流程。"""
    setup_plot_style()
    ensure_output_dirs()

    train_raw = load_train()
    test_raw = load_test()
    train = parse_datetime(train_raw)
    test = parse_datetime(test_raw)

    schema = validate_schema(train_raw, test_raw)
    quality = check_data_quality(train_raw)

    figure_paths = [
        plot_cnt_distribution(train_raw, quality),
        plot_hour_vs_cnt(train_raw),
        plot_temp_vs_cnt(train_raw),
        plot_weather_vs_cnt(train_raw),
        plot_weekday_hour_heatmap(train_raw),
        plot_correlation_matrix(train_raw),
        plot_workingday_holiday_cnt(train_raw),
    ]

    summary = generate_summary(train_raw, test_raw, schema, quality, figure_paths)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")

    print("=" * 50)
    print("EDA 完成")
    print(f"训练集: {train_raw.shape}, 测试集: {test_raw.shape}")
    print(f"Schema: test 列对齐 = {schema['test_columns_match']}")
    print(f"cnt 偏度: {quality['cnt_skew']:.3f}")
    print(f"图表: {len(figure_paths)} 张 -> {FIGURES_DIR}")
    print(f"摘要: {SUMMARY_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    run_eda()
