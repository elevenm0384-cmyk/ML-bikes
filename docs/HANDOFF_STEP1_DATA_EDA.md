# 第一步对接文档 · 数据加载 & EDA

> **受众**：步骤 ②③④⑤ 负责人及其 AI Agent  
> **维护者**：步骤 ① 数据负责人  
> **最后更新**：2026-07-03  
> **Agent 指令**：在开始特征工程、建模、预测或报告撰写前，请先阅读本文档，优先复用已有模块，勿重复实现数据加载或 EDA。

---

## 1. 第一步做了什么

步骤 ① 已完成「原始 CSV → 可建模数据 + EDA 结论 + 报告素材」的全部工作：

| 模块 | 路径 | 作用 |
|------|------|------|
| 数据加载 | `src/data_loader.py` | 统一读取 train/test、解析时间、校验 schema |
| EDA 流水线 | `src/eda.py` | 数据质量检查、7 张可视化、生成文字摘要 |
| EDA 摘要 | `report/eda_summary.md` | 数据质量、目标分布、关键发现、特征建议 |
| EDA 图表 | `report/figures/01–07_*.png` | 报告「数据分析」章节可直接引用 |
| 依赖 | `requirements.txt` | pandas / matplotlib / seaborn / scipy |

**已验证结果**：

- 训练集 `(13903, 15)`，测试集 `(3476, 14)`
- train/test 列对齐：**通过**（test 无 `cnt`）
- 无缺失值、无重复行
- `cnt` 偏度 **1.28**（右偏）

---

## 2. 对你们的好处（为什么要用我的产出）

### 对 ② 特征工程

- **不用重写** CSV 读取和时间解析，直接 `parse_datetime()` 即可拿到 `datetime/year/month/day/hour/is_weekend`
- **已有 EDA 结论** 指导特征选择（见 `report/eda_summary.md` 第 5 节），避免盲目造特征
- **已知陷阱**：`temp`/`atemp` 高度冗余（r=0.992）、`ID` 禁止入模、`weathersit=4` 样本极少

### 对 ③ 模型训练

- 数据入口统一，Baseline / LightGBM 可直接接 `load_train()` 输出
- 已知 `cnt` 右偏，可提前与团队讨论是否 `log1p` 变换（评价指标 MSE）
- 泄漏扫描已完成：无 |r|>0.95 的泄漏列（但 `ID` 仍有 0.30 相关，**不得使用**）

### 对 ④ 预测提交

- `load_test()` + 与 train **相同** 的特征流水线 → 保证 feature 一致
- `validate_schema()` 可在集成时快速检查 train/test 是否对齐
- 测试集 `ID` 列保留，用于生成 `submission.csv`

### 对 ⑤ 报告 & 复现

- `report/figures/` 7 张图（300 dpi）可直接插入 Word/PDF
- `report/eda_summary.md` 可改写为报告「数据分析」章节
- 运行 `python src/eda.py` 可一键复现全部 EDA 产出

---

## 3. 核心 API（Agent 请直接调用，勿复制逻辑）

### 3.1 导入方式

从项目根目录运行时，需把 `src` 加入路径：

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # 或 parent.parent，视脚本位置而定
sys.path.insert(0, str(ROOT / "src"))

from data_loader import (
    load_train,
    load_test,
    parse_datetime,
    validate_schema,
    FEATURE_COLUMNS,
    TRAIN_COLUMNS,
    TEST_COLUMNS,
    PROJECT_ROOT,
)
```

若脚本放在 `src/` 下，可直接：

```python
from data_loader import load_train, load_test, parse_datetime
```

### 3.2 函数说明

| 函数 | 输入 | 输出 | 说明 |
|------|------|------|------|
| `load_train(path="data/train.csv")` | 可选路径 | `DataFrame` | 加载训练集，含 `cnt` |
| `load_test(path="data/test.csv")` | 可选路径 | `DataFrame` | 加载测试集，无 `cnt` |
| `parse_datetime(df)` | DataFrame | **新副本** | 解析时间并衍生列（见下表） |
| `validate_schema(train, test)` | 两个 DataFrame | `dict` | 校验列对齐与行数 |

### 3.3 `parse_datetime()` 新增列

| 列名 | 类型 | 说明 |
|------|------|------|
| `datetime` | datetime | `dteday + hr` 合成的完整时间戳 |
| `year` | int | 年份（2011/2012） |
| `month` | int | 月份 1–12 |
| `day` | int | 日 1–31 |
| `hour` | int | 与原始 `hr` 一致 |
| `weekday_parsed` | int | pandas 编码（0=周一 … 6=周日），**建模请用原始 `weekday`** |
| `is_weekend` | 0/1 | 原始 `weekday` 为 0（周日）或 6（周六）时为 1 |

### 3.4 常量

| 常量 | 内容 |
|------|------|
| `FEATURE_COLUMNS` | 建模可用列（**不含** `ID`, `cnt`） |
| `TRAIN_COLUMNS` | 训练集全部列 |
| `TEST_COLUMNS` | 测试集全部列 |
| `PROJECT_ROOT` | 项目根目录 `Path` 对象 |

---

## 4. 各步骤 Agent 行动指南

### ② 特征工程 Agent

**推荐起点**：

```python
train = parse_datetime(load_train())
test = parse_datetime(load_test())
```

**必须做**：

1. 在 `src/feature_engineering.py` 中 **import 并调用** `data_loader`，不要另写 CSV 读取
2. train 和 test 走 **同一** `process_features(df)` 函数
3. 阅读 `report/eda_summary.md` 第 5 节，优先实现：周期编码 `sin/cos(hour)`、交互特征
4. **排除** `ID`；`temp` 与 `atemp` 二选一

**建议输出接口**（与团队约定一致）：

```python
def process_features(df: pd.DataFrame) -> pd.DataFrame:
    """输入 parse_datetime 后的 DataFrame，返回特征矩阵。"""
    ...
```

**参考 EDA 图**：`03_temp_vs_cnt.png`（非线性）、`05_weekday_hour_heatmap.png`（交互）

---

### ③ 模型训练 Agent

**推荐起点**：

```python
from data_loader import load_train, parse_datetime

train = parse_datetime(load_train())
X = ...  # 来自 feature_engineering.process_features(train)
y = train["cnt"]
```

**必须做**：

1. Baseline（Linear Regression）+ 主模型（LightGBM/XGBoost）
2. 与 ② 确认特征列一致后再训练
3. 注意 `cnt` 右偏（偏度 1.28），若做 log 变换，预测时需 `expm1` 还原

**不要**：

- 重新读取或清洗原始 CSV（除非发现 bug，请反馈步骤 ①）
- 使用 `ID` 作为特征

---

### ④ 预测提交 Agent

**推荐流程**：

```python
from data_loader import load_test, parse_datetime, validate_schema, load_train

train_raw = load_train()
test_raw = load_test()
assert validate_schema(train_raw, test_raw)["test_columns_match"]

test = parse_datetime(test_raw)
X_test = process_features(test)  # 来自 ②
preds = model.predict(X_test)

submission = pd.DataFrame({"ID": test_raw["ID"], "cnt": preds})
submission.to_csv("submission/submission.csv", index=False)
```

**必须做**：

1. `submission.csv` 格式：`ID,cnt`（无 index）
2. 预测前再次 `validate_schema()` 确保 feature 列与训练时一致
3. `cnt` 预测值应为非负整数（租借量）

---

### ⑤ 报告 & 复现 Agent

**直接可用的素材**：

| 素材 | 路径 | 用途 |
|------|------|------|
| 数据分析文字 | `report/eda_summary.md` | 报告第 2 章「数据分析」 |
| cnt 分布 | `report/figures/01_cnt_distribution.png` | 目标变量分析 |
| 小时效应 | `report/figures/02_hour_vs_cnt.png` | 时间模式 |
| 温度关系 | `report/figures/03_temp_vs_cnt.png` | 非线性关系 |
| 天气影响 | `report/figures/04_weather_vs_cnt.png` | 类别特征 |
| 热力图 | `report/figures/05_weekday_hour_heatmap.png` | 交互模式 |
| 相关矩阵 | `report/figures/06_correlation_matrix.png` | 特征相关性 |
| 工作日对比 | `report/figures/07_workingday_holiday_cnt.png` | 业务洞察 |

**复现 EDA**：

```bash
pip install -r requirements.txt
cd src
python eda.py
```

**整合进 `main.py` 时**：在特征/模型步骤之前，可选择性调用 EDA 或跳过（EDA 产出已静态保存）。

---

## 5. 硬性约束（全团队 Agent 必须遵守）

| 规则 | 原因 |
|------|------|
| ❌ 不得使用 `ID` 作为特征 | 与 cnt 有虚假相关（r≈0.30），且为样本编号 |
| ❌ 不得在 test 上做基于 `cnt` 的统计 | 测试集无标签，且会造成泄漏 |
| ❌ 不得重复实现 `load_train/load_test/parse_datetime` | 已在 `data_loader.py` 统一维护 |
| ❌ 不得同时保留 `temp` 和 `atemp` 而不处理 | 相关系数 0.992，高度冗余 |
| ✅ train/test 必须同一特征流水线 | 步骤 ④ 集成的核心要求 |
| ✅ 路径相对于 `PROJECT_ROOT` | `data_loader.resolve_path()` 已处理 |

---

## 6. 已知数据洞察（Agent 决策参考）

以下结论均来自 **训练集 EDA**，可直接用于特征/建模决策：

1. **高峰小时**：17 点（均值 425）、18 点（395）、8 点（328）—— 通勤双峰
2. **温度倒 U 型**：中等温度租借量最高，两端下降
3. **weathersit=4**：仅 3 条（0.02%），极端天气几乎无样本
4. **yr=1（2012）** 整体高于 2011，存在增长趋势
5. **workingday=1** 时 hour 模式更尖锐；周末更平缓
6. **cnt 分布**：均值 175，中位数 130，右偏 — 高租借量长尾

详细数值见 `report/eda_summary.md`。

---

## 7. 文件树（步骤 ① 产出）

```
ML-bikes/
├── data/
│   ├── train.csv              # 原始训练数据（勿修改）
│   └── test.csv               # 原始测试数据（勿修改）
├── src/
│   ├── data_loader.py         # ★ 下游必用：加载 + 时间解析
│   └── eda.py                 # EDA 入口（可独立运行）
├── report/
│   ├── eda_summary.md         # ★ 文字结论 + 特征建议
│   └── figures/
│       ├── 01_cnt_distribution.png
│       ├── 02_hour_vs_cnt.png
│       ├── 03_temp_vs_cnt.png
│       ├── 04_weather_vs_cnt.png
│       ├── 05_weekday_hour_heatmap.png
│       ├── 06_correlation_matrix.png
│       └── 07_workingday_holiday_cnt.png
├── requirements.txt
└── docs/
    └── HANDOFF_STEP1_DATA_EDA.md   # 本文档
```

---

## 8. 快速自检清单

下游 Agent 接入前，运行以下检查：

```python
from data_loader import load_train, load_test, parse_datetime, validate_schema

train = load_train()
test = load_test()
schema = validate_schema(train, test)

assert schema["train_rows"] == 13903
assert schema["test_rows"] == 3476
assert schema["test_columns_match"] is True
assert "cnt" in train.columns and "cnt" not in test.columns

train_parsed = parse_datetime(train)
assert "datetime" in train_parsed.columns
assert "is_weekend" in train_parsed.columns
print("步骤 ① 接口检查通过")
```

---

## 9. 问题反馈

若下游 Agent 发现以下情况，请反馈步骤 ① 负责人：

- `load_train/load_test` 路径或列名异常
- train/test schema 校验失败
- `parse_datetime` 衍生列与预期不符
- EDA 结论与数据实际不一致

**不要自行修改** `data/train.csv` 或 `data/test.csv`。

---

## 10. Agent 一句话摘要

> 步骤 ① 已提供 `src/data_loader.py`（统一加载+时间解析）和 `report/`（EDA 结论+7 张图）。步骤 ②③④ 必须 import 并复用 `data_loader`，步骤 ⑤ 直接引用 `report/`。禁止使用 `ID` 特征，train/test 必须同一特征流水线。

---

## 11. Git 分支（步骤 ① 已提交）

步骤 ① 代码在分支 **`feat/step1-data-eda`**，**尚未合并 main**（由步骤 ⑤ 整合同学负责 merge）。

| 操作 | 命令 |
|------|------|
| 获取步骤 ① 代码 | `git fetch origin && git checkout feat/step1-data-eda` |
| 查看本步改了什么 | `git log main..feat/step1-data-eda --oneline` |

**步骤 ② Agent**：开分支前请先 `git pull` 并确认基于含 step1 的 main，或临时 checkout `feat/step1-data-eda` 开发。  
完整协作说明见 [`docs/GIT_WORKFLOW.md`](GIT_WORKFLOW.md)。
