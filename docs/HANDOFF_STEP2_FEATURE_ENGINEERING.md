# 第二步对接文档：特征工程

> 分支：`feat/step2-feature-engineering`  
> 入口文件：`src/feature_engineering.py`  
> 上游依赖：`src/data_loader.py`

## 1. 本步骤完成内容

- 复用 `data_loader.load_train/load_test/parse_datetime`，没有重复读取或解析 CSV。
- 提供统一接口 `process_features(df)` 和组内约定接口 `process_data(df)`。
- 对 train/test 使用完全相同的特征处理逻辑，并固定 one-hot 类别范围，避免测试集缺类别导致列不一致。
- 明确排除 `ID`、`cnt`、`dteday`、`datetime`、`atemp` 等不应直接入模或高度冗余的字段。

## 2. 特征列表设计

### 时间特征

- 原始/解析特征：`yr`、`day`、`workingday`、`holiday`、`is_weekend`
- 周期编码：`hour_sin/hour_cos`、`month_sin/month_cos`、`weekday_sin/weekday_cos`
- one-hot：`season`、`month`、`hour`、`weekday`

### 天气特征

- 连续变量：`temp`、`hum`、`windspeed`
- 天气类别 one-hot：`weathersit_1` 到 `weathersit_4`
- 天气交互：`bad_weather`、`weather_hour`、`bad_weather_rush`

### 高级特征

- 非线性：`temp_squared`、`hum_squared`、`windspeed_squared`
- 交互：`temp_hum`、`temp_windspeed`、`hum_windspeed`
- 通勤模式：`morning_rush`、`evening_rush`、`rush_hour`、`rush_workingday`

当前输出特征数：运行 `python src/feature_engineering.py` 可查看。

## 3. 下游调用方式

模型训练同学可直接使用：

```python
from feature_engineering import build_feature_matrices

X_train, y_train, X_test = build_feature_matrices()
```

也可以手动传入 DataFrame：

```python
from data_loader import load_train, load_test
from feature_engineering import process_features

train = load_train()
test = load_test()

X_train = process_features(train)
y_train = train["cnt"]
X_test = process_features(test)
```

预测提交同学需要保留测试集 `ID`：

```python
from data_loader import load_test
from feature_engineering import process_features

test = load_test()
X_test = process_features(test)
test_ids = test["ID"]
```

## 4. 自检与可选 CSV 输出

只做自检：

```bash
python src/feature_engineering.py
```

生成给队友查看的特征 CSV：

```bash
python src/feature_engineering.py --save
```

输出文件：

- `feature/train_features.csv`：包含特征列和 `cnt`
- `feature/test_features.csv`：包含 `ID` 和特征列

这些 CSV 属于中间产物，通常不用提交到仓库。

## 5. 注意事项

- 不要把 `ID` 作为训练特征。
- 不要在测试集上构造任何依赖 `cnt` 的统计特征。
- 如果后续模型需要增删特征，优先在 `src/feature_engineering.py` 中统一调整，保证训练和预测使用同一套逻辑。
