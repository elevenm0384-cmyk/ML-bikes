# EDA 摘要

> 自动生成于 `src/eda.py`。供报告撰写与特征工程同学参考。

## 1. 数据概览

| 数据集 | 行数 | 列数 | 说明 |
|--------|------|------|------|
| train.csv | 13903 | 15 | 含目标列 `cnt` |
| test.csv | 3476 | 14 | 无 `cnt`，仅预测 |

**特征列（建模用，不含 ID/cnt）**：`dteday, season, yr, mnth, hr, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed`

**train/test 列对齐**：通过

## 2. 数据质量

- **缺失值**：无缺失
- **重复行**：0 条
- **IQR 异常值（仅记录，未删除）**：{'season': 0, 'yr': 0, 'mnth': 0, 'hr': 0, 'holiday': 381, 'weekday': 0, 'workingday': 0, 'weathersit': 3, 'temp': 0, 'atemp': 0, 'hum': 0, 'windspeed': 91, 'cnt': 396}
- **类别基数**：{'season': 4, 'yr': 2, 'mnth': 12, 'hr': 24, 'holiday': 2, 'weekday': 7, 'workingday': 2, 'weathersit': 4}
- **泄漏扫描**：`ID` 不得作为特征；与 cnt 高度相关 (|r|>0.95) 的列：无
- **temp 与 atemp 相关系数**：0.992（高度相关，特征工程时二选一或做正则）

## 3. 目标变量 cnt

| 统计量 | 值 |
|--------|-----|
| 均值 | 174.64 |
| 中位数 | 130.00 |
| 标准差 | 166.96 |
| 偏度 | 1.28 |
| 峰度 | 1.46 |

**分布形态**：右偏（偏度 > 0），存在长尾高租借量时段。后续建模可考虑 `log1p(cnt)` 变换或 Poisson/Tweedie 类损失，但评价指标为 MSE，需与团队统一策略。

**与 cnt 相关性 Top 5**：

- `temp`: 0.431
- `atemp`: 0.427
- `hr`: 0.400
- `hum`: -0.328
- `ID`: 0.299

## 4. 关键发现

1. **小时效应显著**：租借高峰出现在 17点(均值425)、18点(均值395)、8点(均值328)，呈现典型通勤双峰模式。
2. **温度非线性**：temp 与 cnt 呈倒 U 型趋势，过冷/过热时租借量下降（见图 03）。
3. **天气影响**：weathersit 越差 cnt 越低；weathersit=4（极端天气）仅 3 条（0.02%），样本极少，建模时需注意。
4. **年份效应**：yr=1（2012）整体租借量高于 2011，存在业务增长趋势。
5. **工作日模式**：workingday=1 时 hour 模式更明显；周末峰值更平缓（见图 05、07）。

## 5. 给特征工程同学的建议

1. **时间特征（必做）**：`hour`, `weekday`, `month`, `workingday`；建议加周期编码 `sin/cos(hour)`。
2. **天气特征**：保留 `temp`, `hum`, `windspeed`, `weathersit`；`atemp` 与 `temp` 冗余，建议只保留其一。
3. **交互特征**：`hour × workingday`、`temp × hum`、`weather × hour` 可能有增益。
4. **禁止特征**：`ID` 及任何依赖 test 标签的统计量。
5. **接口**：请直接使用 `data_loader.load_train/load_test` + `parse_datetime()`，保证 train/test 处理一致。

## 6. 图表索引

- `01_cnt_distribution.png`: cnt 分布直方图与 KDE，含均值/中位数/偏度
- `02_hour_vs_cnt.png`: 24 小时箱线图及小时均值曲线
- `03_temp_vs_cnt.png`: 温度散点与分箱均值，展示非线性关系
- `04_weather_vs_cnt.png`: 四种天气类型下的 cnt 箱线图
- `05_weekday_hour_heatmap.png`: 星期×小时平均租借量热力图
- `06_correlation_matrix.png`: 数值特征 Pearson 相关矩阵
- `07_workingday_holiday_cnt.png`: 工作日/假日与 cnt 对比

---
**下游模块入口**

```python
from data_loader import load_train, load_test, parse_datetime

train = parse_datetime(load_train())
test = parse_datetime(load_test())
```
