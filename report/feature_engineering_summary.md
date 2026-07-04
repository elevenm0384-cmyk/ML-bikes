# 特征工程章节素材

本项目在数据分析结果的基础上设计特征工程流程。首先复用数据加载模块对日期和小时进行解析，构造 `hour`、`weekday`、`month`、`day`、`is_weekend` 等时间变量。考虑到共享单车租借量具有明显的小时周期和通勤高峰特征，进一步加入 `hour_sin/hour_cos`、`month_sin/month_cos`、`weekday_sin/weekday_cos` 等周期编码，并构造早高峰、晚高峰、工作日高峰等交互特征。

天气相关变量保留 `temp`、`hum`、`windspeed` 和 `weathersit`。由于 EDA 中发现 `temp` 与 `atemp` 的相关系数达到 0.992，二者高度冗余，因此本步骤保留 `temp`，不将 `atemp` 作为模型输入。为了刻画温度、湿度和风速之间的非线性关系，加入平方项以及 `temp_hum`、`temp_windspeed`、`hum_windspeed` 等交互项。

类别变量采用固定类别范围的 one-hot encoding，包括 `season`、`month`、`hour`、`weekday`、`weathersit`。这种方式可以保证训练集和测试集经过处理后的特征列完全一致，避免测试集中缺少某个类别时产生列错位问题。整个流程统一封装在 `src/feature_engineering.py` 中，下游模型训练和预测提交均可直接调用同一接口，从而保证实验可复现。
