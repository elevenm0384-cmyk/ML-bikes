"""生成最终提交文件 submission.csv。"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# 将 src 加入路径以便导入 feature_engineering
sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_engineering import build_feature_matrices

# ==================== 配置 ====================
# 必须与 train.py 中保持一致！
USE_LOG_TRANSFORM = True   # 训练时是否用了 log1p
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
SUBMISSION_DIR = Path(__file__).resolve().parent.parent / "submission"
SUBMISSION_DIR.mkdir(exist_ok=True)

# ==================== 1. 加载测试集特征 ====================
print("Loading test features...")
# build_feature_matrices() 返回 (X_train, y_train, X_test)
# 我们只需要 X_test
_, _, X_test = build_feature_matrices()
print(f"X_test shape: {X_test.shape}")

# ==================== 2. 加载训练好的 LightGBM 模型 ====================
model_path = MODEL_DIR / "final_model.pkl"
if not model_path.exists():
    raise FileNotFoundError(f"模型文件不存在: {model_path}，请先运行 train.py")
print(f"Loading model from {model_path}...")
model = joblib.load(model_path)

# ==================== 3. 预测 ====================
print("Predicting...")
# 注意：模型在训练时是用 log1p(y) 训练的，因此预测值也是 log1p 尺度
pred_log = model.predict(X_test)  # shape: (n_samples,)

# 逆变换：如果训练时用了 log1p，则还原为原始计数
if USE_LOG_TRANSFORM:
    pred = np.expm1(pred_log)      # expm1 是 log1p 的逆变换
else:
    pred = pred_log

# 预测值不应为负（自行车租借数非负），做截断（通常 LGB 不会出负值，但以防万一）
pred = np.maximum(0, pred)
print(f"Predictions: min={pred.min():.2f}, max={pred.max():.2f}, mean={pred.mean():.2f}")

# ==================== 4. 加载原始测试数据获取 ID ====================
# 原始测试数据路径（假设在 data/test.csv）
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
test_raw_path = DATA_DIR / "test.csv"
if not test_raw_path.exists():
    raise FileNotFoundError(f"测试数据文件不存在: {test_raw_path}")

test_df = pd.read_csv(test_raw_path)
print(f"Test raw columns: {test_df.columns.tolist()}")

# 确定 ID 列名：Bike Sharing Demand 原比赛是 'datetime'，但有些课程项目可能叫 'ID' 或 'id'
# 优先使用 'datetime'，若不存在则尝试 'ID' / 'id'，否则用索引
if 'datetime' in test_df.columns:
    ids = test_df['datetime']   # 直接保留原始字符串或 datetime 对象
elif 'ID' in test_df.columns:
    ids = test_df['ID']
elif 'id' in test_df.columns:
    ids = test_df['id']
else:
    # 如果都没有，就用行号（但 Kaggle 一般不接受，建议检查数据）
    ids = test_df.index + 1
    print("⚠️ 未找到 'datetime' 或 'ID' 列，使用行号作为 ID")

# 将 datetime 转换为字符串（如果它是 datetime 类型）
if pd.api.types.is_datetime64_any_dtype(ids):
    ids = ids.dt.strftime('%Y-%m-%d %H:%M:%S')

# ==================== 5. 生成 submission.csv ====================
submission = pd.DataFrame({
    'datetime': ids,    # 注意：Kaggle 原始比赛要求第一列名为 'datetime'
    'cnt': pred
})

output_path = SUBMISSION_DIR / "submission.csv"
submission.to_csv(output_path, index=False)
print(f"✅ Submission file saved to {output_path}")
print(f"Submission head:\n{submission.head()}")

# ==================== 6. 保存预测结果的统计信息（可选，用于报告） ====================
stats = {
    'min': pred.min(),
    'max': pred.max(),
    'mean': pred.mean(),
    'std': pred.std(),
    'count': len(pred)
}
stats_df = pd.DataFrame([stats])
stats_df.to_csv(SUBMISSION_DIR / "prediction_stats.csv", index=False)
print("Prediction statistics saved.")