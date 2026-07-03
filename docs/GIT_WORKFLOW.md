# Git 协作流程

> 每人完成自己的步骤后，提交到**独立分支**；**不负责合并到 main** 的同学只 push 分支即可。  
> 最终由指定整合同学（步骤 ⑤ 或队长）验证后合并到 `main`。

---

## 分支命名

| 步骤 | 负责人 | 建议分支名 |
|------|--------|------------|
| ① 数据 & EDA | 数据负责人 | `feat/step1-data-eda` |
| ② 特征工程 | 特征负责人 | `feat/step2-feature-engineering` |
| ③ 模型训练 | 模型负责人 | `feat/step3-model-training` |
| ④ 预测提交 | 预测负责人 | `feat/step4-predict-submit` |
| ⑤ 报告复现 | 报告负责人 | `feat/step5-report-main` |

---

## 推荐流程（顺序合并，冲突最少）

```
main
 └── feat/step1-data-eda        ← ① 已完成，已 push
      └── (合并 main 后)
           └── feat/step2-...  ← ② 从最新 main 开分支
                └── ...
                     └── main  ← ⑤ 整合后最终合并
```

### ① 数据负责人（已完成）

```bash
git checkout main
git pull origin main
git checkout -b feat/step1-data-eda
# ... 开发 ...
git add ...
git commit -m "feat(step1): ..."
git push -u origin feat/step1-data-eda
# 不自行 merge 到 main
```

### ②③④ 后续同学

1. 等前一步分支 **merge 进 main**（或队长通知「可以基于 main 开发」）
2. `git checkout main && git pull`
3. `git checkout -b feat/step2-feature-engineering`
4. 开发时 **只改自己负责的文件**（见下表）
5. push 分支，在群里/@对接文档维护者 说明分支名

### ⑤ 整合同学

1. 依次 merge 各 `feat/step*` 到 main（或 rebase 后 merge）
2. 运行 `python main.py` 验证一键复现
3. 解决冲突时以「接口约定」为准（见 `docs/HANDOFF_STEP1_DATA_EDA.md`）

---

## 文件归属（避免改同一文件）

| 路径 | 步骤 |
|------|------|
| `src/data_loader.py`, `src/eda.py` | ① |
| `report/eda_summary.md`, `report/figures/01–07_*.png` | ① |
| `docs/HANDOFF_STEP1_DATA_EDA.md` | ① |
| `src/feature_engineering.py` | ② |
| `src/model_lgb.py`, `src/train.py`, `models/` | ③ |
| `src/predict.py`, `submission/` | ④ |
| `main.py`, `report/report.pdf` | ⑤ |

**共享文件**：`requirements.txt` — 只追加依赖，不删他人包；冲突由整合同学处理。

---

## 当前状态

| 分支 | 状态 | 说明 |
|------|------|------|
| `feat/step1-data-eda` | ✅ 已 push | 含 data_loader、eda、report、对接文档 |
| `main` | 待整合 | 仅含初始化 + data/ |

---

## 下游 Agent 提示

- 步骤 ② 开始前：阅读 `docs/HANDOFF_STEP1_DATA_EDA.md`
- 拉代码：`git fetch && git checkout feat/step1-data-eda`（若 main 尚未合并 step1）
- 或：`git checkout main && git pull`（step1 已 merge 后）
