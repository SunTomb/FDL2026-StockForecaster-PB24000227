# FDL2026 A股短期趋势预测与量化选股策略

## 基本信息

- 课程：深度学习基础
- 题目：A股短期趋势预测与量化选股策略
- 作者：叶盛豪
- 学号：PB24000227
- 说明：本项目由本人独立完成，包含实验报告、可复现源代码、测试代码和模拟交易核查材料。

## 提交内容对应关系

### 1. 实验报告

- `report/FDL-Final-Report.pdf`：最终实验报告。
- `report/FDL-Final-Report.tex`：报告 LaTeX 源文件。
- `report/figures/`：报告中引用的全部图片。
- `report/trading_records_20260601_20260612.md`：同花顺网页导出的完整模拟交易成交记录，供教师逐笔检查。
- `report/trading_records_20260601_20260612.csv`：同一交易记录的结构化 CSV 版本。

### 2. 源代码

- `data/`：数据读取、缓存和窗口数据集代码。
- `features/`：技术指标、基本面、资金流、市场状态和标签构造代码。
- `models/`：MLP/LSTM/GRU baseline 与 MASTER-Lite/MASTER-v2 相关模型代码。
- `training/`：训练循环、评估指标和学习率调度代码。
- `backtest/`：Top-K 策略、回测引擎、指标和可视化代码。
- `inference/`：每日预测、rank ensemble 和推荐 profile 代码。
- `scripts/`：预处理、训练、评估、回测、每日预测、赛后回放和报告绘图脚本。
- `trading/`：同花顺模拟交易辅助填单相关代码；只用于辅助填写字段，不自动提交订单。
- `dashboard/`：静态模拟交易看板代码。
- `tests/`：单元测试与脚本级测试。

### 3. 复现配置

- `requirements.txt`：Python 依赖。
- `config*.yaml`：训练、预测和实验配置。
- `setup_env.sh`：服务器环境初始化脚本示例。
- `DESIGN_SPEC.md`：系统设计说明。

## 未包含内容

按照作业要求，本提交包不包含原始数据、Parquet 缓存、模型权重和训练日志。以下内容已刻意排除：

- `A股数据/`：原始行情、基本面、资金流、新闻等课程数据。
- `data/cache/`：Parquet 缓存与特征矩阵。
- `checkpoints/`：模型权重。
- `logs/`：训练日志。
- 大体量或可重新生成的完整预测结果。
- `docs/`、`IMPLEMENTATION_PLAN.md`、作业说明原文等内部过程文档。
- `.mcp.json`、`.claude/`、`.codex/`、同花顺 cookie、token、股东账号等本地私密配置。

## 常用复现命令

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/preprocess.py --data_dir data/ --config config.yaml
python scripts/train.py --config config.yaml --gpu 0
python scripts/evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pth --split valid
python scripts/competition_replay.py   --start_date 20260601 --end_date 20260612   --latest_root results   --daily_dir "A股数据/daily"   --dashboard_dir dashboard   --output_dir results/competition_replay
python scripts/build_report_figures.py   --replay_dir results/competition_replay   --output_dir report/figures
```

> 运行完整训练和回放需要先按报告说明准备课程提供的原始数据，并将本地路径写入配置文件。
