# FDL2026 大作业 — 技术设计规格 (Design Specification)

> **项目名称**：基于深度学习的A股趋势预测与模拟交易系统
> **代号**：FDL2026-StockForecaster
> **版本**：v1.0 | **最后更新**：2026-05-24

---

## 一、系统总体架构

本系统分为 6 大模块：数据层、预处理层、模型层、策略层、评估层、部署层。

### 数据流

```
原始 CSV → 加载+缓存Parquet → 特征工程 → 滑动窗口+标准化
→ PyTorch Dataset → 模型训练 → 评估(IC/ICIR) → 回测 → 每日推断
```

### 模块划分

| 模块 | 目录 | 职责 |
|------|------|------|
| `data/` | 数据加载与缓存 | 读取CSV、合并、缓存为Parquet |
| `features/` | 特征工程 | 技术指标、基本面处理、新闻情感 |
| `models/` | 模型定义 | MASTER-Lite、新闻编码器、融合层、基线模型 |
| `training/` | 训练流程 | 训练循环、损失函数、调度器 |
| `backtest/` | 回测引擎 | 策略模拟、指标计算、可视化 |
| `inference/` | 推断部署 | 每日信号生成、交易建议输出 |

---

## 二、数据处理管线

### 2.1 数据加载与缓存

**问题**：2500+ 个 CSV 文件逐一读取非常慢。
**方案**：首次加载后合并为单一 Parquet 文件，后续直接读取。

```
原始 CSV (daily/, metric/, moneyflow/)
    ↓ 首次加载：pd.concat → 按 (ts_code, trade_date) 排序
    ↓ 保存为 Parquet
缓存 Parquet (data/cache/)
    ↓ 后续直接读取
DataFrame in Memory
```

### 2.2 股票池过滤

```python
# 过滤规则
1. 排除 market == "北交所" 的股票（来自 basic.csv）
2. 排除每日 ST 股票（来自 stock_st/）
3. 排除上市不满 60 个交易日的新股
4. 排除当日停牌（vol == 0）的股票
```

### 2.3 特征工程

#### 量价特征（来自 daily/，约 25 维）

| 特征类别 | 具体特征 | 参数 |
|---------|---------|------|
| 收益率 | 日收益率、对数收益率 | 1d |
| 均线 | MA5, MA10, MA20, MA60 相对偏离 | - |
| 动量 | ROC(5), ROC(10), ROC(20) | - |
| 波动率 | 5/10/20日滚动标准差 | - |
| MACD | DIF, DEA, MACD柱 | 12/26/9 |
| RSI | RSI(6), RSI(14) | - |
| KDJ | K, D, J 值 | 9/3/3 |
| 布林带 | 上轨偏离、下轨偏离、带宽 | 20 |
| ATR | 真实波幅 | 14 |
| 成交量 | 量比(vol/MA5_vol)、金额变化率 | - |
| VWAP偏离 | (close - vwap) / vwap | - |

#### 基本面特征（来自 metric/，约 10 维）

| 特征 | 处理方式 |
|------|---------|
| turnover_rate, turnover_rate_f | 直接使用 + 5日均值 |
| volume_ratio | 直接使用 |
| pe_ttm, pb, ps_ttm | 对数变换 + 截面排名 |
| dv_ttm | 直接使用 |
| total_mv, circ_mv | 对数变换 + 截面排名 |

#### 资金流特征（来自 moneyflow/，约 6 维）

| 特征 | 计算方式 |
|------|---------|
| 大单净流入比 | (buy_lg_amount - sell_lg_amount) / amount |
| 特大单净流入比 | (buy_elg_amount - sell_elg_amount) / amount |
| 主力净流入比 | net_mf_amount / amount |
| 小单占比变化 | Δ(buy_sm_amount / total_amount) |
| 大单买卖比 | buy_lg_amount / (sell_lg_amount + ε) |
| 资金流动量 | 3日主力净流入均值 |

#### 新闻情感特征（来自 news/，约 4 维）

```
新闻文本 → Chinese FinBERT(冻结) → 情感logits
    ↓ 按日聚合
    - daily_sentiment_mean: 日均情感分数
    - daily_positive_ratio: 正面新闻占比
    - daily_sentiment_std: 情感波动率
    - daily_sentiment_momentum: 3日情感变化
```

**重要**：新闻情感离线预计算，保存为 `news_sentiment.parquet`，训练时直接读取。

#### 市场状态向量（约 10 维）

来自 `market/` 指数数据，构造当日市场整体状态：
- 上证指数/沪深300/创业板 日收益率（3维）
- 上证指数 5/10/20日动量（3维）
- 市场成交额变化率（1维）
- 市场波动率（5日std）（1维）
- 涨停股占比、跌停股占比（2维）

### 2.4 标签构造

```python
# 预测标签：未来 N 日收益率（默认 N=1）
label[t] = close[t+N] / close[t] - 1
```

**严禁未来信息泄露**：
- 特征计算只使用 t 及之前的数据
- 标准化在每个滑动窗口内部独立计算
- t 日的特征 + t 日盘后数据 → t+1 日买入 → label = close[t+2]/close[t+1]-1

### 2.5 滑动窗口与标准化

```python
window_size = 20  # 20 个交易日
# 对每只股票的每个时间点：
X[t] = features[t-window_size:t]  # shape: [20, num_features]
y[t] = label[t]

# 窗口内 Z-Score 标准化
mean = X[t].mean(axis=0)
std  = X[t].std(axis=0) + 1e-8
X[t] = (X[t] - mean) / std
```

### 2.6 数据集划分

| 集合 | 时间范围 | 用途 |
|------|---------|------|
| 训练集 | 2019-01 ~ 2024-06 | 模型训练 |
| 验证集 | 2024-07 ~ 2025-06 | 超参调优、早停 |
| 测试集 | 2025-07 ~ 2026-05 | 最终评估、回测 |
| 实盘 | 2026-06-01 ~ 06-12 | 模拟交易比赛 |

---

## 三、模型架构设计

### 3.1 总体架构：MASTER-Lite + 新闻融合

受 MASTER (AAAI 2024) 启发，设计简化版 MASTER-Lite，核心创新点：
1. **Market-Guided Gating**：利用市场状态动态选择特征
2. **Intra-Stock Temporal Transformer**：对个股时间序列建模
3. **新闻情感融合**：门控机制融合量价与新闻信息
4. **IC-based 损失函数**：直接优化截面排序能力

```
输入: X_quant [B, T=20, F≈45], X_news [B, 4], X_market [B, 10]
                    │                  │              │
        Market-Guided Gating ←─────────┘──────────────┘
                    │
        Intra-Stock Transformer (2层, 8头, d=128)
                    │
        Temporal Aggregation (取最后时间步 或 平均池化)
                    │                  │
                    │          News Encoder (MLP)
                    │                  │
              Gated Fusion ←───────────┘
                    │
            Prediction Head → scalar score
```

### 3.2 各模块详细设计

#### MarketGuidedGating
```python
# 输入: x [B, T, F], market_feat [B, F_market]
# 输出: x_gated [B, T, F]
gate = sigmoid(Linear(market_feat))  # [B, F]
x_gated = x * gate.unsqueeze(1)     # broadcast over time dim
```

#### IntraStockTransformer
```python
# 标准 Transformer Encoder + 可学习位置编码
input_proj = Linear(F, d_model=128)
pos_enc = LearnablePositionalEncoding(T=20, d_model=128)
encoder = TransformerEncoder(
    TransformerEncoderLayer(d_model=128, nhead=8, dim_ff=512, dropout=0.1),
    num_layers=2
)
# 输入 [B, 20, F] → proj → + pos → encoder → [B, 20, 128]
# 取最后时间步: output[:, -1, :]  → [B, 128]
```

#### NewsEncoder
```python
# 输入: 预计算的4维日度情感特征 [B, 4]
# 输出: [B, d_news=64]
proj = Sequential(Linear(4, 64), GELU(), Dropout(0.1), Linear(64, 64))
```

#### GatedFusion
```python
# 输入: h_quant [B, 128], h_news [B, 64]
# 拼接 → 门控
gate = sigmoid(Linear(128+64, 128))([h_quant; h_news])
h_news_proj = Linear(64, 128)(h_news)
output = gate * h_quant + (1 - gate) * h_news_proj  # [B, 128]
```

#### PredictionHead
```python
# 输入: [B, 128] → [B, 1]
head = Sequential(Linear(128, 64), GELU(), Dropout(0.1), Linear(64, 1))
```

### 3.3 损失函数

```python
class CombinedLoss:
    """
    L = α * MSE(pred, label) + β * (-IC(pred, label)) + γ * PairwiseRankLoss

    默认: α=0.5, β=0.3, γ=0.2

    IC Loss: 最大化截面 Pearson 相关
    PairwiseRankLoss: 优化排序一致性
    """
```

### 3.4 超参数

```yaml
model:
  d_feat: 45          # 量价+基本面+资金流特征维度
  d_model: 128        # Transformer 隐藏维度
  nhead: 8            # 注意力头数
  num_layers: 2       # Transformer 层数
  d_market: 10        # 市场状态向量维度
  d_news: 64          # 新闻情感维度
  dropout: 0.1

training:
  batch_size: 2048
  lr: 1e-4
  weight_decay: 1e-5
  epochs: 50
  patience: 10
  warmup_epochs: 5
  scheduler: cosine_warmup
  use_amp: true
  gradient_clip: 1.0

strategy:
  n_stocks: 15
  k_turnover: 3
  initial_capital: 1000000
```

---

## 四、回测系统

### 指标

| 指标 | 说明 |
|------|------|
| IC | pearson_corr(pred, actual)，日度截面相关 |
| ICIR | mean(IC) / std(IC) |
| 方向胜率 | sign(pred)==sign(actual) 的比例 |
| 年化收益 | (final/initial)^(252/days) - 1 |
| 夏普比率 | (annual_ret - 0.03) / annual_vol |
| 最大回撤 | max(peak-trough)/peak |

### 可视化
- 净值曲线 + 沪深300基准
- 月度收益热力图
- IC 时间序列
- 回撤曲线
- 训练 Loss 曲线

---

## 五、基线模型对比

| 模型 | 类型 | 目的 |
|------|------|------|
| MLP | 全连接 | 最基础基线 |
| LSTM | 循环 | 传统时序基线 |
| GRU | 循环 | LSTM 变体 |
| **MASTER-Lite** | **Transformer** | **主力模型** |
| **MASTER-Lite+News** | **多模态** | **最终模型** |

---

## 六、技术栈

| 类别 | 选型 |
|------|------|
| Python | 3.10+ |
| DL框架 | PyTorch 2.x |
| 数据 | pandas, numpy, pyarrow |
| NLP | transformers (HuggingFace) |
| 可视化 | matplotlib, seaborn, plotly |
| 配置 | PyYAML |
| 实验追踪 | TensorBoard |
