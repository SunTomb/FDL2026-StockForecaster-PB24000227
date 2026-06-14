# 操盘看板使用说明

1. 更新 `dashboard/current_positions.csv`，填写当前持仓：

```csv
ts_code,shares,market_value
300069.SZ,1000,66666.67
```

2. 生成看板数据：

```bash
python scripts/update_dashboard.py \
  --recommendation_dir results/final_recommendations_ensemble_plus_lstm \
  --positions dashboard/current_positions.csv \
  --date 20260520 \
  --model ensemble_plus_lstm \
  --capital 1000000 \
  --output dashboard/data/dashboard_data.json
```

3. 启动本地静态服务并打开页面：

```bash
python -m http.server 8000
```

浏览器打开：`http://localhost:8000/dashboard/`

看板包含 aggressive、composite、robust 三套方案，并根据当前持仓计算买入、卖出、增仓、减仓、保持。
