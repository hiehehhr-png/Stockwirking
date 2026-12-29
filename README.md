# Market Signal Lab v2

Features:
- Trains a gradient-boosted ML classifier on historical daily price/volume features.
- Produces next-session and five-trading-session direction probabilities.
- Compares stocks using chronological walk-forward accuracy.
- Logs forecasts and scores them after outcomes mature.
- Includes a $1,000 virtual paper-trading account (no real brokerage connection).

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Push `app.py` and `requirements.txt` to a GitHub repository and deploy it with Streamlit Community Cloud.

## Data persistence

`prediction_log.csv` and `paper_trades.csv` are written in the app's working directory. Some hosted environments may reset local files on rebuild/restart. Configure persistent storage or a database before relying on long-term logs.

## Safety and limitations

This is educational research software, not financial advice. It cannot guarantee 55–60% accuracy or positive returns. Backtests can overfit and do not guarantee future performance. It never places real trades.
