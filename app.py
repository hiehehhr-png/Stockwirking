import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingClassifier

st.set_page_config(page_title="Market Signal Lab", page_icon="📈", layout="wide")
st.title("📈 Market Signal Lab")
st.caption("Adaptive stock research • multi-horizon forecasts • paper trading")

st.warning(
    "Experimental research only. No model can promise 55–60% accuracy or profits. "
    "Historical results can fail in live markets. This app does not place real trades."
)

DATA_DIR = "."
PREDICTIONS_FILE = os.path.join(DATA_DIR, "prediction_log.csv")
TRADES_FILE = os.path.join(DATA_DIR, "paper_trades.csv")

DEFAULT_TICKERS = "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, SPY"

FEATURE_NAMES = [
    "ret1", "ret2", "ret5", "ret10", "ret20",
    "sma5_20", "sma10_50", "dist_high20", "dist_low20",
    "vol5", "vol20", "vol_ratio", "rsi14",
    "range_pct", "volume_change", "volume_ratio"
]

@st.cache_data(ttl=900, show_spinner=False)
def download_prices(ticker, period="5y"):
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = [c for c in ["Open", "Close", "High", "Low", "Volume"] if c in df.columns]
    df = df[needed].dropna(subset=["Close"])
    # Drop today's bar until the US session is finished (assumes US-listed tickers).
    now = pd.Timestamp.now(tz="America/New_York")
    if not df.empty and df.index[-1].date() == now.date() and now.hour < 17:
        df = df.iloc[:-1]
    return df

def make_features(df):
    close = df["Close"].astype(float)
    ret = close.pct_change()
    vol = ret.rolling(20).std()
    high = df["High"].astype(float) if "High" in df else close
    low = df["Low"].astype(float) if "Low" in df else close
    volume = df["Volume"].astype(float) if "Volume" in df else pd.Series(0.0, index=df.index)
    avg_volume = volume.rolling(20).mean()
    gain = ret.clip(lower=0).rolling(14).mean()
    loss = (-ret.clip(upper=0)).rolling(14).mean()
    rsi = gain / (gain + loss + 1e-12)
    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret
    out["ret2"] = close.pct_change(2)
    out["ret5"] = close.pct_change(5)
    out["ret10"] = close.pct_change(10)
    out["ret20"] = close.pct_change(20)
    out["sma5_20"] = close.rolling(5).mean() / close.rolling(20).mean() - 1
    out["sma10_50"] = close.rolling(10).mean() / close.rolling(50).mean() - 1
    out["dist_high20"] = close / high.rolling(20).max() - 1
    out["dist_low20"] = close / low.rolling(20).min() - 1
    out["vol5"] = ret.rolling(5).std()
    out["vol20"] = vol
    out["vol_ratio"] = out["vol5"] / (vol + 1e-9)
    out["rsi14"] = rsi
    out["range_pct"] = (high - low) / (close + 1e-9)
    out["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    out["volume_ratio"] = volume / (avg_volume + 1e-9)
    return out.replace([np.inf, -np.inf], np.nan)

def model():
    return HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=42
    )

def build_dataset(df, horizon):
    feats = make_features(df)
    future = df["Close"].shift(-horizon) / df["Close"] - 1
    data = feats.copy()
    data["target"] = (future > 0).astype(float)
    data["future_return"] = future
    return data.dropna()

def walk_forward_score(data, horizon, max_test=100, train_limit=750):
    # Refit every five observations; all training rows precede the forecast date.
    n = len(data)
    start = max(120, n - max_test)
    predictions, actuals, dates, baseline = [], [], [], []
    last_model, majority = None, None
    for i in range(start, n):
        if last_model is None or i % 5 == 0:
            # Only rows whose outcome was already known on day i.
            end = i - horizon + 1
            train = data.iloc[max(0, end - train_limit):end]
            if len(train) < 100 or train["target"].nunique() < 2:
                continue
            last_model = model()
            last_model.fit(train[FEATURE_NAMES], train["target"].astype(int))
            majority = int(train["target"].mean() >= 0.5)
        row = data.iloc[[i]]
        p = float(last_model.predict_proba(row[FEATURE_NAMES])[0, 1])
        predictions.append(p)
        actuals.append(int(row["target"].iloc[0]))
        dates.append(row.index[0])
        baseline.append(majority)
    if not predictions:
        return None
    pred = np.array(predictions)
    act = np.array(actuals)
    return {
        "accuracy": float(np.mean((pred >= 0.5) == act)),
        "n": len(act),
        "baseline": float(np.mean(np.array(baseline) == act)),
        "predictions": pred,
        "actuals": act,
        "dates": dates
    }

def latest_probability(df, horizon, train_limit=750):
    feats = make_features(df)
    labeled = build_dataset(df, horizon)
    latest = feats.dropna().iloc[[-1]]
    if len(labeled) < 120:
        return None
    train = labeled.iloc[-train_limit:]
    if train["target"].nunique() < 2:
        return None
    clf = model()
    clf.fit(train[FEATURE_NAMES], train["target"].astype(int))
    return float(clf.predict_proba(latest[FEATURE_NAMES])[0, 1])

def load_csv(path, cols):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            pass
    return pd.DataFrame(columns=cols)

def save_csv(df, path):
    df.to_csv(path, index=False)

def record_forecast(ticker, horizon, asof, probability, close):
    log = load_csv(PREDICTIONS_FILE, ["ticker", "horizon", "asof", "prob_up", "close", "actual_up", "resolved"])
    key = (log["ticker"].astype(str) == ticker) & (pd.to_numeric(log["horizon"], errors="coerce") == horizon) & (log["asof"].astype(str) == str(asof))
    if not key.any():
        log.loc[len(log)] = [ticker, horizon, str(asof), probability, close, np.nan, False]
        save_csv(log, PREDICTIONS_FILE)

def resolve_forecasts(price_cache):
    log = load_csv(PREDICTIONS_FILE, ["ticker", "horizon", "asof", "prob_up", "close", "actual_up", "resolved"])
    changed = False
    for idx, row in log.iterrows():
        if str(row.get("resolved", False)).lower() in ("true", "1"):
            continue
        ticker = str(row["ticker"])
        if ticker not in price_cache or price_cache[ticker].empty:
            continue
        prices = price_cache[ticker]["Close"].dropna()
        try:
            asof = pd.Timestamp(row["asof"])
            future_dates = prices.index[prices.index > asof]
            h = int(row["horizon"])
            if len(future_dates) >= h:
                future_close = float(prices.loc[future_dates[h-1]])
                base = float(prices.loc[asof]) if asof in prices.index else float(row["close"])
                actual_up = int(future_close > base)
                log.at[idx, "actual_up"] = actual_up
                log.at[idx, "resolved"] = True
                changed = True
        except Exception:
            continue
    if changed:
        save_csv(log, PREDICTIONS_FILE)
    return log

def portfolio_state(prices):
    trades = load_csv(TRADES_FILE, ["timestamp", "ticker", "side", "shares", "price", "cash_delta"])
    cash = 1000.0
    holdings = {}
    for _, tr in trades.iterrows():
        cash += float(tr["cash_delta"])
        ticker = str(tr["ticker"])
        holdings[ticker] = holdings.get(ticker, 0.0) + (1 if tr["side"] == "BUY" else -1) * float(tr["shares"])
    holdings = {k: v for k, v in holdings.items() if v > 1e-9}
    market_value = 0.0
    for ticker, shares in holdings.items():
        if ticker in prices and not prices[ticker].empty:
            market_value += shares * float(prices[ticker]["Close"].iloc[-1])
    return cash, holdings, market_value, trades

with st.sidebar:
    st.header("Market universe")
    ticker_text = st.text_area("Tickers for leaderboard (comma-separated)", DEFAULT_TICKERS, height=100)
    period = st.selectbox("Price history", ["2y", "5y", "10y", "max"], index=1)
    train_limit = st.slider("Maximum training observations", 250, 1500, 750, 50)
    max_test = st.slider("Recent backtest predictions", 30, 250, 100, 10)
    st.caption("Daily bars are updated after the market data provider publishes them.")

tickers = list(dict.fromkeys([x.strip().upper() for x in ticker_text.split(",") if x.strip()]))
if not tickers:
    st.error("Enter at least one ticker.")
    st.stop()

tabs = st.tabs(["Forecasts", "Leaderboard", "Accuracy tracker", "Paper trading", "How it works"])

with st.spinner("Loading daily market history..."):
    held = load_csv(TRADES_FILE, ["ticker"])["ticker"].astype(str).tolist()
    prices = {t: download_prices(t, period) for t in dict.fromkeys(tickers + held)}

with tabs[0]:
    st.subheader("Tomorrow and next 5 trading days")
    selected = st.selectbox("Choose a stock", tickers)
    df = prices.get(selected, pd.DataFrame())
    if df.empty:
        st.error(f"No price data found for {selected}.")
    else:
        close = float(df["Close"].iloc[-1])
        asof = df.index[-1].date()
        one = latest_probability(df, 1, train_limit)
        five = latest_probability(df, 5, train_limit)
        a, b, c = st.columns(3)
        a.metric("Latest close", f"${close:,.2f}")
        b.metric("Tomorrow: chance of UP", "Not enough data" if one is None else f"{one:.1%}")
        c.metric("5 trading days: chance UP", "Not enough data" if five is None else f"{five:.1%}")
        st.caption(f"Forecast based on completed daily data through {asof}. Five-day forecast means the close five trading sessions later is above the latest close.")
        if one is not None:
            record_forecast(selected, 1, asof, one, close)
        if five is not None:
            record_forecast(selected, 5, asof, five, close)
        chart = go.Figure()
        chart.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=selected))
        chart.update_layout(title=f"{selected} adjusted daily price history", xaxis_title="Date", yaxis_title="Price ($)", xaxis_rangeslider_visible=False)
        st.plotly_chart(chart, use_container_width=True)
        st.caption("Probabilities are model scores, not guaranteed outcomes, price targets, or personalized investment recommendations.")

with tabs[1]:
    st.subheader("Model leaderboard")
    st.write("Ranked by edge: walk-forward accuracy minus always guessing the training-period majority. A higher score is not proof of future performance.")
    rows = []
    progress = st.progress(0)
    for idx, ticker in enumerate(tickers):
        df = prices.get(ticker, pd.DataFrame())
        if not df.empty:
            for horizon in [1, 5]:
                data = build_dataset(df, horizon)
                score = walk_forward_score(data, horizon, max_test=max_test, train_limit=train_limit)
                if score:
                    rows.append({
                        "Ticker": ticker, "Horizon": "1 day" if horizon == 1 else "5 days",
                        "Accuracy": score["accuracy"], "Always-majority baseline": score["baseline"],
                        "Edge": score["accuracy"] - score["baseline"], "Predictions": score["n"]
                    })
        progress.progress((idx + 1) / len(tickers))
    progress.empty()
    if rows:
        board = pd.DataFrame(rows).sort_values(["Edge", "Predictions"], ascending=[False, False])
        display = board.copy()
        display["Accuracy"] = display["Accuracy"].map(lambda x: f"{x:.1%}")
        display["Always-majority baseline"] = display["Always-majority baseline"].map(lambda x: f"{x:.1%}")
        display["Edge"] = display["Edge"].map(lambda x: f"{x * 100:+.1f} pts")
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.caption("Walk-forward testing: each forecast is made using earlier observations only. Model refits periodically during the test window.")
    else:
        st.info("Not enough historical data to build the leaderboard.")

with tabs[2]:
    st.subheader("Daily prediction accuracy tracker")
    log = resolve_forecasts(prices)
    resolved = log[log["actual_up"].notna()].copy() if not log.empty else log
    if resolved.empty:
        st.info("No forecasts have matured yet. The app logs forecasts and scores them after the relevant 1- or 5-session outcome becomes available. Keep the app's data files when redeploying if you want to preserve the log.")
    else:
        resolved["correct"] = ((pd.to_numeric(resolved["prob_up"]) >= 0.5).astype(int) == pd.to_numeric(resolved["actual_up"]).astype(int))
        summary = resolved.groupby(["ticker", "horizon"]).agg(
            Forecasts=("correct", "size"), Correct=("correct", "sum"), Accuracy=("correct", "mean")
        ).reset_index()
        summary["Horizon"] = summary["horizon"].map({1: "1 day", 5: "5 days"})
        summary["Accuracy"] = summary["Accuracy"].map(lambda x: f"{x:.1%}")
        st.dataframe(summary[["ticker", "Horizon", "Forecasts", "Correct", "Accuracy"]], use_container_width=True, hide_index=True)
        st.metric("All resolved forecasts", f"{resolved['correct'].mean():.1%}", f"{int(resolved['correct'].sum())} correct / {len(resolved)}")
        st.dataframe(resolved[["ticker", "horizon", "asof", "prob_up", "actual_up", "correct"]].tail(30), use_container_width=True, hide_index=True)
    st.caption("The tracker only counts a forecast once its future outcome is available. It does not count overlapping forecasts as independent evidence.")

with tabs[3]:
    st.subheader("Paper trading")
    st.caption("Virtual account starts with $1,000. Trades are simulated at the latest available close; no broker is connected.")
    cash, holdings, market_value, trades = portfolio_state(prices)
    equity = cash + market_value
    x1, x2, x3 = st.columns(3)
    x1.metric("Virtual cash", f"${cash:,.2f}")
    x2.metric("Holdings value", f"${market_value:,.2f}")
    x3.metric("Account equity", f"${equity:,.2f}", f"{equity-1000:+,.2f}")
    with st.form("paper_trade_form"):
        trade_ticker = st.selectbox("Stock", tickers, key="trade_ticker")
        side = st.radio("Action", ["BUY", "SELL"], horizontal=True)
        amount = st.number_input("Dollar amount", min_value=1.0, max_value=100000.0, value=25.0, step=1.0)
        submit = st.form_submit_button("Submit paper trade")
    if submit:
        q = prices.get(trade_ticker, pd.DataFrame())
        if q.empty:
            st.error("No current price available for this ticker.")
        else:
            price = float(q["Close"].iloc[-1])
            shares = amount / price
            if side == "BUY" and amount > cash:
                st.error("Not enough virtual cash.")
            elif side == "SELL" and shares > holdings.get(trade_ticker, 0.0) + 0.01 / price:
                st.error("You do not own enough shares for that paper sale.")
            else:
                if side == "SELL":
                    shares = min(shares, holdings[trade_ticker])
                    amount = shares * price
                delta = -amount if side == "BUY" else amount
                logtrades = load_csv(TRADES_FILE, ["timestamp", "ticker", "side", "shares", "price", "cash_delta"])
                logtrades.loc[len(logtrades)] = [datetime.now(timezone.utc).isoformat(), trade_ticker, side, shares, price, delta]
                save_csv(logtrades, TRADES_FILE)
                st.success(f"Paper {side.lower()} recorded: {shares:.6f} shares of {trade_ticker} at ${price:.2f}.")
                st.rerun()
    if holdings:
        st.write("**Open positions**")
        pos_rows = []
        for t, shares in holdings.items():
            px = float(prices[t]["Close"].iloc[-1]) if t in prices and not prices[t].empty else np.nan
            pos_rows.append({"Ticker": t, "Shares": shares, "Last price": px, "Market value": shares * px if np.isfinite(px) else np.nan})
        st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)
    if not trades.empty:
        st.write("**Recent paper trades**")
        st.dataframe(trades.tail(20).iloc[::-1], use_container_width=True, hide_index=True)
    if st.button("Reset paper account to $1,000", type="secondary"):
        if os.path.exists(TRADES_FILE):
            os.remove(TRADES_FILE)
        st.rerun()

with tabs[4]:
    st.subheader("How the learning and testing works")
    st.markdown("""
    - **Learning:** a gradient-boosted decision-tree classifier learns relationships between past returns, momentum, moving-average trends, volatility, RSI-style strength, daily range, and volume.
    - **Tomorrow:** estimates whether the next trading session's adjusted close will be above the latest close.
    - **Five sessions:** estimates whether the close five trading sessions later will be above the latest close.
    - **Leaderboard:** compares tickers using chronological walk-forward tests, where training data comes before each tested forecast.
    - **Accuracy tracker:** saves each forecast and checks it against the later realized close.
    - **Paper trading:** tracks virtual cash and shares using latest daily closes. It is not a live brokerage connection.

    ### Important limitations
    This is a prototype. Daily prices can be revised; news, earnings, market gaps, spreads, taxes, and execution prices are not modeled. The tracker and paper account are stored in local CSV files. On some hosted platforms, local files may reset after redeployment or app restarts unless persistent storage is configured.
    """)
