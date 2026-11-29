import math
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset
import yfinance as yf


st.set_page_config(
    page_title="PyStockNet | AI Market Forecaster",
    page_icon="📈",
    layout="wide",
)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def flatten_yf(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(c[0]) for c in out.columns]
    else:
        out.columns = [str(c) for c in out.columns]
    out = out.loc[:, ~out.columns.duplicated()]
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    return out


def _fetch_series(symbol: str, kwargs: dict) -> pd.DataFrame:
    try:
        df = flatten_yf(yf.download(symbol, **kwargs))
        if df is not None and not df.empty and "Close" in df.columns:
            return df
    except Exception:
        pass

    try:
        hist_kwargs = {k: v for k, v in kwargs.items() if k not in {"auto_adjust", "progress"}}
        hist = flatten_yf(yf.Ticker(symbol).history(**hist_kwargs, auto_adjust=True))
        if hist is not None and not hist.empty and "Close" in hist.columns:
            return hist
    except Exception:
        pass

    return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def load_market_frame(
    ticker: str = "NVDA",
    context_tickers: tuple[str, ...] = ("QQQ", "^VIX"),
    start: str | None = "2020-01-01",
    period: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Please enter a valid ticker symbol.")

    intraday = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
    if interval in intraday and period is None:
        period = "5d" if interval == "1m" else ("60d" if interval != "1h" else "730d")
        start = None

    kwargs: dict = {"interval": interval, "auto_adjust": True, "progress": False}
    if period is not None:
        kwargs["period"] = period
    else:
        kwargs["start"] = start

    raw_target = _fetch_series(symbol, kwargs)
    if raw_target.empty or "Close" not in raw_target.columns:
        raise ValueError(f"No rows returned for {symbol} ({interval}).")

    target_df = raw_target[["Close"]].copy()
    target_df["Close"] = pd.to_numeric(target_df["Close"], errors="coerce")
    target_df = target_df.dropna()
    if len(target_df) < 50:
        raise ValueError(f"Not enough bars returned for '{symbol}' ({len(target_df)} rows).")

    out = target_df.copy()
    for ctx in context_tickers:
        ctx_raw = _fetch_series(ctx, kwargs)
        col_name = (
            "QQQ_Close"
            if ctx == "QQQ"
            else ("VIX_Close" if ctx == "^VIX" else f"{ctx}_Close")
        )
        if not ctx_raw.empty and "Close" in ctx_raw.columns:
            s = pd.to_numeric(ctx_raw["Close"], errors="coerce").dropna()
            out[col_name] = s.reindex(out.index).ffill().bfill()
        else:
            out[col_name] = out["Close"]

    out = out.dropna()
    if len(out) < 50:
        raise ValueError(f"Insufficient aligned rows for '{symbol}' ({len(out)} rows).")
    return out


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    feat = pd.DataFrame(index=df.index)
    close = df["Close"].astype(float)
    qqq = df["QQQ_Close"].astype(float)
    vix = df["VIX_Close"].astype(float)

    feat["log_ret_1"] = np.log(close / close.shift(1))
    feat["log_ret_3"] = np.log(close / close.shift(3))
    feat["log_ret_5"] = np.log(close / close.shift(5))

    rsi = compute_rsi(close, window=14)
    feat["rsi_norm"] = (rsi - 50.0) / 50.0

    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    feat["macd_hist_rel"] = (macd - macd_signal) / close.replace(0.0, np.nan)

    feat["vol_10"] = feat["log_ret_1"].rolling(10).std()
    feat["vol_20"] = feat["log_ret_1"].rolling(20).std()

    sma_10 = close.rolling(10).mean()
    sma_20 = close.rolling(20).mean()
    feat["price_vs_sma10"] = (close - sma_10) / sma_10.replace(0.0, np.nan)
    feat["price_vs_sma20"] = (close - sma_20) / sma_20.replace(0.0, np.nan)

    feat["qqq_ret_1"] = np.log(qqq / qqq.shift(1))
    feat["qqq_ret_5"] = np.log(qqq / qqq.shift(5))
    feat["vix_level_norm"] = (vix - 20.0) / 15.0
    feat["vix_chg_1"] = (vix - vix.shift(1)) / vix.shift(1).replace(0.0, np.nan)

    feat = feat.replace([np.inf, -np.inf], np.nan).dropna()
    feature_cols = list(feat.columns)
    return feat, feature_cols


def make_sequences(
    scaled_x: np.ndarray,
    close_arr: np.ndarray,
    seq_len: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, y_ret, y_dir, base_prices = [], [], [], []
    n = len(scaled_x)
    max_idx = n - horizon
    for i in range(seq_len, max_idx):
        xs.append(scaled_x[i - seq_len : i])
        p_now = close_arr[i - 1]
        p_next = close_arr[i]
        p_future = close_arr[i + horizon - 1]
        if p_now <= 0 or p_next <= 0 or p_future <= 0:
            continue
        future_rets = [
            math.log(close_arr[i + h] / close_arr[i + h - 1])
            for h in range(horizon)
            if close_arr[i + h - 1] > 0
        ]
        if len(future_rets) != horizon:
            continue
        y_ret.append(future_rets)
        y_dir.append(1.0 if p_next > p_now else 0.0)
        base_prices.append(p_now)

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(y_ret, dtype=np.float32),
        np.asarray(y_dir, dtype=np.float32),
        np.asarray(base_prices, dtype=np.float32),
    )


class LSTMReturnModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, horizon: int = 5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.15,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.GELU(),
            nn.Linear(32, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class LSTMDirectionModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.15,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def run_pystock_pipeline(
    ticker: str,
    interval: str,
    period: str | None,
    start: str | None,
    seq_len: int,
    horizon: int,
    price_epochs: int,
    dir_epochs: int,
    threshold: float,
) -> dict:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_market_frame(
        ticker=ticker,
        context_tickers=("QQQ", "^VIX"),
        start=start,
        period=period,
        interval=interval,
    )
    feat_df, _ = build_features(df)
    aligned_close = df.loc[feat_df.index, "Close"].to_numpy(dtype=np.float32)
    raw_x = feat_df.to_numpy(dtype=np.float32)

    x_all, y_ret_all, y_dir_all, base_prices_all = make_sequences(
        scaled_x=raw_x,
        close_arr=aligned_close,
        seq_len=seq_len,
        horizon=horizon,
    )

    if len(x_all) < 60:
        raise ValueError(
            f"Not enough sequence windows ({len(x_all)}) for {ticker} with lookback={seq_len} and horizon={horizon}."
        )

    split_idx = int(len(x_all) * 0.8)
    split_idx = max(30, min(split_idx, len(x_all) - 10))

    x_train_raw, x_test_raw = x_all[:split_idx], x_all[split_idx:]
    y_ret_train, y_ret_test = y_ret_all[:split_idx], y_ret_all[split_idx:]
    y_dir_train, y_dir_test = y_dir_all[:split_idx], y_dir_all[split_idx:]
    base_test = base_prices_all[split_idx:]

    scaler = RobustScaler()
    n_features = x_train_raw.shape[-1]
    scaler.fit(x_train_raw.reshape(-1, n_features))

    def transform_3d(arr: np.ndarray) -> np.ndarray:
        scaled = scaler.transform(arr.reshape(-1, n_features)).reshape(arr.shape)
        return np.clip(scaled, -10.0, 10.0).astype(np.float32)

    x_train = transform_3d(x_train_raw)
    x_test = transform_3d(x_test_raw)

    ret_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_ret_train))
    ret_loader = DataLoader(ret_ds, batch_size=32, shuffle=True)

    price_model = LSTMReturnModel(input_size=n_features, hidden_size=64, horizon=horizon).to(device)
    ret_opt = torch.optim.AdamW(price_model.parameters(), lr=1e-3, weight_decay=1e-4)
    ret_loss_fn = nn.HuberLoss(delta=0.02)

    price_model.train()
    for _ in range(price_epochs):
        for bx, by in ret_loader:
            bx, by = bx.to(device), by.to(device)
            ret_opt.zero_grad()
            pred = price_model(bx)
            loss = ret_loss_fn(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(price_model.parameters(), 1.0)
            ret_opt.step()

    dir_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_dir_train))
    dir_loader = DataLoader(dir_ds, batch_size=32, shuffle=True)

    dir_model = LSTMDirectionModel(input_size=n_features, hidden_size=64).to(device)
    dir_opt = torch.optim.AdamW(dir_model.parameters(), lr=1e-3, weight_decay=1e-4)
    dir_loss_fn = nn.BCEWithLogitsLoss()

    dir_model.train()
    for _ in range(dir_epochs):
        for bx, by in dir_loader:
            bx, by = bx.to(device), by.to(device)
            dir_opt.zero_grad()
            logits = dir_model(bx)
            loss = dir_loss_fn(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dir_model.parameters(), 1.0)
            dir_opt.step()

    price_model.eval()
    dir_model.eval()
    with torch.no_grad():
        test_ret_pred = price_model(torch.from_numpy(x_test).to(device)).cpu().numpy()
        test_dir_logits = dir_model(torch.from_numpy(x_test).to(device)).cpu().numpy()
        test_dir_probs = 1.0 / (1.0 + np.exp(-test_dir_logits))

        latest_window = transform_3d(raw_x[-seq_len:][None, :, :])
        latest_ret_pred = price_model(torch.from_numpy(latest_window).to(device)).cpu().numpy()[0]
        latest_prob_up = float(
            1.0 / (1.0 + math.exp(-float(dir_model(torch.from_numpy(latest_window).to(device)).cpu().numpy()[0])))
        )

    step1_pred_price = base_test * np.exp(test_ret_pred[:, 0])
    step1_actual_price = base_test * np.exp(y_ret_test[:, 0])
    rmse_1step = float(np.sqrt(np.mean((step1_pred_price - step1_actual_price) ** 2)))

    actual_up = (y_ret_test[:, 0] > 0.0).astype(float)
    pred_up_binary = (test_dir_probs >= threshold).astype(float)
    pred_down_binary = (test_dir_probs <= (1.0 - threshold)).astype(float)
    active_mask = (pred_up_binary + pred_down_binary) > 0.0

    if np.any(active_mask):
        active_calls = int(np.sum(active_mask))
        wins = int(np.sum(((test_dir_probs[active_mask] >= threshold) & (actual_up[active_mask] == 1.0)) | ((test_dir_probs[active_mask] <= (1.0 - threshold)) & (actual_up[active_mask] == 0.0))))
        losses = max(0, active_calls - wins)
        win_rate = (wins / active_calls) * 100.0
    else:
        active_calls = len(actual_up)
        wins = int(np.sum((test_dir_probs >= 0.5) == (actual_up == 1.0)))
        losses = max(0, active_calls - wins)
        win_rate = (wins / max(1, active_calls)) * 100.0

    win_loss_ratio = float(wins / losses) if losses > 0 else float(wins)

    latest_close = float(df["Close"].iloc[-1])
    proj_prices = [latest_close]
    cur_p = latest_close
    for h in range(horizon):
        r_step = float(np.clip(latest_ret_pred[h], -0.15, 0.15))
        cur_p = cur_p * math.exp(r_step)
        proj_prices.append(cur_p)

    return {
        "ticker": ticker,
        "interval": interval,
        "latest_close": latest_close,
        "latest_prob_up": float(np.clip(latest_prob_up, 0.0, 1.0)),
        "rmse_1step": rmse_1step,
        "win_rate": win_rate,
        "wins": wins,
        "losses": losses,
        "active_calls": active_calls,
        "win_loss_ratio": win_loss_ratio,
        "recent_closes": df["Close"].tail(45).astype(float).tolist(),
        "proj_prices": proj_prices[1:],
        "test_samples": int(len(x_test)),
    }


st.title("PyStockNet — Dual-LSTM Price & Direction Forecaster")
st.caption("Experimental research tool combining stationary technical features + QQQ/^VIX context. Not financial advice.")

with st.sidebar:
    st.header("Configuration")
    ticker = (
        st.text_input(
            "Ticker",
            value="NVDA",
            help="Any valid yfinance symbol, e.g. NVDA, AAPL, MSFT, TSLA, RELIANCE.NS, BTC-USD",
        )
        .strip()
        .upper()
        or "NVDA"
    )
    mode = st.selectbox("Timeframe Mode", ["Daily (1d)", "Intraday 5m (5d)"])
    seq_len = st.slider("Lookback Window (bars)", min_value=15, max_value=60, value=30, step=5)
    horizon = st.slider("Forecast Horizon (steps)", min_value=1, max_value=10, value=5)
    threshold = st.slider("Signal Confidence Threshold", min_value=0.50, max_value=0.70, value=0.55, step=0.01)
    price_epochs = st.slider("Price LSTM Epochs", min_value=15, max_value=100, value=45, step=5)
    dir_epochs = st.slider("Direction LSTM Epochs", min_value=15, max_value=100, value=35, step=5)
    auto_refresh = st.checkbox("Auto-refresh every 60s", value=False)
    run_btn = st.button("Run Forecast", type="primary", width="stretch")

if mode == "Daily (1d)":
    interval, period, start = "1d", None, "2020-01-01"
else:
    interval, period, start = "5m", "5d", None

config_key = (ticker, interval, period, start, seq_len, horizon, price_epochs, dir_epochs, threshold)

if "pystock_out" not in st.session_state or st.session_state.get("pystock_key") != config_key or run_btn:
    try:
        with st.spinner(f"Training PyStockNet models on {ticker} ({interval})..."):
            st.session_state["pystock_out"] = run_pystock_pipeline(
                ticker=ticker,
                interval=interval,
                period=period,
                start=start,
                seq_len=seq_len,
                horizon=horizon,
                price_epochs=price_epochs,
                dir_epochs=dir_epochs,
                threshold=threshold,
            )
            st.session_state["pystock_key"] = config_key
    except Exception as exc:
        st.error(f"Could not run forecast for '{ticker}': {exc}")
        st.stop()

out = st.session_state["pystock_out"]
prob_up = out["latest_prob_up"]
prob_down = 1.0 - prob_up

if prob_up >= threshold:
    signal_label = "BULLISH"
elif prob_down >= threshold:
    signal_label = "BEARISH"
else:
    signal_label = "NEUTRAL"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Latest Close", f"{out['latest_close']:.2f}")
c2.metric("Next-Bar Signal", signal_label, f"UP {prob_up * 100:.1f}% / DN {prob_down * 100:.1f}%")
c3.metric("1-Step Test RMSE", f"{out['rmse_1step']:.2f}")
c4.metric("Test Win Rate", f"{out['win_rate']:.1f}%", f"{out['wins']}W / {out['losses']}L")
c5.metric("Win / Loss Ratio", f"{out['win_loss_ratio']:.2f}", f"{out['active_calls']} active calls")

st.subheader(f"{out['ticker']} ({out['interval']}) — Recent Close & {horizon}-Step Return Projection")

recent_closes = out["recent_closes"]
proj_prices = out["proj_prices"]

hist_x = [f"T-{len(recent_closes) - 1 - idx}" for idx in range(len(recent_closes))]
hist_x[-1] = "T-0"
fut_x = [f"+{step}" for step in range(1, len(proj_prices) + 1)]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=hist_x,
        y=recent_closes,
        mode="lines",
        name=f"{out['ticker']} Recent Close",
    )
)
fig.add_trace(
    go.Scatter(
        x=fut_x,
        y=proj_prices,
        mode="lines+markers",
        name=f"Next {len(proj_prices)} Steps (Experimental)",
    )
)
fig.update_layout(
    xaxis_title="Step",
    yaxis_title="Price",
    hovermode="x unified",
    template="plotly_dark",
    height=420,
)
st.plotly_chart(fig, width="stretch")

with st.expander("Out-of-Sample Test Set Details"):
    st.write(f"**Symbol:** {out['ticker']} ({out['interval']})")
    st.write(f"**Out-of-Sample Windows Evaluated:** {out['test_samples']}")
    st.write(f"**Confidence Threshold:** {threshold:.2f}")
    st.write(f"**Directional Wins / Losses:** {out['wins']}W / {out['losses']}L across {out['active_calls']} evaluated calls")

if auto_refresh:
    time.sleep(60)
    st.rerun()
