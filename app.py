import io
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
    page_title="PyStockNet | Dual-LSTM Market Research Engine",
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
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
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
        raise ValueError(f"No market data returned for '{symbol}' ({interval}).")

    target_df = pd.DataFrame(index=raw_target.index)
    target_df["Close"] = pd.to_numeric(raw_target["Close"], errors="coerce")
    if "High" in raw_target.columns and "Low" in raw_target.columns:
        high = pd.to_numeric(raw_target["High"], errors="coerce")
        low = pd.to_numeric(raw_target["Low"], errors="coerce")
        target_df["Range_Pct"] = ((high - low) / target_df["Close"].replace(0.0, np.nan)).clip(0.0, 0.5)
    else:
        target_df["Range_Pct"] = target_df["Close"].pct_change().abs().fillna(0.0)

    target_df = target_df.dropna()
    if len(target_df) < 60:
        raise ValueError(f"Not enough bars for '{symbol}' ({len(target_df)} rows) to train reliably.")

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
    if len(out) < 60:
        raise ValueError(f"Insufficient aligned data for '{symbol}' ({len(out)} rows).")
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
    close = df["Close"].astype(float).replace(0.0, np.nan)
    qqq = df["QQQ_Close"].astype(float).replace(0.0, np.nan)
    vix = df["VIX_Close"].astype(float).replace(0.0, np.nan)
    rng = df["Range_Pct"].astype(float)

    feat["log_ret_1"] = np.log(close / close.shift(1))
    feat["log_ret_3"] = np.log(close / close.shift(3))
    feat["log_ret_5"] = np.log(close / close.shift(5))
    feat["log_ret_10"] = np.log(close / close.shift(10))

    rsi = compute_rsi(close, window=14)
    feat["rsi_norm"] = (rsi - 50.0) / 50.0

    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    feat["macd_hist_rel"] = (macd - macd_sig) / close

    vol_10 = feat["log_ret_1"].rolling(10).std()
    vol_20 = feat["log_ret_1"].rolling(20).std()
    feat["vol_10"] = vol_10
    feat["vol_20"] = vol_20
    feat["vol_regime"] = (vol_10 / vol_20.replace(0.0, np.nan)).clip(0.0, 5.0) - 1.0
    feat["range_pct"] = rng

    sma_10 = close.rolling(10).mean()
    sma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std()
    feat["dist_sma10"] = (close - sma_10) / sma_10
    feat["dist_sma20"] = (close - sma_20) / sma_20
    feat["zscore_20"] = ((close - sma_20) / std_20.replace(0.0, np.nan)).clip(-5.0, 5.0)

    feat["qqq_ret_1"] = np.log(qqq / qqq.shift(1))
    feat["qqq_ret_5"] = np.log(qqq / qqq.shift(5))
    feat["rel_strength_5"] = feat["log_ret_5"] - feat["qqq_ret_5"]
    feat["vix_level_norm"] = (vix - 20.0) / 15.0
    feat["vix_chg_1"] = np.log(vix / vix.shift(1))

    feat = feat.replace([np.inf, -np.inf], np.nan).dropna()
    return feat, list(feat.columns)


def make_sequences(
    raw_x: np.ndarray,
    close_arr: np.ndarray,
    seq_len: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, y_ret, y_dir, base_prices = [], [], [], []
    n = len(raw_x)
    max_idx = n - horizon
    for i in range(seq_len, max_idx):
        p_now = float(close_arr[i - 1])
        p_next = float(close_arr[i])
        if p_now <= 0.0 or p_next <= 0.0:
            continue

        future_rets = []
        valid = True
        for h in range(horizon):
            prev_p = float(close_arr[i + h - 1])
            curr_p = float(close_arr[i + h])
            if prev_p <= 0.0 or curr_p <= 0.0:
                valid = False
                break
            future_rets.append(math.log(curr_p / prev_p))

        if not valid or len(future_rets) != horizon:
            continue

        xs.append(raw_x[i - seq_len : i])
        y_ret.append(future_rets)
        y_dir.append(1.0 if p_next > p_now else 0.0)
        base_prices.append(p_now)

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(y_ret, dtype=np.float32),
        np.asarray(y_dir, dtype=np.float32),
        np.asarray(base_prices, dtype=np.float32),
    )


class DualHeadLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, horizon: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.return_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(32, horizon),
        )
        self.dir_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        h_last = self.norm(out[:, -1, :])
        ret_pred = self.return_head(h_last)
        dir_logit = self.dir_head(h_last).squeeze(-1)
        return ret_pred, dir_logit


def _train_model(
    model: nn.Module,
    x_tr: np.ndarray,
    y_ret_tr: np.ndarray,
    y_dir_tr: np.ndarray,
    x_va: np.ndarray,
    y_ret_va: np.ndarray,
    y_dir_va: np.ndarray,
    epochs: int,
    device: torch.device,
) -> nn.Module:
    ds_tr = TensorDataset(
        torch.from_numpy(x_tr),
        torch.from_numpy(y_ret_tr),
        torch.from_numpy(y_dir_tr),
    )
    loader_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    ret_criterion = nn.HuberLoss(delta=0.02)
    dir_criterion = nn.BCEWithLogitsLoss()

    has_val = len(x_va) >= 5
    if has_val:
        vx = torch.from_numpy(x_va).to(device)
        vy_ret = torch.from_numpy(y_ret_va).to(device)
        vy_dir = torch.from_numpy(y_dir_va).to(device)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        for bx, by_ret, by_dir in loader_tr:
            bx = bx.to(device)
            by_ret = by_ret.to(device)
            by_dir = by_dir.to(device)

            optimizer.zero_grad()
            pred_ret, pred_logit = model(bx)
            loss = ret_criterion(pred_ret, by_ret) + 0.5 * dir_criterion(pred_logit, by_dir)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if has_val:
            model.eval()
            with torch.no_grad():
                v_ret, v_logit = model(vx)
                val_loss = float(
                    (ret_criterion(v_ret, vy_ret) + 0.5 * dir_criterion(v_logit, vy_dir)).item()
                )
            scheduler.step(val_loss)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if has_val:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model


def run_pystock_pipeline(
    ticker: str,
    interval: str,
    period: str | None,
    start: str | None,
    seq_len: int,
    horizon: int,
    epochs: int,
    hidden_size: int,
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
    feat_df, feature_cols = build_features(df)
    aligned_close = df.loc[feat_df.index, "Close"].to_numpy(dtype=np.float32)
    raw_x = feat_df.to_numpy(dtype=np.float32)

    x_all, y_ret_all, y_dir_all, base_prices_all = make_sequences(
        raw_x=raw_x,
        close_arr=aligned_close,
        seq_len=seq_len,
        horizon=horizon,
    )

    if len(x_all) < 70:
        raise ValueError(
            f"Not enough windows ({len(x_all)}) for {ticker} with lookback={seq_len} and horizon={horizon}."
        )

    n_total = len(x_all)
    test_size = max(15, int(n_total * 0.15))
    val_size = max(10, int(n_total * 0.15))
    train_end = n_total - test_size - val_size
    val_end = n_total - test_size

    if train_end < 30:
        train_end = max(20, int(n_total * 0.7))
        val_end = max(train_end + 5, int(n_total * 0.85))
        test_size = max(5, n_total - val_end)

    x_tr_raw, x_va_raw, x_te_raw = x_all[:train_end], x_all[train_end:val_end], x_all[val_end:]
    y_ret_tr, y_ret_va, y_ret_te = y_ret_all[:train_end], y_ret_all[train_end:val_end], y_ret_all[val_end:]
    y_dir_tr, y_dir_va, y_dir_te = y_dir_all[:train_end], y_dir_all[train_end:val_end], y_dir_all[val_end:]
    base_te = base_prices_all[val_end:]

    n_features = x_tr_raw.shape[-1]
    scaler = RobustScaler()
    scaler.fit(x_tr_raw.reshape(-1, n_features))

    def transform_3d(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0:
            return np.empty((0, seq_len, n_features), dtype=np.float32)
        scaled = scaler.transform(arr.reshape(-1, n_features)).reshape(arr.shape)
        return np.clip(scaled, -8.0, 8.0).astype(np.float32)

    x_tr = transform_3d(x_tr_raw)
    x_va = transform_3d(x_va_raw)
    x_te = transform_3d(x_te_raw)

    model = DualHeadLSTM(input_size=n_features, hidden_size=hidden_size, horizon=horizon).to(device)
    model = _train_model(
        model=model,
        x_tr=x_tr,
        y_ret_tr=y_ret_tr,
        y_dir_tr=y_dir_tr,
        x_va=x_va,
        y_ret_va=y_ret_va,
        y_dir_va=y_dir_va,
        epochs=epochs,
        device=device,
    )

    model.eval()
    with torch.no_grad():
        te_ret_pred, te_dir_logit = model(torch.from_numpy(x_te).to(device))
        test_ret_pred = te_ret_pred.cpu().numpy()
        test_dir_probs = 1.0 / (1.0 + np.exp(-te_dir_logit.cpu().numpy()))

        latest_window = transform_3d(raw_x[-seq_len:][None, :, :])
        lat_ret_pred, lat_dir_logit = model(torch.from_numpy(latest_window).to(device))
        latest_ret_pred = lat_ret_pred.cpu().numpy()[0]
        latest_prob_up = float(1.0 / (1.0 + math.exp(-float(lat_dir_logit.cpu().numpy()[0]))))

    step1_pred_price = base_te * np.exp(np.clip(test_ret_pred[:, 0], -0.25, 0.25))
    step1_actual_price = base_te * np.exp(np.clip(y_ret_te[:, 0], -0.25, 0.25))
    baseline_pred_price = base_te  # No-change persistence baseline

    rmse_1step = float(np.sqrt(np.mean((step1_pred_price - step1_actual_price) ** 2)))
    baseline_rmse = float(np.sqrt(np.mean((baseline_pred_price - step1_actual_price) ** 2)))
    rmse_skill_pct = ((baseline_rmse - rmse_1step) / max(baseline_rmse, 1e-8)) * 100.0

    actual_up = (y_ret_te[:, 0] > 0.0).astype(bool)
    bull_calls = test_dir_probs >= threshold
    bear_calls = test_dir_probs <= (1.0 - threshold)
    active_mask = bull_calls | bear_calls

    if np.any(active_mask):
        active_calls = int(np.sum(active_mask))
        wins = int(
            np.sum((bull_calls[active_mask] & actual_up[active_mask]) | (bear_calls[active_mask] & (~actual_up[active_mask])))
        )
        losses = max(0, active_calls - wins)
        win_rate = (wins / active_calls) * 100.0
    else:
        active_calls = int(len(actual_up))
        wins = int(np.sum((test_dir_probs >= 0.5) == actual_up))
        losses = max(0, active_calls - wins)
        win_rate = (wins / max(1, active_calls)) * 100.0

    win_loss_ratio = float(wins / losses) if losses > 0 else float(wins)

    latest_close = float(df["Close"].iloc[-1])
    ret_std_1step = float(np.std(y_ret_tr[:, 0])) if len(y_ret_tr) > 1 else 0.015
    ret_std_1step = float(np.clip(ret_std_1step, 0.003, 0.08))

    proj_prices = [latest_close]
    upper_band = [latest_close]
    lower_band = [latest_close]
    cur_p = latest_close
    cum_log_ret = 0.0

    for step_idx in range(horizon):
        r_step = float(np.clip(latest_ret_pred[step_idx], -0.12, 0.12))
        cum_log_ret += r_step
        cur_p = latest_close * math.exp(cum_log_ret)
        sigma_h = ret_std_1step * math.sqrt(step_idx + 1)
        proj_prices.append(cur_p)
        upper_band.append(cur_p * math.exp(sigma_h))
        lower_band.append(cur_p * math.exp(-sigma_h))

    return {
        "ticker": ticker,
        "interval": interval,
        "latest_close": latest_close,
        "latest_prob_up": float(np.clip(latest_prob_up, 0.0, 1.0)),
        "rmse_1step": rmse_1step,
        "baseline_rmse": baseline_rmse,
        "rmse_skill_pct": rmse_skill_pct,
        "win_rate": win_rate,
        "wins": wins,
        "losses": losses,
        "active_calls": active_calls,
        "win_loss_ratio": win_loss_ratio,
        "recent_closes": df["Close"].tail(45).astype(float).tolist(),
        "proj_prices": proj_prices,   # Starts at T-0 (latest_close), then +1..+H
        "upper_band": upper_band,
        "lower_band": lower_band,
        "test_samples": int(len(x_te)),
        "train_samples": int(len(x_tr)),
        "val_samples": int(len(x_va)),
        "num_features": int(n_features),
        "feature_cols": feature_cols,
        "device": str(device),
    }


st.title("PyStockNet — Dual-LSTM Market Research Engine")
st.caption("Stationary technical + macro context (QQQ / ^VIX) forecasting engine with walk-forward holdout benchmarking. Not financial advice.")

with st.sidebar:
    st.header("Configuration")
    ticker = (
        st.text_input(
            "Ticker Symbol",
            value="NVDA",
            help="Any valid yfinance ticker: NVDA, AAPL, MSFT, TSLA, RELIANCE.NS, BTC-USD, ^NSEI",
        )
        .strip()
        .upper()
        or "NVDA"
    )
    mode = st.selectbox("Timeframe Mode", ["Daily (1d)", "Intraday 5m (5d)"])
    seq_len = st.slider("Lookback Window (bars)", min_value=15, max_value=60, value=30, step=5)
    horizon = st.slider("Forecast Horizon (steps)", min_value=1, max_value=10, value=5)
    threshold = st.slider("Signal Confidence Threshold", min_value=0.50, max_value=0.75, value=0.55, step=0.01)
    hidden_size = st.selectbox("LSTM Hidden Size", [32, 64, 96], index=1)
    epochs = st.slider("Training Epochs", min_value=15, max_value=120, value=50, step=5)
    auto_refresh = st.checkbox("Auto-refresh every 60s", value=False)
    run_btn = st.button("Run Forecast", type="primary", width="stretch")

if mode == "Daily (1d)":
    interval, period, start = "1d", None, "2020-01-01"
else:
    interval, period, start = "5m", "5d", None

config_key = (ticker, interval, period, start, seq_len, horizon, hidden_size, epochs, threshold)

if "pystock_out" not in st.session_state or st.session_state.get("pystock_key") != config_key or run_btn:
    try:
        with st.spinner(f"Training Dual-LSTM engine on {ticker} ({interval})..."):
            st.session_state["pystock_out"] = run_pystock_pipeline(
                ticker=ticker,
                interval=interval,
                period=period,
                start=start,
                seq_len=seq_len,
                horizon=horizon,
                epochs=epochs,
                hidden_size=hidden_size,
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
c3.metric("1-Step Holdout RMSE", f"{out['rmse_1step']:.2f}", f"vs {out['baseline_rmse']:.2f} naive ({out['rmse_skill_pct']:+.1f}%)")
c4.metric("Holdout Win Rate", f"{out['win_rate']:.1f}%", f"{out['wins']}W / {out['losses']}L")
c5.metric("Win / Loss Ratio", f"{out['win_loss_ratio']:.2f}", f"{out['active_calls']} active calls")

st.subheader(f"{out['ticker']} ({out['interval']}) — Recent Close & {horizon}-Step Trajectory")

recent_closes = out["recent_closes"]
proj_prices = out["proj_prices"]      # [T-0, +1, ..., +H]
upper_band = out["upper_band"]
lower_band = out["lower_band"]

hist_x = [f"T-{len(recent_closes) - 1 - idx}" for idx in range(len(recent_closes))]
hist_x[-1] = "T-0"
proj_x = ["T-0"] + [f"+{step}" for step in range(1, len(proj_prices))]

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=proj_x + proj_x[::-1],
        y=upper_band + lower_band[::-1],
        fill="toself",
        fillcolor="rgba(56, 189, 248, 0.14)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        name="±1σ Volatility Band",
    )
)

fig.add_trace(
    go.Scatter(
        x=hist_x,
        y=recent_closes,
        mode="lines",
        line=dict(width=2.5),
        name=f"{out['ticker']} Historical Close",
    )
)

fig.add_trace(
    go.Scatter(
        x=proj_x,
        y=proj_prices,
        mode="lines+markers",
        line=dict(width=2.5, dash="dot"),
        marker=dict(size=7),
        name=f"Next {horizon} Steps Projection",
    )
)

fig.update_layout(
    xaxis_title="Step",
    yaxis_title="Price",
    hovermode="x unified",
    template="plotly_dark",
    height=440,
)
st.plotly_chart(fig, width="stretch")

forecast_df = pd.DataFrame(
    {
        "Step": proj_x[1:],
        "Projected_Price": [round(p, 4) for p in proj_prices[1:]],
        "Lower_1Sigma": [round(p, 4) for p in lower_band[1:]],
        "Upper_1Sigma": [round(p, 4) for p in upper_band[1:]],
    }
)

col_tbl, col_meta = st.columns([1.3, 1.0])
with col_tbl:
    st.markdown("**Horizon Projection Table**")
    st.dataframe(forecast_df, width="stretch", hide_index=True)

    csv_buf = io.StringIO()
    forecast_df.to_csv(csv_buf, index=False)
    st.download_button(
        label="Download Forecast CSV",
        data=csv_buf.getvalue(),
        file_name=f"{out['ticker']}_{out['interval']}_forecast.csv",
        mime="text/csv",
    )

with col_meta:
    with st.expander("Holdout & Architecture Diagnostics", expanded=True):
        st.write(f"**Symbol & Interval:** `{out['ticker']}` (`{out['interval']}`)")
        st.write(f"**Split Sizes (Train / Val / Holdout):** {out['train_samples']} / {out['val_samples']} / {out['test_samples']}")
        st.write(f"**Stationary Features ({out['num_features']}):** `{', '.join(out['feature_cols'])}`")
        st.write(f"**Confidence Threshold:** `{threshold:.2f}` | **Compute:** `{out['device'].upper()}`")

if auto_refresh:
    time.sleep(60)
    st.rerun()
