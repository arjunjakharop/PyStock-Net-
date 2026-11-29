import time
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import root_mean_squared_error

st.set_page_config(page_title="PyStockNet | AI Market Forecaster", layout="wide")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def flatten_yf(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


@st.cache_data(ttl=120, show_spinner=False)
def load_market_frame(
    ticker: str = "NVDA",
    context_tickers: tuple[str, ...] = ("QQQ", "^VIX"),
    start: str | None = "2020-01-01",
    period: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    intraday = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
    if interval in intraday and period is None:
        period = "5d" if interval == "1m" else ("60d" if interval != "1h" else "730d")
        start = None

    kwargs = {"interval": interval, "auto_adjust": True, "progress": False}
    if period is not None:
        kwargs["period"] = period
    else:
        kwargs["start"] = start

    base_df = flatten_yf(yf.download(ticker, **kwargs))
    if base_df.empty:
        raise RuntimeError(f"No rows returned for {ticker} ({interval}).")

    frame = base_df[["Open", "High", "Low", "Close", "Volume"]].copy()

    for ctx in context_tickers:
        ctx_df = flatten_yf(yf.download(ctx, **kwargs))
        if not ctx_df.empty and "Close" in ctx_df.columns:
            col_name = f"{ctx.replace('^', '').lower()}_close"
            frame[col_name] = ctx_df["Close"].reindex(frame.index).ffill()

    return frame


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    prev_close = out["Close"].shift(1).replace(0, np.nan)

    out["ret"] = out["Close"].pct_change()
    out["log_ret"] = np.log(out["Close"] / prev_close)
    out["hl_range"] = (out["High"] - out["Low"]) / out["Close"].replace(0, np.nan)
    out["oc_gap"] = (out["Open"] - prev_close) / prev_close
    out["vol_chg"] = out["Volume"].pct_change()
    out["vol_ratio_20"] = out["Volume"] / out["Volume"].rolling(20).mean().replace(0, np.nan)
    out["volat_20"] = out["ret"].rolling(20).std()
    out["sma_ratio_10"] = out["Close"] / out["Close"].rolling(10).mean().replace(0, np.nan) - 1.0
    out["sma_ratio_30"] = out["Close"] / out["Close"].rolling(30).mean().replace(0, np.nan) - 1.0

    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_norm"] = (macd - signal) / out["Close"].replace(0, np.nan)

    delta = out["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + gain / (loss + 1e-8)))

    cols = [
        "ret", "log_ret", "hl_range", "oc_gap",
        "vol_chg", "vol_ratio_20", "volat_20",
        "sma_ratio_10", "sma_ratio_30", "macd_hist_norm", "rsi_14",
    ]

    if "qqq_close" in out.columns:
        out["qqq_ret"] = out["qqq_close"].pct_change()
        out["rel_ret_qqq"] = out["ret"] - out["qqq_ret"]
        cols.extend(["qqq_ret", "rel_ret_qqq"])

    if "vix_close" in out.columns:
        out["vix_chg"] = out["vix_close"].pct_change()
        cols.extend(["vix_close", "vix_chg"])

    out = out.replace([np.inf, -np.inf], np.nan).dropna().copy()
    return out, cols


def build_multistep_sequences(scaled_x: np.ndarray, returns: np.ndarray, seq_len: int, horizon: int):
    X_seq, Y_seq, base_idx = [], [], []
    for i in range(seq_len - 1, len(returns) - horizon):
        X_seq.append(scaled_x[i - seq_len + 1 : i + 1])
        Y_seq.append(returns[i + 1 : i + 1 + horizon])
        base_idx.append(i)
    return (
        np.asarray(X_seq, dtype=np.float32),
        np.asarray(Y_seq, dtype=np.float32),
        np.asarray(base_idx, dtype=np.int64),
    )


def build_direction_sequences(scaled_x: np.ndarray, returns: np.ndarray, seq_len: int):
    X_seq, y_dir, next_ret = [], [], []
    for i in range(seq_len - 1, len(returns) - 1):
        X_seq.append(scaled_x[i - seq_len + 1 : i + 1])
        r_next = returns[i + 1]
        y_dir.append(1.0 if r_next > 0 else 0.0)
        next_ret.append(r_next)
    return (
        np.asarray(X_seq, dtype=np.float32),
        np.asarray(y_dir, dtype=np.float32),
        np.asarray(next_ret, dtype=np.float32),
    )


class PriceReturnLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, horizon: int = 5, dropout: float = 0.25):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.SiLU(), nn.Dropout(dropout), nn.Linear(32, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.norm(out[:, -1, :]))


class DirectionLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.norm(out[:, -1, :])).squeeze(-1)


def compute_win_stats(probs_up: np.ndarray, next_rets: np.ndarray, threshold: float = 0.55) -> dict:
    calls = np.zeros_like(probs_up, dtype=np.int64)
    calls[probs_up >= threshold] = 1
    calls[(1.0 - probs_up) >= threshold] = -1

    active = calls != 0
    if active.sum() == 0:
        return {"calls": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "win_loss_ratio": 0.0}

    signed_rets = calls[active] * next_rets[active]
    wins = int((signed_rets > 0).sum())
    losses = int((signed_rets <= 0).sum())
    win_rate = (wins / active.sum()) * 100.0
    win_loss_ratio = (wins / losses) if losses > 0 else float("inf")
    return {
        "calls": int(active.sum()),
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "win_loss_ratio": win_loss_ratio,
    }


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
):
    raw = load_market_frame(ticker=ticker, start=start, period=period, interval=interval)
    feat_df, feature_cols = engineer_features(raw)

    feats = feat_df[feature_cols].values
    rets = feat_df["ret"].values
    closes = feat_df["Close"].values
    dates = feat_df.index

    split = int(0.8 * len(feat_df))
    tr_feats_raw, te_feats_raw = feats[:split], feats[split:]
    tr_rets_raw, te_rets_raw = rets[:split], rets[split:]
    tr_close_raw, te_close_raw = closes[:split], closes[split:]
    te_dates_raw = dates[split:]

    scaler = RobustScaler()
    tr_feats = scaler.fit_transform(tr_feats_raw)
    te_feats = scaler.transform(te_feats_raw)

    X_tr_p, y_tr_p, tr_base = build_multistep_sequences(tr_feats, tr_rets_raw, seq_len, horizon)
    X_te_p, y_te_p, te_base = build_multistep_sequences(te_feats, te_rets_raw, seq_len, horizon)

    price_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_p), torch.from_numpy(y_tr_p)), batch_size=64, shuffle=True)
    price_model = PriceReturnLSTM(len(feature_cols), horizon=horizon).to(device)
    p_crit = nn.HuberLoss(delta=0.02)
    p_opt = torch.optim.AdamW(price_model.parameters(), lr=1e-3, weight_decay=1e-4)

    for _ in range(price_epochs):
        price_model.train()
        for bx, by in price_loader:
            bx, by = bx.to(device), by.to(device)
            p_opt.zero_grad()
            loss = p_crit(price_model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(price_model.parameters(), 1.0)
            p_opt.step()

    price_model.eval()
    with torch.no_grad():
        tr_pred_rets = price_model(torch.from_numpy(X_tr_p).to(device)).cpu().numpy()
        te_pred_rets = price_model(torch.from_numpy(X_te_p).to(device)).cpu().numpy()

    tr_act_p = tr_close_raw[tr_base + 1]
    tr_pred_p = tr_close_raw[tr_base] * (1.0 + tr_pred_rets[:, 0])
    te_act_p = te_close_raw[te_base + 1]
    te_pred_p = te_close_raw[te_base] * (1.0 + te_pred_rets[:, 0])
    eval_dates = te_dates_raw[te_base + 1]

    train_rmse = root_mean_squared_error(tr_act_p, tr_pred_p)
    test_rmse = root_mean_squared_error(te_act_p, te_pred_p)

    X_tr_d, y_tr_d, _ = build_direction_sequences(tr_feats, tr_rets_raw, seq_len)
    X_te_d, y_te_d, te_next_ret = build_direction_sequences(te_feats, te_rets_raw, seq_len)

    dir_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_d), torch.from_numpy(y_tr_d)), batch_size=64, shuffle=True)
    dir_model = DirectionLSTM(len(feature_cols)).to(device)
    d_crit = nn.BCEWithLogitsLoss()
    d_opt = torch.optim.AdamW(dir_model.parameters(), lr=1e-3, weight_decay=1e-4)

    for _ in range(dir_epochs):
        dir_model.train()
        for bx, by in dir_loader:
            bx, by = bx.to(device), by.to(device)
            d_opt.zero_grad()
            loss = d_crit(dir_model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(dir_model.parameters(), 1.0)
            d_opt.step()

    dir_model.eval()
    with torch.no_grad():
        te_probs_up = torch.sigmoid(dir_model(torch.from_numpy(X_te_d).to(device))).cpu().numpy()
        latest_scaled = scaler.transform(feats[-seq_len:])
        latest_t = torch.from_numpy(latest_scaled).unsqueeze(0).float().to(device)
        fut_rets = price_model(latest_t).cpu().numpy().flatten()
        latest_prob_up = float(torch.sigmoid(dir_model(latest_t)).item())

    all_bar_acc = ((te_probs_up >= 0.5).astype(np.float32) == y_te_d).mean() * 100.0
    win_stats = compute_win_stats(te_probs_up, te_next_ret, threshold=threshold)

    last_price = float(closes[-1])
    proj_prices = []
    cur = last_price
    for r in fut_rets:
        cur = cur * (1.0 + float(r))
        proj_prices.append(cur)

    return {
        "closes": closes,
        "last_price": last_price,
        "proj_prices": np.asarray(proj_prices),
        "latest_prob_up": latest_prob_up,
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "all_bar_acc": all_bar_acc,
        "win_stats": win_stats,
        "eval_dates": eval_dates,
        "te_act_p": te_act_p,
        "te_pred_p": te_pred_p,
    }


st.title("PyStockNet — Dual-LSTM Price & Direction Forecaster")
st.caption("Experimental research tool combining stationary technical features + QQQ/^VIX context. Not financial advice.")

with st.sidebar:
    st.header("Configuration")
    ticker = st.text_input("Ticker", value="NVDA").strip().upper() or "NVDA"
    mode = st.selectbox("Timeframe Mode", ["Daily (1d)", "Intraday 5m (5d)"])
    seq_len = st.slider("Lookback Window (bars)", min_value=15, max_value=60, value=30, step=5)
    horizon = st.slider("Forecast Horizon (steps)", min_value=1, max_value=10, value=5)
    threshold = st.slider("Signal Confidence Threshold", min_value=0.50, max_value=0.70, value=0.55, step=0.01)
    price_epochs = st.slider("Price LSTM Epochs", min_value=15, max_value=100, value=45, step=5)
    dir_epochs = st.slider("Direction LSTM Epochs", min_value=15, max_value=100, value=35, step=5)
    auto_refresh = st.checkbox("Auto-refresh every 60s", value=False)
    run_btn = st.button("Run Forecast", type="primary", use_container_width=True)

if mode == "Daily (1d)":
    interval, period, start = "1d", None, "2020-01-01"
else:
    interval, period, start = "5m", "5d", None

config_key = (ticker, interval, period, start, seq_len, horizon, price_epochs, dir_epochs, threshold)

if "pystock_out" not in st.session_state or st.session_state.get("pystock_key") != config_key or run_btn:
    st.cache_data.clear()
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
    except Exception as e:
        st.error(f"Could not run forecast for '{ticker}': {e}")
        st.stop()

out = st.session_state["pystock_out"]
prob_up = out["latest_prob_up"]
prob_down = 1.0 - prob_up

if prob_up >= threshold:
    signal_label = "▲ LIKELY UP"
elif prob_down >= threshold:
    signal_label = "▼ LIKELY DOWN"
else:
    signal_label = "● NEUTRAL"

ws = out["win_stats"]
ratio_str = "∞" if np.isinf(ws["win_loss_ratio"]) else f"{ws['win_loss_ratio']:.2f}"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Latest Close", f"{out['last_price']:.2f}")
c2.metric("Next-Bar Signal", signal_label, f"UP {prob_up*100:.1f}% / DN {prob_down*100:.1f}%")
c3.metric("1-Step Test RMSE", f"{out['test_rmse']:.2f}")
c4.metric("Test Win Rate", f"{ws['win_rate']:.1f}%", f"{ws['wins']}W / {ws['losses']}L")
c5.metric("Win / Loss Ratio", ratio_str, f"{ws['calls']} active calls")

hist = out["closes"][-45:]
proj = out["proj_prices"]
hist_x = [f"T-{len(hist)-1-i}" for i in range(len(hist))]
proj_x = [f"+{i+1}" for i in range(len(proj))]

fig = go.Figure()
fig.add_trace(go.Scatter(x=hist_x, y=hist, mode="lines", name=f"{ticker} Recent Close"))
fig.add_trace(
    go.Scatter(
        x=[hist_x[-1]] + proj_x,
        y=np.concatenate([[out["last_price"]], proj]),
        mode="lines+markers",
        name=f"Next {horizon} Steps (Experimental)",
        line=dict(dash="dash"),
    )
)
fig.update_layout(title=f"{ticker} ({interval}) — Recent Close & {horizon}-Step Return Projection", xaxis_title="Step", yaxis_title="Price", height=430)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Out-of-Sample Test Set Details"):
    st.write(f"All-bar direction accuracy (50% cutoff): **{out['all_bar_acc']:.2f}%** | Train RMSE: **{out['train_rmse']:.2f}**")
    st.dataframe(
        pd.DataFrame({
            "Actual": np.round(out["te_act_p"][-20:], 2),
            "Predicted_1Step": np.round(out["te_pred_p"][-20:], 2),
        }, index=out["eval_dates"][-20:]),
        use_container_width=True,
    )

if auto_refresh:
    time.sleep(60)
    st.cache_data.clear()
    st.rerun()