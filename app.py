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
    page_title="PyStockNet Pro | Neural Market Research Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 0.75rem 0.9rem;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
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
    start: str | None = "2019-01-01",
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

    if "Volume" in raw_target.columns:
        vol = pd.to_numeric(raw_target["Volume"], errors="coerce").fillna(0.0)
        vol_ma = vol.rolling(20, min_periods=1).mean().replace(0.0, np.nan)
        target_df["Rel_Vol"] = (vol / vol_ma).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.0, 10.0)
    else:
        target_df["Rel_Vol"] = 1.0

    target_df = target_df.dropna()
    if len(target_df) < 70:
        raise ValueError(f"Insufficient history for '{symbol}' ({len(target_df)} rows).")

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
    if len(out) < 70:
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
    close = df["Close"].astype(float).replace(0.0, np.nan)
    qqq = df["QQQ_Close"].astype(float).replace(0.0, np.nan)
    vix = df["VIX_Close"].astype(float).replace(0.0, np.nan)

    feat["log_ret_1"] = np.log(close / close.shift(1))
    feat["log_ret_2"] = np.log(close / close.shift(2))
    feat["log_ret_5"] = np.log(close / close.shift(5))
    feat["log_ret_10"] = np.log(close / close.shift(10))
    feat["log_ret_20"] = np.log(close / close.shift(20))

    rsi_14 = compute_rsi(close, window=14)
    rsi_7 = compute_rsi(close, window=7)
    feat["rsi14_norm"] = (rsi_14 - 50.0) / 50.0
    feat["rsi7_norm"] = (rsi_7 - 50.0) / 50.0

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    feat["macd_hist_rel"] = (macd - macd_sig) / close

    vol_10 = feat["log_ret_1"].rolling(10).std()
    vol_20 = feat["log_ret_1"].rolling(20).std()
    feat["vol_10"] = vol_10
    feat["vol_20"] = vol_20
    feat["vol_ratio"] = (vol_10 / vol_20.replace(0.0, np.nan)).clip(0.0, 5.0) - 1.0
    feat["range_pct"] = df["Range_Pct"].astype(float)
    feat["log_rel_vol"] = np.log(df["Rel_Vol"].astype(float).clip(1e-3, 20.0))

    sma_10 = close.rolling(10).mean()
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    std_20 = close.rolling(20).std()
    feat["dist_sma10"] = (close - sma_10) / sma_10
    feat["dist_sma20"] = (close - sma_20) / sma_20
    feat["dist_sma50"] = (close - sma_50) / sma_50
    feat["bb_zscore"] = ((close - sma_20) / std_20.replace(0.0, np.nan)).clip(-5.0, 5.0)

    feat["qqq_ret_1"] = np.log(qqq / qqq.shift(1))
    feat["qqq_ret_5"] = np.log(qqq / qqq.shift(5))
    feat["alpha_5d"] = feat["log_ret_5"] - feat["qqq_ret_5"]
    feat["vix_norm"] = (vix - 20.0) / 15.0
    feat["vix_ret_1"] = np.log(vix / vix.shift(1))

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


class AttentionDualRecurrentNet(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        horizon: int,
        arch: str = "BiLSTM+Attn",
    ):
        super().__init__()
        self.arch = arch
        bidirectional = arch == "BiLSTM+Attn"
        num_dirs = 2 if bidirectional else 1

        if arch == "GRU":
            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.2 if num_layers > 1 else 0.0,
                bidirectional=False,
            )
        else:
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.2 if num_layers > 1 else 0.0,
                bidirectional=bidirectional,
            )

        feat_dim = hidden_size * num_dirs
        self.attn = nn.Sequential(
            nn.Linear(feat_dim, max(16, hidden_size // 2)),
            nn.Tanh(),
            nn.Linear(max(16, hidden_size // 2), 1),
        )
        self.norm = nn.LayerNorm(feat_dim * 2)

        self.return_head = nn.Sequential(
            nn.Linear(feat_dim * 2, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, horizon),
        )
        self.dir_head = nn.Sequential(
            nn.Linear(feat_dim * 2, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_out, _ = self.rnn(x)
        weights = torch.softmax(self.attn(seq_out).squeeze(-1), dim=1).unsqueeze(-1)
        ctx_vec = torch.sum(seq_out * weights, dim=1)
        last_vec = seq_out[:, -1, :]
        fused = self.norm(torch.cat([last_vec, ctx_vec], dim=-1))
        ret_pred = self.return_head(fused)
        dir_logit = self.dir_head(fused).squeeze(-1)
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
    lr: float,
    device: torch.device,
) -> tuple[nn.Module, list[float], list[float]]:
    ds_tr = TensorDataset(
        torch.from_numpy(x_tr),
        torch.from_numpy(y_ret_tr),
        torch.from_numpy(y_dir_tr),
    )
    loader_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    ret_criterion = nn.HuberLoss(delta=0.02)
    dir_criterion = nn.BCEWithLogitsLoss()

    has_val = len(x_va) >= 5
    if has_val:
        vx = torch.from_numpy(x_va).to(device)
        vy_ret = torch.from_numpy(y_ret_va).to(device)
        vy_dir = torch.from_numpy(y_dir_va).to(device)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_curve: list[float] = []
    val_curve: list[float] = []

    for _ in range(epochs):
        model.train()
        batch_losses = []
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
            batch_losses.append(float(loss.item()))

        scheduler.step()
        tr_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
        train_curve.append(tr_loss)

        if has_val:
            model.eval()
            with torch.no_grad():
                v_ret, v_logit = model(vx)
                v_loss = float(
                    (ret_criterion(v_ret, vy_ret) + 0.5 * dir_criterion(v_logit, vy_dir)).item()
                )
            val_curve.append(v_loss)
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            val_curve.append(tr_loss)

    if has_val:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, train_curve, val_curve


def run_pystock_pipeline(
    ticker: str,
    interval: str,
    period: str | None,
    start: str | None,
    seq_len: int,
    horizon: int,
    epochs: int,
    hidden_size: int,
    num_layers: int,
    arch: str,
    lr: float,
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
            f"Not enough windows ({len(x_all)}) for '{ticker}' with lookback={seq_len} and horizon={horizon}."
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

    model = AttentionDualRecurrentNet(
        input_size=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        horizon=horizon,
        arch=arch,
    ).to(device)

    model, train_curve, val_curve = _train_model(
        model=model,
        x_tr=x_tr,
        y_ret_tr=y_ret_tr,
        y_dir_tr=y_dir_tr,
        x_va=x_va,
        y_ret_va=y_ret_va,
        y_dir_va=y_dir_va,
        epochs=epochs,
        lr=lr,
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
    step1_errors = step1_pred_price - step1_actual_price

    rmse_1step = float(np.sqrt(np.mean(step1_errors ** 2)))
    mae_1step = float(np.mean(np.abs(step1_errors)))
    baseline_rmse = float(np.sqrt(np.mean((base_te - step1_actual_price) ** 2)))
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
    band_1s_hi, band_1s_lo = [latest_close], [latest_close]
    band_2s_hi, band_2s_lo = [latest_close], [latest_close]
    cum_log_ret = 0.0

    for step_idx in range(horizon):
        r_step = float(np.clip(latest_ret_pred[step_idx], -0.12, 0.12))
        cum_log_ret += r_step
        cur_p = latest_close * math.exp(cum_log_ret)
        sigma_h = ret_std_1step * math.sqrt(step_idx + 1)
        proj_prices.append(cur_p)
        band_1s_hi.append(cur_p * math.exp(sigma_h))
        band_1s_lo.append(cur_p * math.exp(-sigma_h))
        band_2s_hi.append(cur_p * math.exp(2.0 * sigma_h))
        band_2s_lo.append(cur_p * math.exp(-2.0 * sigma_h))

    return {
        "ticker": ticker,
        "interval": interval,
        "arch": arch,
        "latest_close": latest_close,
        "latest_prob_up": float(np.clip(latest_prob_up, 0.0, 1.0)),
        "rmse_1step": rmse_1step,
        "mae_1step": mae_1step,
        "baseline_rmse": baseline_rmse,
        "rmse_skill_pct": rmse_skill_pct,
        "win_rate": win_rate,
        "wins": wins,
        "losses": losses,
        "active_calls": active_calls,
        "win_loss_ratio": win_loss_ratio,
        "recent_closes": df["Close"].tail(45).astype(float).tolist(),
        "proj_prices": proj_prices,
        "band_1s_hi": band_1s_hi,
        "band_1s_lo": band_1s_lo,
        "band_2s_hi": band_2s_hi,
        "band_2s_lo": band_2s_lo,
        "step1_errors": step1_errors.tolist(),
        "train_curve": train_curve,
        "val_curve": val_curve,
        "test_samples": int(len(x_te)),
        "train_samples": int(len(x_tr)),
        "val_samples": int(len(x_va)),
        "num_features": int(n_features),
        "feature_cols": feature_cols,
        "device": str(device),
    }


st.title("PyStockNet Pro — Neural Market Research Terminal")
st.caption("Attention-augmented recurrent forecasting engine with QQQ / ^VIX macro context and holdout benchmarking. Not financial advice.")

with st.sidebar:
    st.header("Model & Market Controls")
    ticker = (
        st.text_input(
            "Target Ticker",
            value="NVDA",
            help="Any yfinance symbol: NVDA, AAPL, MSFT, TSLA, RELIANCE.NS, BTC-USD, ^NSEI",
        )
        .strip()
        .upper()
        or "NVDA"
    )
    mode = st.selectbox("Timeframe Mode", ["Daily (1d)", "Intraday 5m (5d)"])
    arch = st.selectbox("Backbone Architecture", ["BiLSTM+Attn", "LSTM+Attn", "GRU"])
    seq_len = st.slider("Lookback Window (bars)", min_value=15, max_value=60, value=30, step=5)
    horizon = st.slider("Forecast Horizon (steps)", min_value=1, max_value=10, value=5)
    threshold = st.slider("Signal Confidence Threshold", min_value=0.50, max_value=0.75, value=0.55, step=0.01)

    with st.expander("Advanced Training Hyperparameters"):
        hidden_size = st.selectbox("Hidden Dimension", [32, 64, 96, 128], index=1)
        num_layers = st.selectbox("Recurrent Layers", [1, 2, 3], index=1)
        epochs = st.slider("Max Epochs", min_value=20, max_value=150, value=60, step=5)
        lr = st.select_slider("Learning Rate", options=[2e-3, 1e-3, 5e-4, 2.5e-4], value=1e-3)

    auto_refresh = st.checkbox("Auto-refresh every 60s", value=False)
    run_btn = st.button("Run Forecast", type="primary", width="stretch")

if mode == "Daily (1d)":
    interval, period, start = "1d", None, "2019-01-01"
else:
    interval, period, start = "5m", "5d", None

config_key = (ticker, interval, period, start, seq_len, horizon, epochs, hidden_size, num_layers, arch, lr, threshold)

if "pystock_out" not in st.session_state or st.session_state.get("pystock_key") != config_key or run_btn:
    try:
        with st.spinner(f"Training {arch} engine on {ticker} ({interval})..."):
            st.session_state["pystock_out"] = run_pystock_pipeline(
                ticker=ticker,
                interval=interval,
                period=period,
                start=start,
                seq_len=seq_len,
                horizon=horizon,
                epochs=epochs,
                hidden_size=hidden_size,
                num_layers=num_layers,
                arch=arch,
                lr=lr,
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

tab1, tab2, tab3 = st.tabs(["📈 Forecast & Trajectory", "🧪 Model & Holdout Diagnostics", "📡 Multi-Ticker Radar"])

with tab1:
    st.subheader(f"{out['ticker']} ({out['interval']}) — Recent Close & {horizon}-Step Forward Trajectory")

    recent_closes = out["recent_closes"]
    proj_prices = out["proj_prices"]
    b1_hi, b1_lo = out["band_1s_hi"], out["band_1s_lo"]
    b2_hi, b2_lo = out["band_2s_hi"], out["band_2s_lo"]

    n_hist = len(recent_closes)
    hist_x_num = list(range(-(n_hist - 1), 1))            # [-44, ..., 0]
    proj_x_num = list(range(0, len(proj_prices)))        # [0, +1, ..., +H]

    tick_vals = hist_x_num[::5] + ([0] if 0 not in hist_x_num[::5] else []) + proj_x_num[1:]
    tick_vals = sorted(set(tick_vals))
    tick_text = [("T-0" if v == 0 else (f"T{v}" if v < 0 else f"+{v}")) for v in tick_vals]

    fig = go.Figure()

    # ±2σ outer cone
    fig.add_trace(
        go.Scatter(
            x=proj_x_num + proj_x_num[::-1],
            y=b2_hi + b2_lo[::-1],
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.08)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="±2σ Envelope",
        )
    )

    # ±1σ inner cone
    fig.add_trace(
        go.Scatter(
            x=proj_x_num + proj_x_num[::-1],
            y=b1_hi + b1_lo[::-1],
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.18)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="±1σ Volatility Band",
        )
    )

    # Historical closes ending at x = 0 (T-0)
    fig.add_trace(
        go.Scatter(
            x=hist_x_num,
            y=recent_closes,
            mode="lines",
            line=dict(width=2.5, color="#38BDF8"),
            name=f"{out['ticker']} Historical Close",
        )
    )

    # Forward trajectory starting at x = 0 (T-0)
    fig.add_trace(
        go.Scatter(
            x=proj_x_num,
            y=proj_prices,
            mode="lines+markers",
            line=dict(width=2.5, dash="dot", color="#34D399"),
            marker=dict(size=7, color="#34D399"),
            name=f"Next {horizon} Steps Projection",
        )
    )

    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="rgba(255,255,255,0.25)")
    fig.update_layout(
        xaxis=dict(title="Horizon Step", tickmode="array", tickvals=tick_vals, ticktext=tick_text),
        yaxis_title="Price",
        hovermode="x unified",
        template="plotly_dark",
        height=450,
    )
    st.plotly_chart(fig, width="stretch")

    step_labels = [f"+{step}" for step in range(1, len(proj_prices))]
    pct_moves = [((p / out["latest_close"]) - 1.0) * 100.0 for p in proj_prices[1:]]
    forecast_df = pd.DataFrame(
        {
            "Step": step_labels,
            "Projected_Price": [round(p, 4) for p in proj_prices[1:]],
            "Cum_Return_%": [round(r, 2) for r in pct_moves],
            "Lower_1Sigma": [round(p, 4) for p in b1_lo[1:]],
            "Upper_1Sigma": [round(p, 4) for p in b1_hi[1:]],
        }
    )

    col_tbl, col_meta = st.columns([1.35, 1.0])
    with col_tbl:
        st.markdown("**Multi-Step Forecast Schedule**")
        st.dataframe(forecast_df, width="stretch", hide_index=True)

        csv_buf = io.StringIO()
        forecast_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="Export Forecast CSV",
            data=csv_buf.getvalue(),
            file_name=f"{out['ticker']}_{out['interval']}_{out['arch']}_forecast.csv",
            mime="text/csv",
        )

    with col_meta:
        st.markdown("**Engine & Split Metadata**")
        st.write(f"**Backbone:** `{out['arch']}` | **Device:** `{out['device'].upper()}`")
        st.write(f"**Samples (Train / Val / Holdout):** `{out['train_samples']}` / `{out['val_samples']}` / `{out['test_samples']}`")
        st.write(f"**1-Step Holdout MAE:** `{out['mae_1step']:.2f}` | **Threshold:** `{threshold:.2f}`")
        st.write(f"**Engineered Features ({out['num_features']}):** `{', '.join(out['feature_cols'])}`")

with tab2:
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Training vs. Validation Loss Curve**")
        ep_axis = list(range(1, len(out["train_curve"]) + 1))
        loss_fig = go.Figure()
        loss_fig.add_trace(go.Scatter(x=ep_axis, y=out["train_curve"], mode="lines", name="Train Loss"))
        loss_fig.add_trace(go.Scatter(x=ep_axis, y=out["val_curve"], mode="lines", name="Validation Loss"))
        loss_fig.update_layout(
            xaxis_title="Epoch",
            yaxis_title="Combined Loss",
            template="plotly_dark",
            height=340,
        )
        st.plotly_chart(loss_fig, width="stretch")

    with col_r:
        st.markdown("**1-Step Holdout Price Error Distribution**")
        err_fig = go.Figure()
        err_fig.add_trace(go.Histogram(x=out["step1_errors"], nbinsx=20, name="Pred - Actual"))
        err_fig.update_layout(
            xaxis_title="Price Error (Predicted - Actual)",
            yaxis_title="Count",
            template="plotly_dark",
            height=340,
        )
        st.plotly_chart(err_fig, width="stretch")

with tab3:
    st.markdown("**Multi-Ticker Quick Scanner**")
    watchlist_raw = st.text_input(
        "Watchlist Symbols (comma-separated)",
        value=f"{out['ticker']}, AAPL, MSFT, TSLA, RELIANCE.NS, BTC-USD",
    )
    if st.button("Scan Watchlist"):
        symbols = [s.strip().upper() for s in watchlist_raw.split(",") if s.strip()]
        rows = []
        with st.spinner("Scanning watchlist symbols..."):
            for sym in symbols[:8]:
                try:
                    res = run_pystock_pipeline(
                        ticker=sym,
                        interval=interval,
                        period=period,
                        start=start,
                        seq_len=seq_len,
                        horizon=horizon,
                        epochs=min(epochs, 40),
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        arch=arch,
                        lr=lr,
                        threshold=threshold,
                    )
                    p_up = res["latest_prob_up"]
                    sig = "BULLISH" if p_up >= threshold else ("BEARISH" if (1.0 - p_up) >= threshold else "NEUTRAL")
                    h_ret = ((res["proj_prices"][-1] / res["latest_close"]) - 1.0) * 100.0
                    rows.append(
                        {
                            "Ticker": sym,
                            "Last_Close": round(res["latest_close"], 2),
                            "Signal": sig,
                            "Prob_Up_%": round(p_up * 100.0, 1),
                            f"Proj_{horizon}Step_%": round(h_ret, 2),
                            "Win_Rate_%": round(res["win_rate"], 1),
                            "Holdout_RMSE": round(res["rmse_1step"], 2),
                        }
                    )
                except Exception as e:
                    rows.append({"Ticker": sym, "Signal": f"Error: {e}"})
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

if auto_refresh:
    time.sleep(60)
    st.rerun()
