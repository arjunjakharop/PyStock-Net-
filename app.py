import html
import io
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset
import yfinance as yf


def configure_streamlit_page() -> None:
    st.set_page_config(
        page_title="PyStockNet | Market Research",
        layout="centered",
        initial_sidebar_state="auto",
    )
    st.markdown(
        """
        <style>
        .signal-hero {
            background: linear-gradient(115deg, #111827 0%, #2447B8 54%, #087F8C 100%);
            border-radius: 22px;
            color: #F8FAFC;
            margin: 0.75rem 0 1rem;
            padding: clamp(1.25rem, 4vw, 2.25rem);
            box-shadow: 0 14px 34px rgba(30, 58, 138, 0.18);
        }
        .signal-hero-row {
            align-items: flex-end;
            display: flex;
            flex-wrap: wrap;
            gap: 1.25rem;
            justify-content: space-between;
        }
        .signal-hero-kicker {
            color: rgba(248, 250, 252, 0.78);
            font-size: 0.78rem;
            font-weight: 650;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }
        .signal-hero-title {
            color: #FFFFFF;
            font-size: clamp(1.8rem, 5vw, 2.8rem);
            font-weight: 750;
            line-height: 1.08;
            margin: 0.45rem 0;
        }
        .signal-hero-symbol {
            color: rgba(248, 250, 252, 0.88);
            font-size: 1rem;
            font-weight: 550;
        }
        .signal-hero-score {
            color: #FFFFFF;
            font-size: clamp(1.15rem, 3vw, 1.5rem);
            font-weight: 700;
        }
        .signal-hero-note {
            color: rgba(248, 250, 252, 0.78);
            font-size: 0.82rem;
            margin-top: 1rem;
            max-width: 46rem;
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
    refresh_id: int = 0,
    end: str | None = None,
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
    elif end is not None:
        kwargs["start"] = start or "2019-01-01"
        kwargs["end"] = end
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
            out[col_name] = s.reindex(out.index).ffill()
        else:
            out[col_name] = out["Close"]

    out = out.dropna()
    if len(out) < 70:
        raise ValueError(f"Insufficient aligned rows for '{symbol}' ({len(out)} rows).")
    return out


@st.cache_data(ttl=300, show_spinner=False, max_entries=64)
def search_instruments(query: str) -> list[dict[str, str]]:
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    search = yf.Search(
        cleaned_query,
        max_results=10,
        news_count=0,
        lists_count=0,
        include_cb=False,
        enable_fuzzy_query=True,
        raise_errors=True,
    )
    results = []
    for quote in search.quotes or []:
        if quote.get("quoteType") != "EQUITY" or not quote.get("symbol"):
            continue
        symbol = str(quote["symbol"])
        results.append(
            {
                "symbol": symbol,
                "name": str(quote.get("shortname") or quote.get("longname") or symbol),
                "exchange": str(quote.get("exchangeDisp") or quote.get("exchange") or "Market"),
            }
        )
    return results


@st.cache_data(ttl=60, show_spinner=False, max_entries=128)
def load_latest_quote(ticker: str, interval: str) -> dict[str, float | str | None]:
    symbol = ticker.strip().upper()
    period = "5d" if interval == "1d" else "1d"
    quote_frame = _fetch_series(
        symbol,
        {"interval": interval, "period": period, "auto_adjust": True, "progress": False},
    )
    if quote_frame.empty or "Close" not in quote_frame.columns:
        raise ValueError(f"No recent quote returned for '{symbol}'.")

    closes = pd.to_numeric(quote_frame["Close"], errors="coerce").dropna()
    if closes.empty:
        raise ValueError(f"No valid recent price returned for '{symbol}'.")

    latest = float(closes.iloc[-1])
    previous = float(closes.iloc[-2]) if len(closes) > 1 else None
    change_pct = ((latest / previous) - 1.0) * 100.0 if previous else None
    return {
        "price": latest,
        "change_pct": change_pct,
        "bar_time": quote_frame.index[-1].strftime(
            "%Y-%m-%d" if interval == "1d" else "%Y-%m-%d %H:%M"
        ),
    }


@st.fragment(run_every="60s")
def render_live_quote(ticker: str, interval: str) -> None:
    try:
        quote = load_latest_quote(ticker, interval)
    except Exception as exc:
        st.warning(f"Latest quote unavailable: {exc}")
        return

    delta = f"{quote['change_pct']:+.2f}%" if quote["change_pct"] is not None else None
    st.metric("Latest provider quote", f"{quote['price']:.2f}", delta)
    st.caption(
        f"Last available bar: {quote['bar_time']} · refreshes every minute while open. "
        "Yahoo Finance data may be delayed; this is not an exchange-guaranteed live feed."
    )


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
    epochs_without_improvement = 0
    patience = 12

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
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break
        else:
            val_curve.append(tr_loss)

    if has_val:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, train_curve, val_curve


def _fit_temperature_scale(logits: np.ndarray, labels: np.ndarray) -> float:
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(logits) != len(labels) or len(logits) < 10:
        raise ValueError("Temperature calibration requires at least 10 aligned samples.")
    if not np.isfinite(logits).all() or not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("Temperature calibration inputs must be finite binary observations.")
    if np.unique(labels).size < 2:
        raise ValueError("Temperature calibration requires both direction classes.")

    candidates = np.geomspace(0.25, 4.0, 161)
    clipped_logits = np.clip(logits, -30.0, 30.0)
    losses = []
    for candidate in candidates:
        scaled_logits = clipped_logits / candidate
        losses.append(
            float(np.mean(np.logaddexp(0.0, scaled_logits) - labels * scaled_logits))
        )
    return float(candidates[int(np.argmin(losses))])


@st.cache_data(ttl=300, show_spinner=False, max_entries=64)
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
    refresh_id: int = 0,
    end: str | None = None,
) -> dict:
    # This argument participates in Streamlit's cache key for explicit reruns.
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_market_frame(
        ticker=ticker,
        context_tickers=("QQQ", "^VIX"),
        start=start,
        period=period,
        interval=interval,
        refresh_id=refresh_id,
        end=end,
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
    train_boundary = int(n_total * 0.60)
    val_boundary = int(n_total * 0.72)
    calibration_boundary = int(n_total * 0.86)
    purge = horizon
    train_end = train_boundary - purge
    val_start = train_boundary
    val_end = val_boundary - purge
    calibration_start = val_boundary
    calibration_end = calibration_boundary - purge
    test_start = calibration_boundary

    if (
        train_end < 30
        or val_end - val_start < 5
        or calibration_end - calibration_start < 10
        or n_total - test_start < 10
    ):
        raise ValueError(
            "Not enough forecast windows for separate training, tuning, calibration, and test periods "
            "after leaving horizon-sized gaps between them. Use a shorter forecast horizon or a longer history."
        )

    x_tr_raw = x_all[:train_end]
    x_va_raw = x_all[val_start:val_end]
    x_cal_raw = x_all[calibration_start:calibration_end]
    x_te_raw = x_all[test_start:]
    y_ret_tr = y_ret_all[:train_end]
    y_ret_va = y_ret_all[val_start:val_end]
    y_ret_cal = y_ret_all[calibration_start:calibration_end]
    y_ret_te = y_ret_all[test_start:]
    y_dir_tr = y_dir_all[:train_end]
    y_dir_va = y_dir_all[val_start:val_end]
    y_dir_cal = y_dir_all[calibration_start:calibration_end]
    base_te = base_prices_all[test_start:]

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
    x_cal = transform_3d(x_cal_raw)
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
        test_dir_logits = te_dir_logit.cpu().numpy()

        cal_x = torch.from_numpy(x_cal).to(device)
        cal_ret_pred, cal_dir_logit = model(cal_x)
        calibration_logits = cal_dir_logit.cpu().numpy()

        latest_window = transform_3d(raw_x[-seq_len:][None, :, :])
        lat_ret_pred, lat_dir_logit = model(torch.from_numpy(latest_window).to(device))
        latest_ret_pred = lat_ret_pred.cpu().numpy()[0]
        latest_dir_logit = float(lat_dir_logit.cpu().numpy()[0])

    calibration_applied = np.unique(y_dir_cal).size == 2
    temperature_scale = (
        _fit_temperature_scale(calibration_logits, y_dir_cal)
        if calibration_applied
        else 1.0
    )

    def sigmoid(values: np.ndarray | float) -> np.ndarray | float:
        clipped = np.clip(values, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    test_dir_probs = sigmoid(test_dir_logits / temperature_scale)
    latest_prob_up = float(sigmoid(latest_dir_logit / temperature_scale))

    step1_pred_price = base_te * np.exp(np.clip(test_ret_pred[:, 0], -0.25, 0.25))
    step1_actual_price = base_te * np.exp(y_ret_te[:, 0])
    step1_errors = step1_pred_price - step1_actual_price

    rmse_1step = float(np.sqrt(np.mean(step1_errors ** 2)))
    mae_1step = float(np.mean(np.abs(step1_errors)))
    baseline_rmse = float(np.sqrt(np.mean((base_te - step1_actual_price) ** 2)))
    rmse_skill_pct = ((baseline_rmse - rmse_1step) / max(baseline_rmse, 1e-8)) * 100.0

    actual_up = (y_ret_te[:, 0] > 0.0).astype(bool)
    predicted_up = test_dir_probs >= 0.5
    direction_accuracy = float(np.mean(predicted_up == actual_up) * 100.0)
    majority_up = bool(np.mean(y_dir_tr) >= 0.5)
    direction_baseline_accuracy = float(np.mean(majority_up == actual_up) * 100.0)
    direction_brier = float(np.mean((test_dir_probs - actual_up.astype(np.float32)) ** 2))

    latest_close = float(df["Close"].iloc[-1])
    calibration_residuals = y_ret_cal[:, 0] - cal_ret_pred.cpu().numpy()[:, 0]
    ret_std_1step = float(np.std(calibration_residuals, ddof=1))
    ret_std_1step = float(np.clip(ret_std_1step, 1e-4, 0.25))
    test_residuals = y_ret_te[:, 0] - test_ret_pred[:, 0]
    interval_1s_coverage = float(np.mean(np.abs(test_residuals) <= ret_std_1step) * 100.0)
    interval_2s_coverage = float(np.mean(np.abs(test_residuals) <= 2.0 * ret_std_1step) * 100.0)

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
        "latest_bar_time": df.index[-1].strftime(
            "%Y-%m-%d" if interval == "1d" else "%Y-%m-%d %H:%M"
        ),
        "model_run_time": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "epochs_trained": len(train_curve),
        "latest_prob_up": float(np.clip(latest_prob_up, 0.0, 1.0)),
        "temperature_scale": temperature_scale,
        "calibration_applied": calibration_applied,
        "calibration_samples": int(len(x_cal)),
        "direction_accuracy": direction_accuracy,
        "direction_baseline_accuracy": direction_baseline_accuracy,
        "direction_brier": direction_brier,
        "rmse_1step": rmse_1step,
        "mae_1step": mae_1step,
        "baseline_rmse": baseline_rmse,
        "rmse_skill_pct": rmse_skill_pct,
        "interval_1s_coverage": interval_1s_coverage,
        "interval_2s_coverage": interval_2s_coverage,
        "recent_closes": df["Close"].tail(45).astype(float).tolist(),
        "proj_prices": proj_prices,
        "band_1s_hi": band_1s_hi,
        "band_1s_lo": band_1s_lo,
        "band_2s_hi": band_2s_hi,
        "band_2s_lo": band_2s_lo,
        "step1_errors": step1_errors.tolist(),
        "train_curve": train_curve,
        "val_curve": val_curve,
        "train_samples": int(len(x_tr)),
        "val_samples": int(len(x_va)),
        "test_samples": int(len(x_te)),
        "num_features": int(n_features),
        "feature_cols": feature_cols,
        "device": str(device),
    }




def render_streamlit_app() -> None:
    st.title("PyStockNet")
    st.caption(
        "Market research and forecast scenarios. Temperature scaling is fit on a separate window when possible; this is not a trading instruction."
    )

    with st.sidebar:
        st.header("Analysis setup")
        if "ticker" not in st.session_state:
            st.session_state["ticker"] = "NVDA"
        if "instrument_search_results" not in st.session_state:
            st.session_state["instrument_search_results"] = []

        st.caption("Search listings covered by Yahoo Finance; exchange and symbol coverage is not exhaustive.")
        search_query = st.text_input(
            "Find a company or ticker",
            key="instrument_search_query",
            placeholder="Company name or symbol",
        )
        if st.button("Search listings", width="stretch"):
            st.session_state["instrument_search_results"] = []
            if not search_query.strip():
                st.warning("Enter a company name or ticker to search.")
            else:
                try:
                    st.session_state["instrument_search_results"] = search_instruments(search_query)
                    if not st.session_state["instrument_search_results"]:
                        st.info("No matching equity listings found.")
                except Exception as exc:
                    st.error(f"Could not search Yahoo Finance listings: {exc}")

        search_results = st.session_state["instrument_search_results"]
        if search_results:
            selected_result = st.selectbox(
                "Matching listings",
                options=range(len(search_results)),
                format_func=lambda index: (
                    f"{search_results[index]['symbol']} · {search_results[index]['name']} "
                    f"({search_results[index]['exchange']})"
                ),
            )
            if st.button("Use & analyze selected ticker", width="stretch"):
                st.session_state["ticker"] = search_results[selected_result]["symbol"]
                st.session_state["pystock_run_revision"] = (
                    st.session_state.get("pystock_run_revision", 0) + 1
                )
                st.rerun()

        with st.form("analysis_settings"):
            ticker = (
                st.text_input(
                    "Ticker symbol",
                    key="ticker",
                    help="Examples: NVDA, AAPL, RELIANCE.NS, BTC-USD, ^NSEI",
                )
                .strip()
                .upper()
                or "NVDA"
            )
            mode = st.selectbox("Timeframe", ["Daily · 1 day", "Intraday · 5 minutes"])
            arch = st.selectbox("Model architecture", ["BiLSTM+Attn", "LSTM+Attn", "GRU"])
            seq_len = st.slider("Lookback bars", min_value=15, max_value=60, value=30, step=5)
            horizon = st.slider("Forecast bars", min_value=1, max_value=10, value=5)

            with st.expander("Training details"):
                hidden_size = st.selectbox("Hidden dimension", [32, 64, 96, 128], index=1)
                num_layers = st.selectbox("Recurrent layers", [1, 2, 3], index=1)
                epochs = st.slider("Training epochs", min_value=20, max_value=150, value=60, step=5)
                lr = st.select_slider("Learning rate", options=[2e-3, 1e-3, 5e-4, 2.5e-4], value=1e-3)

            run_btn = st.form_submit_button("Refresh data & run forecast", type="primary", width="stretch")

        threshold = st.slider(
            "Signal threshold",
            min_value=0.51,
            max_value=0.75,
            value=0.60,
            step=0.01,
            help="Higher thresholds show fewer directional calls. Calibration uses a separate window when both direction classes are present; scores are not trading instructions.",
        )

    if mode == "Daily · 1 day":
        interval, period, start = "1d", None, "2019-01-01"
    else:
        interval, period, start = "5m", "5d", None

    config_key = (
        "purged-holdout-v2",
        ticker,
        interval,
        period,
        start,
        seq_len,
        horizon,
        epochs,
        hidden_size,
        num_layers,
        arch,
        lr,
    )
    if run_btn:
        st.session_state["pystock_run_revision"] = st.session_state.get("pystock_run_revision", 0) + 1
    run_revision = st.session_state.get("pystock_run_revision", 0)

    if "pystock_out" not in st.session_state or st.session_state.get("pystock_key") != config_key or run_btn:
        try:
            with st.spinner(f"Preparing {ticker} market data and training the model..."):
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
                    refresh_id=run_revision,
                )
                st.session_state["pystock_key"] = config_key
        except Exception as exc:
            st.error(f"Could not run analysis for '{ticker}': {exc}")
            st.stop()

    out = st.session_state["pystock_out"]
    prob_up = out["latest_prob_up"]
    prob_down = 1.0 - prob_up
    direction_accuracy = out["direction_accuracy"]
    score_label = "Up probability" if out["calibration_applied"] else "Up score (uncalibrated)"
    calibration_detail = (
        f"Temperature {out['temperature_scale']:.2f} fit on {out['calibration_samples']} separate calibration windows."
        if out["calibration_applied"]
        else f"Temperature scaling was not fit because the calibration window did not contain both direction classes ({out['calibration_samples']} samples)."
    )

    if prob_up >= threshold:
        signal_label = "Model leans up"
    elif prob_down >= threshold:
        signal_label = "Model leans down"
    else:
        signal_label = "No clear edge"

    st.markdown(
        f"""
        <section class="signal-hero">
            <div class="signal-hero-row">
                <div>
                    <div class="signal-hero-kicker">Directional scenario · {html.escape(score_label)}</div>
                    <div class="signal-hero-title">{html.escape(signal_label)}</div>
                    <div class="signal-hero-symbol">
                        {html.escape(out['ticker'])} · {html.escape(out['interval'])} ·
                        model data through {html.escape(out['latest_bar_time'])}
                    </div>
                </div>
                <div class="signal-hero-score">{html.escape(score_label)} {prob_up:.1%}</div>
            </div>
            <div class="signal-hero-note">
                Model run {html.escape(out['model_run_time'])}. Historical results are not a promise of future performance.
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    render_live_quote(out["ticker"], out["interval"])
    st.caption("The quote updates separately; refresh data and run the model in the sidebar to update the forecast.")

    price_col, accuracy_col, error_col = st.columns(3, wrap=True)
    price_col.metric("Model snapshot close", f"{out['latest_close']:.2f}")
    accuracy_col.metric(
        "Holdout direction accuracy",
        f"{direction_accuracy:.1f}%" if direction_accuracy is not None else "—",
        f"train-majority baseline {out['direction_baseline_accuracy']:.1f}%",
    )
    error_col.metric(
        "1-bar holdout RMSE",
        f"{out['rmse_1step']:.2f}",
        f"naive baseline {out['baseline_rmse']:.2f}",
    )

    st.caption(
        f"{calibration_detail} Holdout results describe this historical split only; "
        "the Brier score and baselines are available in Diagnostics."
    )

    tab1, tab2, tab3 = st.tabs(["Forecast", "Diagnostics", "Watchlist"])

    with tab1:
        st.subheader("Forecast scenarios")
        st.caption(
            "One-step band coverage is measured on the untouched test window. "
            "Multi-step bands use a square-root-of-time assumption and are not calibrated confidence intervals."
        )

        recent_closes = out["recent_closes"]
        proj_prices = out["proj_prices"]
        b1_hi, b1_lo = out["band_1s_hi"], out["band_1s_lo"]
        b2_hi, b2_lo = out["band_2s_hi"], out["band_2s_lo"]

        n_hist = len(recent_closes)
        hist_x_num = list(range(-(n_hist - 1), 1))            # [-44, ..., 0]
        proj_x_num = list(range(0, len(proj_prices)))        # [0, +1, ..., +H]

        tick_vals = hist_x_num[::5] + ([0] if 0 not in hist_x_num[::5] else []) + proj_x_num[1:]
        tick_vals = sorted(set(tick_vals))
        tick_text = [("Latest" if v == 0 else f"{v:+d}") for v in tick_vals]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=proj_x_num + proj_x_num[::-1],
                y=b2_hi + b2_lo[::-1],
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.08)",
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                name="Wider heuristic range",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=proj_x_num + proj_x_num[::-1],
                y=b1_hi + b1_lo[::-1],
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.16)",
                line=dict(color="rgba(0,0,0,0)"),
                hoverinfo="skip",
                name="Narrower heuristic range",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=hist_x_num,
                y=recent_closes,
                mode="lines",
                line=dict(width=2.5, color="#475569"),
                name="Historical close",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=proj_x_num,
                y=proj_prices,
                mode="lines+markers",
                line=dict(width=2.5, dash="dot", color="#2563EB"),
                marker=dict(size=7, color="#2563EB"),
                name="Model scenario",
            )
        )

        fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#94A3B8")
        fig.update_layout(
            xaxis=dict(title="Bars from latest close", tickmode="array", tickvals=tick_vals, ticktext=tick_text),
            yaxis_title="Price",
            hovermode="x unified",
            template="plotly_white",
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
                "Heuristic_Lower": [round(p, 4) for p in b1_lo[1:]],
                "Heuristic_Upper": [round(p, 4) for p in b1_hi[1:]],
            }
        )

        st.dataframe(forecast_df, width="stretch", hide_index=True)
        csv_buf = io.StringIO()
        forecast_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="Export forecast CSV",
            data=csv_buf.getvalue(),
            file_name=f"{out['ticker']}_{out['interval']}_{out['arch']}_forecast.csv",
            mime="text/csv",
        )
        with st.expander("Model and data details"):
            st.write(f"**Architecture:** `{out['arch']}` · **Compute device:** `{out['device'].upper()}`")
            st.write(
                f"**Samples (train / validation / holdout):** "
                f"`{out['train_samples']}` / `{out['val_samples']}` / `{out['test_samples']}`"
            )
            st.write(
                f"**Holdout MAE:** `{out['mae_1step']:.2f}` · "
                f"**Signal threshold:** `{threshold:.2f}` · **Features:** `{out['num_features']}`"
            )
            st.write(f"**Epochs completed:** `{out['epochs_trained']}`")
            st.caption(", ".join(out["feature_cols"]))

    with tab2:
        brier_col, skill_col, sample_col = st.columns(3, wrap=True)
        brier_col.metric("Holdout Brier score", f"{out['direction_brier']:.3f}", "lower is better")
        skill_col.metric("RMSE skill vs. naive", f"{out['rmse_skill_pct']:+.1f}%")
        sample_col.metric("Holdout windows", f"{out['test_samples']:,}")
        st.caption(
            "This is one horizon-purged historical split, not a multi-period walk-forward simulation. "
            "The Brier score is not a calibration guarantee."
        )

        col_l, col_r = st.columns(2, wrap=True)
        with col_l:
            st.markdown("**Training and validation loss**")
            ep_axis = list(range(1, len(out["train_curve"]) + 1))
            loss_fig = go.Figure()
            loss_fig.add_trace(
                go.Scatter(
                    x=ep_axis,
                    y=out["train_curve"],
                    mode="lines",
                    line=dict(color="#2563EB"),
                    name="Train loss",
                )
            )
            loss_fig.add_trace(
                go.Scatter(
                    x=ep_axis,
                    y=out["val_curve"],
                    mode="lines",
                    line=dict(color="#64748B"),
                    name="Validation loss",
                )
            )
            loss_fig.update_layout(
                xaxis_title="Epoch",
                yaxis_title="Combined Loss",
                template="plotly_white",
                height=340,
            )
            st.plotly_chart(loss_fig, width="stretch")

        with col_r:
            st.markdown("**One-bar holdout price errors**")
            err_fig = go.Figure()
            err_fig.add_trace(
                go.Histogram(
                    x=out["step1_errors"],
                    nbinsx=20,
                    marker_color="#2563EB",
                    name="Predicted - actual",
                )
            )
            err_fig.update_layout(
                xaxis_title="Price Error (Predicted - Actual)",
                yaxis_title="Count",
                template="plotly_white",
                height=340,
            )
            st.plotly_chart(err_fig, width="stretch")

    with tab3:
        st.subheader("Watchlist scanner")
        st.caption("Up to six symbols per scan. Each uncached symbol needs its own model run.")
        watchlist_raw = st.text_input(
            "Watchlist Symbols (comma-separated)",
            value=f"{out['ticker']}, AAPL, MSFT, TSLA, RELIANCE.NS, BTC-USD",
        )
        if st.button("Scan watchlist", type="primary"):
            symbols = [s.strip().upper() for s in watchlist_raw.split(",") if s.strip()]
            rows = []
            with st.spinner("Scanning watchlist symbols..."):
                for sym in symbols[:6]:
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
                            refresh_id=0,
                        )
                        p_up = res["latest_prob_up"]
                        sig = (
                            "Leans up"
                            if p_up >= threshold
                            else ("Leans down" if (1.0 - p_up) >= threshold else "No clear edge")
                        )
                        h_ret = ((res["proj_prices"][-1] / res["latest_close"]) - 1.0) * 100.0
                        rows.append(
                            {
                                "Ticker": sym,
                                "Last_Close": round(res["latest_close"], 2),
                                "Signal": sig,
                                "Up_Score_%": round(p_up * 100.0, 1),
                                "Calibration": (
                                    "Separate window"
                                    if res["calibration_applied"]
                                    else "Not fit"
                                ),
                                f"Proj_{horizon}Step_%": round(h_ret, 2),
                                "Holdout_Direction_Accuracy_%": (
                                    round(res["direction_accuracy"], 1)
                                ),
                                "Holdout_RMSE": round(res["rmse_1step"], 2),
                            }
                        )
                    except Exception as e:
                        rows.append({"Ticker": sym, "Signal": f"Error: {e}"})
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


if __name__ == '__main__':
    configure_streamlit_page()
    render_streamlit_app()
