"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  BookMarked,
  Briefcase,
  Check,
  Clock3,
  Copy,
  LogOut,
  Plus,
  RefreshCw,
  Share2,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { createSupabaseBrowserClient } from "@/lib/supabase/client";

type Forecast = {
  ticker: string;
  interval: string;
  latest_close: number;
  latest_bar_time: string;
  model_run_time: string;
  latest_prob_up: number;
  temperature_scale: number;
  calibration_applied: boolean;
  calibration_samples: number;
  direction_accuracy: number;
  direction_baseline_accuracy: number;
  direction_brier: number;
  rmse_1step: number;
  baseline_rmse: number;
  interval_1s_coverage: number;
  interval_2s_coverage: number;
  test_samples: number;
  proj_prices: number[];
  band_1s_hi: number[];
  band_1s_lo: number[];
  feature_cols: string[];
  device: string;
};
type ForecastRow = { id: string; ticker: string; result: Forecast; as_of_date: string | null; created_at: string };
type PaperTrade = { id: string; ticker: string; side: "buy" | "sell"; quantity: number; reference_price: number; execution_price: number; estimated_fee: number; fee_bps: number; slippage_bps: number; created_at: string };
type Quote = { price: number; change_pct: number | null; bar_time: string };
type NewsItem = { title?: string; publisher?: string; published_at?: string; url?: string };

const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function formatPrice(value: number) {
  return value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

export default function ResearchWorkspace({ email }: { email: string }) {
  const supabase = useMemo(() => createSupabaseBrowserClient(), []);
  const searchParams = useSearchParams();
  const [userId, setUserId] = useState("");
  const [ticker, setTicker] = useState((searchParams.get("ticker") || "NVDA").toUpperCase());
  const [watchlist, setWatchlist] = useState<string[]>([]);
  const [history, setHistory] = useState<ForecastRow[]>([]);
  const [trades, setTrades] = useState<PaperTrade[]>([]);
  const [quote, setQuote] = useState<Quote | null>(null);
  const [news, setNews] = useState<NewsItem[]>([]);
  const [forecast, setForecast] = useState<Forecast | null>(null);
  const [replayDate, setReplayDate] = useState("");
  const [quantity, setQuantity] = useState("1");
  const [feeBps, setFeeBps] = useState("5");
  const [slippageBps, setSlippageBps] = useState("5");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [dataReady, setDataReady] = useState(false);

  useEffect(() => {
    let active = true;
    async function loadWorkspace() {
      if (!supabase) {
        setStatus("Supabase is not configured. Add the public URL/key and migration before using saved workspace features.");
        setDataReady(true);
        return;
      }
      const { data: { user }, error: sessionError } = await supabase.auth.getUser();
      if (sessionError || !user) {
        setStatus("Your session expired. Sign in again to continue.");
        setDataReady(true);
        return;
      }
      if (!active) return;
      setUserId(user.id);
      const [watchlistResult, historyResult, tradesResult] = await Promise.all([
        supabase.from("watchlists").select("symbols").eq("user_id", user.id).maybeSingle(),
        supabase.from("forecast_runs").select("id,ticker,result,as_of_date,created_at").eq("user_id", user.id).order("created_at", { ascending: false }).limit(12),
        supabase.from("paper_trades").select("id,ticker,side,quantity,reference_price,execution_price,estimated_fee,fee_bps,slippage_bps,created_at").eq("user_id", user.id).order("created_at", { ascending: false }).limit(100),
      ]);
      if (!active) return;
      if (watchlistResult.error) setStatus(`Watchlist unavailable: ${watchlistResult.error.message}`);
      else setWatchlist(watchlistResult.data?.symbols || []);
      if (historyResult.error) setStatus(`Forecast history unavailable: ${historyResult.error.message}`);
      else setHistory((historyResult.data || []) as ForecastRow[]);
      if (tradesResult.error) setStatus(`Paper portfolio unavailable: ${tradesResult.error.message}`);
      else setTrades((tradesResult.data || []) as PaperTrade[]);
      setDataReady(true);
    }
    void loadWorkspace();
    return () => { active = false; };
  }, [supabase]);

  useEffect(() => {
    let active = true;
    let refreshTimer: number | undefined;
    async function loadContext() {
      const symbol = ticker.trim().toUpperCase();
      if (!symbol) return;
      const [quoteResponse, newsResponse] = await Promise.all([
        fetch(`${apiUrl}/api/quotes/${encodeURIComponent(symbol)}`),
        fetch(`${apiUrl}/api/news?query=${encodeURIComponent(symbol)}`),
      ]);
      if (active && quoteResponse.ok) setQuote(await quoteResponse.json());
      else if (active) setQuote(null);
      if (active && newsResponse.ok) {
        const data = await newsResponse.json();
        setNews(data.items || []);
      } else if (active) setNews([]);
    }
    setQuote(null);
    setNews([]);
    const debounceTimer = window.setTimeout(() => {
      void loadContext().catch(() => { if (active) setStatus("Provider market context is temporarily unavailable."); });
      refreshTimer = window.setInterval(() => {
        void loadContext().catch(() => { if (active) setStatus("Provider market context is temporarily unavailable."); });
      }, 60_000);
    }, 350);
    return () => {
      active = false;
      window.clearTimeout(debounceTimer);
      if (refreshTimer) window.clearInterval(refreshTimer);
    };
  }, [ticker]);

  async function saveWatchlist(nextSymbols: string[]) {
    if (!supabase || !userId) {
      setStatus("Workspace storage is not configured.");
      return;
    }
    const { error } = await supabase.from("watchlists").upsert(
      { user_id: userId, symbols: nextSymbols, updated_at: new Date().toISOString() },
      { onConflict: "user_id" },
    );
    if (error) setStatus(`Could not save watchlist: ${error.message}`);
    else {
      setWatchlist(nextSymbols);
      setStatus("Watchlist saved.");
    }
  }

  async function runForecast(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!supabase) { setStatus("Supabase is not configured; forecasting requires a verified account."); return; }
    const { data: { session } } = await supabase.auth.getSession();
    if (!session) { setStatus("Sign in again before running a forecast."); return; }
    setBusy(true);
    setStatus(replayDate ? "Running a historical replay using data available before the selected date…" : "Training and evaluating on separated time windows…");
    setForecast(null);
    try {
      const response = await fetch(`${apiUrl}/api/forecasts`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${session.access_token}` },
        body: JSON.stringify({ ticker: ticker.trim().toUpperCase(), interval: "1d", horizon: 5, seq_len: 30, epochs: 60, as_of_date: replayDate || null }),
      });
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || "Forecast request was rejected.");
      }
      const { job_id: jobId } = await response.json();
      const started = Date.now();
      while (Date.now() - started < 240_000) {
        await wait(1500);
        const poll = await fetch(`${apiUrl}/api/forecasts/${jobId}`, { headers: { Authorization: `Bearer ${session.access_token}` } });
        if (!poll.ok) throw new Error("Forecast status could not be retrieved.");
        const job = await poll.json();
        if (job.status === "failed") throw new Error(job.error || "Forecast could not be completed.");
        if (job.status === "completed") {
          const result = job.result as Forecast;
          setForecast(result);
          setTicker(result.ticker);
          const saved = await supabase.from("forecast_runs").insert({
            user_id: userId, ticker: result.ticker, result, as_of_date: replayDate || null,
          }).select("id,ticker,result,as_of_date,created_at").single();
          if (saved.error) setStatus(`Forecast complete, but history could not be saved: ${saved.error.message}`);
          else {
            setHistory((old) => [saved.data as ForecastRow, ...old].slice(0, 12));
            setStatus("Forecast complete. Review the holdout evidence and uncertainty below.");
          }
          return;
        }
      }
      throw new Error("This run exceeded the four-minute wait limit.");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Forecast could not be completed.");
    } finally {
      setBusy(false);
    }
  }

  async function recordPaperTrade(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!supabase || !userId) { setStatus("Workspace storage is not configured."); return; }
    if (!quote) { setStatus("A provider price is required to record a simulated trade."); return; }
    const formElement = event.currentTarget;
    const form = new FormData(event.currentTarget);
    const side = String(form.get("side")) as "buy" | "sell";
    const quantityValue = Number(quantity);
    const feeValue = Number(feeBps);
    const slippageValue = Number(slippageBps);
    if (!Number.isFinite(quantityValue) || quantityValue <= 0) { setStatus("Enter a quantity greater than zero."); return; }
    if (![feeValue, slippageValue].every((value) => Number.isFinite(value) && value >= 0 && value <= 500)) {
      setStatus("Fee and slippage assumptions must be between 0 and 500 basis points.");
      return;
    }
    const executionPrice = quote.price * (side === "buy" ? 1 + slippageValue / 10_000 : 1 - slippageValue / 10_000);
    const row = {
      user_id: userId,
      ticker: ticker.trim().toUpperCase(),
      side,
      quantity: quantityValue,
      reference_price: quote.price,
      execution_price: executionPrice,
      estimated_fee: quantityValue * executionPrice * feeValue / 10_000,
      fee_bps: feeValue,
      slippage_bps: slippageValue,
    };
    const { data, error } = await supabase.from("paper_trades").insert(row).select("id,ticker,side,quantity,reference_price,execution_price,estimated_fee,fee_bps,slippage_bps,created_at").single();
    if (error) setStatus(`Simulated trade was not saved: ${error.message}`);
    else {
      setTrades((old) => [data as PaperTrade, ...old].slice(0, 100));
      setStatus("Simulated trade recorded. No order was sent to a broker.");
      formElement.reset();
    }
  }

  async function shareResearch() {
    if (!forecast) return;
    const text = `${forecast.ticker} research snapshot: evaluation accuracy ${forecast.direction_accuracy.toFixed(1)}% vs ${forecast.direction_baseline_accuracy.toFixed(1)}% baseline; ±1σ test coverage ${forecast.interval_1s_coverage.toFixed(1)}%. Experimental research, not a trading signal.`;
    try {
      if (navigator.share) {
        await navigator.share({ title: `${forecast.ticker} · PyStockNet research`, text });
      } else {
        await navigator.clipboard.writeText(text);
        setStatus("Research summary copied to clipboard.");
      }
    } catch (error) {
      if (error instanceof Error && error.name !== "AbortError") {
        setStatus("This device could not share the research summary.");
      }
    }
  }

  async function signOut() {
    if (!supabase) {
      setStatus("The authentication client is unavailable.");
      return;
    }
    const { error } = await supabase.auth.signOut();
    if (error) {
      setStatus(`Could not sign out: ${error.message}`);
      return;
    }
    window.location.href = "/";
  }

  const positions = trades.reduce<Record<string, number>>((summary, trade) => {
    const symbol = trade.ticker.toUpperCase();
    summary[symbol] = (summary[symbol] || 0) + (trade.side === "buy" ? trade.quantity : -trade.quantity);
    return summary;
  }, {});

  if (!dataReady) return <main className="dashboard-loading"><span className="spinner" /><p>Opening your research workspace…</p></main>;

  return (
    <main className="dashboard-page">
      <header className="dashboard-topbar">
        <Link className="brand-lockup" href="/"><span className="brand-symbol">A</span><span className="brand-name">AXIOM <small>PY STOCKNET PRO</small></span></Link>
        <div className="dashboard-user"><span>{email}</span><button onClick={() => void signOut()} aria-label="Sign out"><LogOut size={17} /></button></div>
      </header>
      <section className="dashboard-intro">
        <div><div className="eyebrow muted-eyebrow">YOUR RESEARCH DESK</div><h1>Make a thesis.<br /><span>Interrogate the evidence.</span></h1><p>Quotes and context come from Yahoo Finance and may be delayed. Model forecasts are experimental, not guarantees.</p></div>
        <div className="account-chip"><span className="status-dot" /> FREE WORKSPACE <small>NO CHECKOUT ENABLED</small></div>
      </section>
      {status && <div className="workspace-status" role="status">{status}</div>}
      <div className="dashboard-grid">
        <section className="work-card forecast-card">
          <div className="card-heading"><div><div className="eyebrow muted-eyebrow">01 / RESEARCH</div><h2>Forecast lab</h2></div><Sparkles size={20} /></div>
          <form onSubmit={(event) => void runForecast(event)}>
            <label className="field-label">Ticker<input value={ticker} onChange={(event) => setTicker(event.target.value.toUpperCase())} maxLength={32} required /></label>
            <label className="field-label">Historical replay date <span className="optional-label">optional · output only, not scored afterward</span><input type="date" value={replayDate} onChange={(event) => setReplayDate(event.target.value)} max={new Date(Date.now() - 86400000).toISOString().slice(0, 10)} /></label>
            <button className="button button-primary full-button" disabled={busy}>{busy ? <><span className="spinner" /> Working through the evidence…</> : <>Run separated-window evaluation <ArrowRight size={16} /></>}</button>
          </form>
          {forecast ? (
            <div className="forecast-result">
              <div className="result-topline"><span>{forecast.ticker} · {replayDate ? `REPLAY THROUGH ${replayDate}` : forecast.latest_bar_time}</span><button className="icon-button" onClick={() => void shareResearch()} aria-label="Share research"><Share2 size={16} /></button></div>
              <div className="result-value">${formatPrice(forecast.latest_close)}<small>last available close</small></div>
              <p className="result-horizon">Illustrative next 5 sessions: ${formatPrice(forecast.proj_prices[forecast.proj_prices.length - 1])}<span> · model scenario, not a price target</span></p>
              <div className="metrics-grid">
                <Metric label="DIRECTION ACCURACY" value={`${forecast.direction_accuracy.toFixed(1)}%`} hint={`Baseline ${forecast.direction_baseline_accuracy.toFixed(1)}%`} />
                <Metric label="DIRECTION BRIER" value={forecast.direction_brier.toFixed(3)} hint="Lower is better" />
                <Metric label="±1σ TEST COVERAGE" value={`${forecast.interval_1s_coverage.toFixed(1)}%`} hint={`±2σ ${forecast.interval_2s_coverage.toFixed(1)}%`} />
                <Metric label="PRICE RMSE" value={formatPrice(forecast.rmse_1step)} hint={`Naive ${formatPrice(forecast.baseline_rmse)}`} />
              </div>
              <div className="calibration-note"><ShieldCheck size={16} /><span>{forecast.calibration_applied ? `Probability temperature ${forecast.temperature_scale.toFixed(2)} fit on ${forecast.calibration_samples} separate calibration windows.` : `Temperature scaling was not fit because the calibration window did not contain both direction classes (${forecast.calibration_samples} samples).`} Coverage is measured on the untouched test window; small samples remain uncertain.</span></div>
              <div className="price-bands"><span>Next-step interval (log-return model)</span><b>${formatPrice(forecast.band_1s_lo[1])} — ${formatPrice(forecast.band_1s_hi[1])}</b></div>
              <p className="result-disclaimer">One purged chronological split (n={forecast.test_samples}), not a multi-regime walk-forward test. Past scores are not a promise of future performance. Future bands use a square-root-of-time assumption. Model: {forecast.device} · {forecast.feature_cols.length} features.</p>
            </div>
          ) : <div className="forecast-empty"><div className="empty-icon"><ShieldCheck size={18} /></div><b>No forecast until you ask for one.</b><span>Each run uses one purged chronological split with separate tuning, calibration, and test windows—not a multi-regime walk-forward evaluation.</span></div>}
        </section>

        <section className="work-card watch-card">
          <div className="card-heading"><div><div className="eyebrow muted-eyebrow">02 / KEEP CLOSE</div><h2>Watchlist</h2></div><BookMarked size={20} /></div>
          <div className="watch-current"><div><b>{ticker || "—"}</b><span>{quote ? `Provider bar · ${quote.bar_time}` : "Quote not available"}</span></div><strong>{quote ? `$${formatPrice(quote.price)}` : "—"}</strong></div>
          <div className="watch-actions">
            <button className="button button-secondary" onClick={() => void saveWatchlist([...new Set([...watchlist, ticker.trim().toUpperCase()])])} disabled={!ticker.trim() || watchlist.includes(ticker.trim().toUpperCase())}><Plus size={15} /> Add current symbol</button>
            <button className="icon-button" onClick={() => window.location.reload()} aria-label="Refresh market context"><RefreshCw size={16} /></button>
          </div>
          <div className="watch-list">{watchlist.length ? watchlist.map((symbol) => <button key={symbol} onClick={() => setTicker(symbol)}>{symbol}<ArrowRight size={14} /></button>) : <p>Your saved symbols will appear here.</p>}</div>
          <div className="context-head"><span>MARKET CONTEXT</span><span>PROVIDER-SOURCED</span></div>
          <div className="dashboard-news">{news.slice(0, 3).map((item, index) => <a key={`${item.url}-${index}`} href={item.url || "#"} target="_blank" rel="noreferrer"><small>{item.publisher || "Yahoo Finance"}</small><b>{item.title || "Market update"}</b></a>)}</div>
        </section>

        <section className="work-card paper-card">
          <div className="card-heading"><div><div className="eyebrow muted-eyebrow">03 / PRACTICE, SAFELY</div><h2>Paper portfolio</h2></div><Briefcase size={20} /></div>
          <div className="simulation-banner"><ShieldCheck size={15} /> SIMULATION ONLY · NO BROKER CONNECTION</div>
          <form className="paper-form" onSubmit={(event) => void recordPaperTrade(event)}>
            <label className="field-label">Quantity<input type="number" min="0.0001" step="any" value={quantity} onChange={(event) => setQuantity(event.target.value)} required /></label>
            <label className="field-label">Side<select name="side"><option value="buy">Buy</option><option value="sell">Sell</option></select></label>
            <label className="field-label">Fee estimate (bps)<input type="number" min="0" max="500" value={feeBps} onChange={(event) => setFeeBps(event.target.value)} /></label>
            <label className="field-label">Slippage estimate (bps)<input type="number" min="0" max="500" value={slippageBps} onChange={(event) => setSlippageBps(event.target.value)} /></label>
            <button className="button button-secondary full-button" disabled={!quote}><Check size={15} /> Record simulated trade</button>
          </form>
          <div className="positions-title">NET SIMULATED QUANTITY</div>
          <div className="position-list">{Object.entries(positions).filter(([, amount]) => amount !== 0).slice(0, 5).map(([symbol, amount]) => <div key={symbol}><span>{symbol}</span><b>{amount > 0 ? "+" : ""}{amount}</b></div>)}</div>
          <div className="trade-history">{trades.slice(0, 4).map((trade) => <div key={trade.id}><span>{trade.side === "buy" ? <ArrowUpRight size={14} /> : <ArrowDownRight size={14} />}{trade.ticker} · {trade.quantity}</span><small>${formatPrice(trade.execution_price)} fill · ${formatPrice(trade.estimated_fee)} est. fee</small></div>)}</div>
          <p className="result-disclaimer">Fees and slippage are estimated and included in simulated fills. Net quantities only; cash and profit/loss are not calculated. No broker connection.</p>
        </section>

        <section className="work-card history-card">
          <div className="card-heading"><div><div className="eyebrow muted-eyebrow">04 / LEARN FROM THE RECORD</div><h2>Forecast history</h2></div><Clock3 size={20} /></div>
          {history.length ? <div className="history-list">{history.map((item) => <button key={item.id} onClick={() => { setTicker(item.ticker); setReplayDate(item.as_of_date || ""); setForecast(item.result); }}><span><b>{item.ticker}</b><small>{item.as_of_date ? `Replay · ${item.as_of_date}` : new Date(item.created_at).toLocaleString()}</small></span><span>{item.result.direction_accuracy.toFixed(1)}%<small>test accuracy</small></span><ArrowRight size={15} /></button>)}</div> : <div className="history-empty"><Copy size={18} /><b>No saved runs yet</b><span>Your forecast evidence cards will stay here.</span></div>}
          <div className="history-foot"><span>PRIVATE TO YOUR ACCOUNT</span><span>RLS-PROTECTED</span></div>
        </section>
      </div>
      <footer className="dashboard-footer"><span>AXIOM · PY STOCKNET PRO</span><span>Experimental research only. Never a promise to beat the market.</span><button onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}>Back to top ↑</button></footer>
    </main>
  );
}

function Metric({ label, value, hint }: { label: string; value: string; hint: string }) {
  return <div className="metric-item"><span>{label}</span><b>{value}</b><small>{hint}</small></div>;
}
