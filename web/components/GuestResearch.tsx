"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, ExternalLink, Search, Sparkles } from "lucide-react";

type Instrument = { symbol: string; name: string; exchange: string };
type Quote = { price: number; change_pct: number | null; bar_time: string };
type NewsItem = { title?: string; publisher?: string; published_at?: string; url?: string };

const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function GuestResearch() {
  const [query, setQuery] = useState("NVDA");
  const [quoteSymbol, setQuoteSymbol] = useState("");
  const [results, setResults] = useState<Instrument[]>([]);
  const [quote, setQuote] = useState<Quote | null>(null);
  const [news, setNews] = useState<NewsItem[]>([]);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!quoteSymbol) return;
    let active = true;
    async function refreshQuote() {
      try {
        const response = await fetch(`${apiUrl}/api/quotes/${encodeURIComponent(quoteSymbol)}`);
        if (!response.ok) throw new Error("Quote unavailable");
        const latest = await response.json();
        if (active) setQuote(latest);
      } catch {
        if (active) setMessage("Provider quote could not be refreshed.");
      }
    }
    void refreshQuote();
    const timer = window.setInterval(() => void refreshQuote(), 60_000);
    return () => { active = false; window.clearInterval(timer); };
  }, [quoteSymbol]);

  async function search() {
    const symbol = query.trim().toUpperCase();
    if (!symbol) return;
    setBusy(true);
    setMessage("");
    setQuote(null);
    setResults([]);
    setNews([]);
    setQuoteSymbol(symbol);
    try {
      const [searchResponse, quoteResponse, newsResponse] = await Promise.all([
        fetch(`${apiUrl}/api/instruments/search?query=${encodeURIComponent(query.trim())}`),
        fetch(`${apiUrl}/api/quotes/${encodeURIComponent(symbol)}`),
        fetch(`${apiUrl}/api/news?query=${encodeURIComponent(symbol)}`),
      ]);
      if (searchResponse.ok) {
        const searchData = await searchResponse.json();
        setResults(searchData.results || []);
      } else {
        setResults([]);
      }
      if (quoteResponse.ok) setQuote(await quoteResponse.json());
      if (newsResponse.ok) {
        const newsData = await newsResponse.json();
        setNews(newsData.items || []);
      } else {
        setNews([]);
      }
      if (!quoteResponse.ok) {
        setMessage("No provider quote was returned. Check the symbol or try again.");
      } else if (!searchResponse.ok || !newsResponse.ok) {
        setMessage("Some provider context is unavailable right now.");
      }
    } catch {
      setMessage("Research data could not be reached. Start the API or check your connection.");
    } finally {
      setBusy(false);
    }
  }

  async function selectInstrument(symbol: string) {
    setQuery(symbol);
    setQuote(null);
    setQuoteSymbol(symbol);
    setMessage("");
    try {
      const response = await fetch(`${apiUrl}/api/news?query=${encodeURIComponent(symbol)}`);
      if (!response.ok) throw new Error("Market context unavailable");
      const data = await response.json();
      setNews(data.items || []);
    } catch {
      setNews([]);
      setMessage("Market headlines are unavailable for this symbol.");
    }
  }

  return (
    <section className="guest-section" id="guest-research">
      <div className="guest-heading">
        <div><div className="eyebrow muted-eyebrow">NO ACCOUNT NEEDED</div><h2>A first look, without the hype.</h2></div>
        <span className="demo-badge"><span className="status-dot" /> PROVIDER SNAPSHOT</span>
      </div>
      <div className="guest-workspace">
        <div className="guest-search-row">
          <label className="search-field">
            <Search size={18} />
            <input aria-label="Company or ticker" value={query} onChange={(event) => setQuery(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") void search(); }} placeholder="Company or ticker" />
            <span>YAHOO FINANCE</span>
          </label>
          <button className="button button-primary search-button" onClick={() => void search()} disabled={busy}>
            {busy ? <span className="spinner" /> : <Sparkles size={16} />} {busy ? "Loading" : "Explore"}
          </button>
        </div>
        {message && <p className="inline-message" role="status">{message}</p>}
        <div className="guest-results">
          <div className="quote-panel">
            {quote ? (
              <>
                <div className="quote-kicker">{query.trim().toUpperCase()} <span>· LAST AVAILABLE BAR</span></div>
                <div className="quote-price">{quote.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div>
                <div className={`quote-change ${(quote.change_pct || 0) >= 0 ? "positive" : "negative"}`}>{quote.change_pct == null ? "Change unavailable" : `${quote.change_pct >= 0 ? "+" : ""}${quote.change_pct.toFixed(2)}%`} <span>from previous bar</span></div>
                <div className="quote-asof">As of {quote.bar_time}; refreshes every minute. Provider data may be delayed.</div>
              </>
            ) : (
              <div className="empty-quote"><span className="empty-icon"><Search size={18} /></span><b>Choose a symbol to begin</b><span>Explore a provider snapshot and sourced market context.</span></div>
            )}
          </div>
          <div className="context-panel">
            <div className="context-title"><span>MARKET CONTEXT</span><span className="source-tag">SOURCED</span></div>
            {results.length > 0 && <div className="instrument-list">{results.slice(0, 3).map((item) => <button key={item.symbol} onClick={() => void selectInstrument(item.symbol)}>{item.symbol}<span>{item.name} · {item.exchange}</span></button>)}</div>}
            {news.length > 0 ? <div className="news-list">{news.slice(0, 3).map((item, index) => <a key={`${item.url}-${index}`} href={item.url || "#"} target="_blank" rel="noreferrer"><span>{item.publisher || "Provider source"}</span><b>{item.title || "Market update"}</b><ExternalLink size={13} /></a>)}</div> : <p className="context-empty">Related headlines appear here when the provider has them.</p>}
          </div>
        </div>
        <div className="guest-disclosure">
          <span><i /> This guest view shows provider data, not an AI forecast.</span>
          <Link href={`/login?ticker=${encodeURIComponent(query.trim().toUpperCase())}`}>Build a research workspace <ArrowRight size={14} /></Link>
        </div>
      </div>
    </section>
  );
}
