import Link from "next/link";
import {
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  BookOpenCheck,
  ShieldCheck,
} from "lucide-react";
import GuestResearch from "@/components/GuestResearch";

const principles = [
  {
    icon: ShieldCheck,
    title: "Show the uncertainty",
    body: "Forecasts are scenarios, not promises. See measured interval coverage before trusting a number.",
  },
  {
    icon: BookOpenCheck,
    title: "Earn the confidence",
    body: "Keep calibration separate from model tuning and compare every result with a naive baseline.",
  },
  {
    icon: BarChart3,
    title: "Research, not orders",
    body: "Explore a thesis, save your work, and test simulated ideas. No real trades are placed.",
  },
];

export default function HomePage() {
  return (
    <main>
      <header className="topbar">
        <Link className="brand-lockup" href="/" aria-label="AXIOM PyStockNet home">
          <span className="brand-symbol">A</span>
          <span className="brand-name">
            AXIOM <small>MARKET RESEARCH</small>
          </span>
        </Link>
        <nav className="topnav" aria-label="Main navigation">
          <a href="#method">Method</a>
          <a href="#guest-research">Guest research</a>
          <Link className="nav-login" href="/login">Sign in <ArrowRight size={15} /></Link>
        </nav>
      </header>

      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow"><span className="status-dot" /> PY STOCKNET PRO <span className="eyebrow-divider">/</span> BY AXIOM</div>
          <h1>Markets are uncertain.<br /><span>Your research shouldn&apos;t be.</span></h1>
          <p className="hero-lede">
            Radical honesty in a market full of black boxes. Explore a forecast,
            see how it was tested, and decide what the evidence is worth to you.
          </p>
          <div className="hero-actions">
            <a className="button button-primary" href="#guest-research">Explore guest research <ArrowRight size={17} /></a>
            <Link className="button button-quiet" href="/login">Create your workspace</Link>
          </div>
          <p className="hero-footnote">Forecasts are uncertain. This is research—not financial advice or a guarantee of results.</p>
        </div>
        <div className="hero-art" aria-label="Abstract market research visualization">
          <div className="orbit orbit-one" /><div className="orbit orbit-two" />
          <div className="signal-card">
            <div className="signal-top"><span>RESEARCH RECEIPT</span><span className="signal-mark">01</span></div>
            <div className="signal-label">Evidence over certainty</div>
            <div className="signal-wave" aria-hidden="true">
              <span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span /><span />
            </div>
            <div className="signal-stats">
              <div><small>CALIBRATION</small><b>Separate window</b></div>
              <div><small>VALIDATION</small><b>Purged holdout</b></div>
            </div>
            <div className="signal-note"><ShieldCheck size={15} /> No fabricated confidence scores</div>
          </div>
          <div className="float-chip chip-top"><ArrowUpRight size={14} /> Baseline comparison</div>
          <div className="float-chip chip-bottom"><ArrowDownRight size={14} /> Uncertainty stays visible</div>
        </div>
      </section>

      <section className="proof-strip" aria-label="Product principles">
        <span>BUILT FOR CURIOSITY</span><i />
        <span>DESIGNED FOR TRANSPARENCY</span><i />
        <span>NEVER A PROMISE OF PROFIT</span>
      </section>

      <GuestResearch />

      <section className="principles-section" id="method">
        <div className="section-heading">
          <div className="eyebrow muted-eyebrow">A DIFFERENT KIND OF SIGNAL</div>
          <h2>Trust is a process.<br /><span>Not a gradient.</span></h2>
          <p>Every useful forecast needs a clear method, an honest benchmark, and room to be wrong.</p>
        </div>
        <div className="principle-grid">
          {principles.map(({ icon: Icon, title, body }, index) => (
            <article className="principle-card" key={title}>
              <div className="principle-top"><Icon size={20} /><span>0{index + 1}</span></div>
              <h3>{title}</h3>
              <p>{body}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="cta-panel">
        <div><div className="eyebrow">YOUR NEXT RESEARCH SESSION</div><h2>Start with a question.<br />Leave with better context.</h2></div>
        <Link className="button button-light" href="/login">Create your free workspace <ArrowRight size={17} /></Link>
      </section>

      <footer className="footer">
        <Link className="brand-lockup footer-brand" href="/"><span className="brand-symbol">A</span><span className="brand-name">AXIOM <small>PY STOCKNET PRO</small></span></Link>
        <span>Market data may be delayed or incomplete. Forecasts are experimental research, not investment advice.</span>
        <span>© {new Date().getFullYear()} AXIOM</span>
      </footer>
    </main>
  );
}
