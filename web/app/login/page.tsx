import Link from "next/link";
import { Suspense } from "react";
import { ArrowLeft } from "lucide-react";
import AuthForm from "@/components/AuthForm";

export default function LoginPage() {
  return (
    <main className="auth-page">
      <Link href="/" className="auth-back"><ArrowLeft size={16} /> Back to research</Link>
      <section className="auth-shell">
        <div className="auth-brand"><span className="brand-symbol">A</span><span className="brand-name">AXIOM <small>PY STOCKNET PRO</small></span></div>
        <div className="eyebrow muted-eyebrow">A MORE HONEST WAY TO RESEARCH</div>
        <h1>Your research,<br /><span>in one place.</span></h1>
        <p>Save watchlists, review forecast evidence, and keep a simulated portfolio. No real orders, ever.</p>
        <Suspense fallback={<div className="auth-form-wrap">Loading sign-in…</div>}>
          <AuthForm />
        </Suspense>
        <small className="auth-legal">By continuing, you agree to use forecasts as experimental research—not as a promise or personal investment advice.</small>
      </section>
    </main>
  );
}
