"use client";

import { FormEvent, useMemo, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { createSupabaseBrowserClient } from "@/lib/supabase/client";
import { ArrowRight, LockKeyhole, Mail } from "lucide-react";

export default function AuthForm() {
  const [mode, setMode] = useState<"signin" | "signup">("signup");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const router = useRouter();
  const searchParams = useSearchParams();
  const supabase = useMemo(() => createSupabaseBrowserClient(), []);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setMessage("");
    if (!supabase) {
      setMessage("Sign-in is not configured yet. Add the Supabase URL and public anon key to web/.env.local.");
      return;
    }
    setBusy(true);
    try {
      const result = mode === "signin"
        ? await supabase.auth.signInWithPassword({ email, password })
        : await supabase.auth.signUp({ email, password, options: { emailRedirectTo: `${window.location.origin}/auth/callback` } });
      if (result.error) {
        setMessage(result.error.message);
        return;
      }
      if (mode === "signup" && !result.data.session) {
        setMessage("Check your inbox to confirm your email, then sign in.");
        return;
      }
      const ticker = searchParams.get("ticker");
      router.push(`/dashboard${ticker ? `?ticker=${encodeURIComponent(ticker)}` : ""}`);
      router.refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "The authentication service is unavailable.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth-form-wrap">
      <div className="auth-tabs" role="tablist">
        <button role="tab" aria-selected={mode === "signup"} onClick={() => { setMode("signup"); setMessage(""); }}>Create account</button>
        <button role="tab" aria-selected={mode === "signin"} onClick={() => { setMode("signin"); setMessage(""); }}>Sign in</button>
      </div>
      <form className="auth-form" onSubmit={(event) => void submit(event)}>
        <label>Email address<span className="input-wrap"><Mail size={16} /><input type="email" autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} required placeholder="you@example.com" /></span></label>
        <label>Password<span className="input-wrap"><LockKeyhole size={16} /><input type="password" autoComplete={mode === "signin" ? "current-password" : "new-password"} value={password} onChange={(event) => setPassword(event.target.value)} required minLength={8} placeholder="At least 8 characters" /></span></label>
        <button className="button button-primary auth-submit" disabled={busy}>{busy ? "Working…" : mode === "signin" ? "Sign in to workspace" : "Create free account"} {!busy && <ArrowRight size={16} />}</button>
      </form>
      {message && <p className="auth-message" role="status">{message}</p>}
      <p className="auth-plan-note"><span className="status-dot" /> Free research workspace · No payment details required</p>
    </div>
  );
}
