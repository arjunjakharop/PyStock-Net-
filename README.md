# AXIOM · PyStockNet Pro

PyStockNet is an experimental stock-research workspace under the AXIOM brand. It combines a Next.js web experience with a Python forecasting API while retaining the original Streamlit prototype during migration.

## Local development

Prerequisites: Python 3.11+ and Node.js 20+.

1. Copy `.env.example` to `.env` and set `SUPABASE_URL`, `SUPABASE_ANON_KEY`, and `CORS_ORIGINS`. The frontend needs the same Supabase project values in `web/.env.local`, using the `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_ANON_KEY` names from `web/.env.example`. The API reads `.env` at startup. The anon key is public; never put a service-role key in the browser or commit credentials.
2. Apply `supabase/migrations/202610010001_initial_workspace.sql` to the Supabase project. Configure the Supabase Auth email redirect URL for `http://localhost:3000/auth/callback`.
3. Install Python dependencies from the repository root with `python -m pip install -r requirements.txt`, then start the API with `uvicorn api.main:app --reload --host 127.0.0.1 --port 8000`.
4. In `web/`, run `npm install` and `npm run dev`. Open `http://localhost:3000`.

The Supabase setup is required for account creation, saved watchlists, forecast history, and simulated trades. Provider snapshots and headlines use Yahoo Finance and can be delayed, incomplete, or unavailable. The guest landing page remains usable as an introduction if account configuration is absent.

The original prototype remains available with `streamlit run app.py`.

## Forecast interpretation

Forecasting is an experimental research feature, not investment advice, a trading instruction, or a promise of performance. Direction probabilities are temperature-scaled on a separate calibration window. The displayed accuracy and interval coverage are measured on a later, untouched test window; small samples and historical results do not establish future reliability. Preprocessing is fit on the training portion only, and the evaluation leaves horizon-sized gaps between data partitions.

Historical replay uses provider data ending at the selected date and shows what the model would have produced from that cutoff; it does not imply a complete execution simulation. Forecast job state is held in API process memory, so an API restart ends active runs. The paper portfolio is a simulated trade journal, not a full cash/P&L ledger, and never connects to a broker. Fee and slippage assumptions are estimates chosen by the user. Checkout is intentionally inactive until a payment processor and plan terms are selected.
