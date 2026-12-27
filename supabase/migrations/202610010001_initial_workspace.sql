create table if not exists public.watchlists (
  user_id uuid primary key references auth.users (id) on delete cascade,
  symbols text[] not null default '{}',
  updated_at timestamptz not null default now()
);

create table if not exists public.forecast_runs (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  ticker text not null,
  result jsonb not null,
  as_of_date date,
  created_at timestamptz not null default now()
);

create index if not exists forecast_runs_user_created_idx
  on public.forecast_runs (user_id, created_at desc);

create table if not exists public.paper_trades (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  ticker text not null,
  side text not null check (side in ('buy', 'sell')),
  quantity numeric not null check (quantity > 0),
  reference_price numeric not null check (reference_price > 0),
  execution_price numeric not null check (execution_price > 0),
  estimated_fee numeric not null default 0 check (estimated_fee >= 0),
  fee_bps numeric not null default 5 check (fee_bps between 0 and 500),
  slippage_bps numeric not null default 5 check (slippage_bps between 0 and 500),
  created_at timestamptz not null default now()
);

create index if not exists paper_trades_user_created_idx
  on public.paper_trades (user_id, created_at desc);

grant select, insert, update, delete on public.watchlists to authenticated;
grant select, insert on public.forecast_runs to authenticated;
grant select, insert on public.paper_trades to authenticated;

alter table public.watchlists enable row level security;
alter table public.forecast_runs enable row level security;
alter table public.paper_trades enable row level security;

create policy "Users manage their own watchlist"
  on public.watchlists for all to authenticated
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

create policy "Users read their own forecast history"
  on public.forecast_runs for select to authenticated
  using (auth.uid() = user_id);

create policy "Users add their own forecast history"
  on public.forecast_runs for insert to authenticated
  with check (auth.uid() = user_id);

create policy "Users read their own paper trades"
  on public.paper_trades for select to authenticated
  using (auth.uid() = user_id);

create policy "Users add their own paper trades"
  on public.paper_trades for insert to authenticated
  with check (auth.uid() = user_id);
