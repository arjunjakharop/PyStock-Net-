from __future__ import annotations

import os
import threading
from datetime import date, datetime, timedelta, timezone
from typing import Literal
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import yfinance as yf
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app import load_latest_quote, run_pystock_pipeline, search_instruments


load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]

app = FastAPI(title="PyStockNet Research API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

bearer_scheme = HTTPBearer(auto_error=False)
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
MAX_STORED_JOBS = 128
MAX_CONCURRENT_JOBS = 2


def _safe_provider_url(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return value


class ForecastRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=32)
    interval: Literal["1d", "1h"] = "1d"
    horizon: int = Field(default=5, ge=1, le=10)
    seq_len: int = Field(default=30, ge=15, le=60)
    epochs: int = Field(default=60, ge=20, le=150)
    hidden_size: int = Field(default=64, ge=16, le=128)
    num_layers: int = Field(default=2, ge=1, le=3)
    arch: Literal["BiLSTM+Attn", "GRU"] = "BiLSTM+Attn"
    as_of_date: date | None = None


async def require_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        raise HTTPException(
            status_code=503,
            detail="Forecasting requires Supabase Auth configuration.",
        )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="A signed-in account is required.")

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{SUPABASE_URL}/auth/v1/user",
                headers={
                    "apikey": SUPABASE_ANON_KEY,
                    "Authorization": f"Bearer {credentials.credentials}",
                },
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="Could not verify the account.") from exc

    if response.status_code == 401:
        raise HTTPException(status_code=401, detail="The session is invalid or expired.")
    if response.status_code != 200:
        raise HTTPException(status_code=503, detail="Could not verify the account.")

    try:
        user_payload = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="Supabase returned an invalid user.") from exc
    user_id = user_payload.get("id") if isinstance(user_payload, dict) else None
    if not isinstance(user_id, str) or not user_id:
        raise HTTPException(status_code=503, detail="Supabase returned an invalid user.")
    return user_id


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "supabase_auth_configured": bool(SUPABASE_URL and SUPABASE_ANON_KEY),
        "market_data_provider": "Yahoo Finance",
        "market_data_notice": "Provider quotes may be delayed and coverage is not exhaustive.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/instruments/search")
def search(query: str = Query(min_length=1, max_length=80)) -> dict:
    try:
        return {"results": search_instruments(query)}
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Instrument search is unavailable from the market-data provider.",
        ) from exc


@app.get("/api/quotes/{ticker}")
def quote(ticker: str, interval: Literal["1d", "1h"] = "1d") -> dict:
    try:
        return load_latest_quote(ticker, interval)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"No recent provider quote is available for {ticker.upper()}.",
        ) from exc


@app.get("/api/news")
def news(query: str = Query(min_length=1, max_length=80)) -> dict:
    try:
        search_result = yf.Search(
            query,
            max_results=8,
            news_count=8,
            lists_count=0,
            include_cb=False,
            enable_fuzzy_query=True,
            raise_errors=True,
        )
        items = []
        for item in search_result.news or []:
            content = item.get("content") or {}
            canonical = content.get("canonicalUrl") or {}
            provider = content.get("provider")
            provider_date = content.get("pubDate")
            items.append(
                {
                    "title": content.get("title") or item.get("title"),
                    "publisher": (provider.get("displayName") if isinstance(provider, dict) else None)
                    or item.get("publisher"),
                    "published_at": provider_date,
                    "url": _safe_provider_url(
                        (canonical.get("url") if isinstance(canonical, dict) else None)
                        or item.get("link")
                    ),
                }
            )
        return {"provider": "Yahoo Finance", "items": items}
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Market news is unavailable from the provider.",
        ) from exc


def _run_forecast(job_id: str, request: ForecastRequest) -> None:
    try:
        replay_end = (
            (request.as_of_date + timedelta(days=1)).isoformat()
            if request.as_of_date
            else None
        )
        period = None if replay_end else ("2y" if request.interval == "1d" else "730d")
        result = run_pystock_pipeline(
            ticker=request.ticker.strip().upper(),
            interval=request.interval,
            period=period,
            start="2019-01-01" if replay_end else None,
            seq_len=request.seq_len,
            horizon=request.horizon,
            epochs=request.epochs,
            hidden_size=request.hidden_size,
            num_layers=request.num_layers,
            arch=request.arch,
            lr=0.001,
            end=replay_end,
        )
        with jobs_lock:
            jobs[job_id].update(status="completed", result=result)
    except Exception as exc:
        with jobs_lock:
            jobs[job_id].update(
                status="failed",
                error=f"Forecast could not be completed: {exc}",
            )


@app.post("/api/forecasts", status_code=202)
def create_forecast(
    request: ForecastRequest,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(require_user),
) -> dict:
    request.ticker = request.ticker.strip().upper()
    if not request.ticker:
        raise HTTPException(status_code=422, detail="A ticker is required.")
    if request.as_of_date and request.as_of_date >= datetime.now(timezone.utc).date():
        raise HTTPException(status_code=422, detail="Historical replay date must be before today.")

    with jobs_lock:
        active_jobs = [
            job for job in jobs.values() if job["status"] == "running"
        ]
        if any(job["user_id"] == user_id for job in active_jobs):
            raise HTTPException(
                status_code=429,
                detail="One forecast is already running for this account.",
            )
        if len(active_jobs) >= MAX_CONCURRENT_JOBS:
            raise HTTPException(
                status_code=503,
                detail="Forecast capacity is full. Try again shortly.",
            )
        if len(jobs) >= MAX_STORED_JOBS:
            completed_ids = [
                job_id for job_id, job in jobs.items() if job["status"] != "running"
            ]
            if not completed_ids:
                raise HTTPException(
                    status_code=503,
                    detail="Forecast queue is full. Try again shortly.",
                )
            for job_id in completed_ids[: max(1, len(jobs) - MAX_STORED_JOBS + 1)]:
                del jobs[job_id]
        job_id = str(uuid4())
        jobs[job_id] = {
            "id": job_id,
            "user_id": user_id,
            "status": "running",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    background_tasks.add_task(_run_forecast, job_id, request)
    return {"job_id": job_id, "status": "running"}


@app.get("/api/forecasts/{job_id}")
def get_forecast(
    job_id: str,
    user_id: str = Depends(require_user),
) -> dict:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job["user_id"] != user_id:
            raise HTTPException(status_code=404, detail="Forecast job not found.")
        return {key: value for key, value in job.items() if key != "user_id"}
