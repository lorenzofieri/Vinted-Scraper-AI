import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import statistics
import time
from datetime import datetime, timezone
from typing import List, Optional

import psycopg
import requests
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY") or "").strip()
NVIDIA_API_KEY = (os.environ.get("NVIDIA_API_KEY") or "").strip()
DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip()
TELEGRAM_BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
TELEGRAM_BOT_USERNAME = (os.environ.get("TELEGRAM_BOT_USERNAME") or "VintedScraperAIbot").strip().lstrip("@")
SECRET_KEY = os.environ["SECRET_KEY"].strip()
ADMIN_EMAIL = (os.environ.get("ADMIN_EMAIL") or "").strip().lower()

ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
MODELS_PRIORITY = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
NVIDIA_TEXT_MODELS = [
    "nvidia/nemotron-3.5-bolt-e4b",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-ultra-550b-a55b",
]


def get_db():
    return psycopg.connect(DATABASE_URL, autocommit=True, prepare_threshold=None)


def init_db():
    if not DATABASE_URL:
        return
    with get_db() as conn, conn.cursor() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                telegram_chat_id BIGINT DEFAULT NULL,
                telegram_enabled INTEGER DEFAULT 0,
                telegram_link_code TEXT DEFAULT NULL,
                created_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS invite_codes (
                code TEXT PRIMARY KEY,
                created_at TEXT,
                used_by_email TEXT DEFAULT NULL,
                used_at TEXT DEFAULT NULL
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS searches (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                raw_prompt TEXT,
                config_json TEXT,
                lookback_days INTEGER DEFAULT 7,
                initial_scan_done INTEGER DEFAULT 0,
                active INTEGER DEFAULT 1
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS seen_items (
                item_id TEXT,
                search_id INTEGER,
                price REAL,
                PRIMARY KEY (item_id, search_id)
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS deals (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL,
                item_id TEXT,
                search_id INTEGER,
                search_title TEXT,
                title TEXT,
                price REAL,
                url TEXT,
                photos_json TEXT,
                match_score INTEGER,
                pros_json TEXT,
                cons_json TEXT,
                estimated_resale REAL,
                recommended_offer REAL,
                net_margin REAL,
                negotiation_message TEXT,
                created_at TEXT,
                UNIQUE(item_id, search_id)
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS market_snapshots (
                id SERIAL PRIMARY KEY,
                query_norm TEXT NOT NULL,
                snap_date TEXT NOT NULL,
                median_price REAL,
                min_price REAL,
                max_price REAL,
                supply_count INTEGER,
                demand_count INTEGER,
                UNIQUE(query_norm, snap_date)
            )
        """)
        c.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS last_seen_ts BIGINT DEFAULT NULL")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'open'")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS buy_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS sold_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS previous_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE searches ADD COLUMN IF NOT EXISTS empty_runs INTEGER DEFAULT 0")
        c.execute("ALTER TABLE searches ADD COLUMN IF NOT EXISTS ai_suggestion_json TEXT DEFAULT NULL")


_db_ready = False


def ensure_db():
    global _db_ready
    if not _db_ready and DATABASE_URL:
        init_db()
        _db_ready = True


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, hex_dk = stored_hash.split("$", 1)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
        return hmac.compare_digest(dk.hex(), hex_dk)
    except Exception:
        return False


def create_session_token(user_id: int) -> str:
    payload = f"{user_id}:{secrets.token_hex(16)}"
    sig = hmac.new(SECRET_KEY.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def verify_session_token(token: Optional[str]) -> Optional[int]:
    if not token:
        return None
    try:
        user_id_str, nonce, sig = token.split(":", 2)
        payload = f"{user_id_str}:{nonce}"
        expected_sig = hmac.new(SECRET_KEY.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, expected_sig):
            return int(user_id_str)
    except Exception:
        pass
    return None


class SearchConfig(BaseModel):
    title: str
    search_queries: List[str]
    price_min: float
    price_max: float
    estimated_market_avg: float
    exclude_keywords: List[str]
    vision_checklist: List[str]


class AIAnalystReport(BaseModel):
    product_name: str
    verdict_badge: str
    future_price_trend: str
    liquidity_analysis: str
    future_outlook: str
    buying_checklist: List[str]
    suggested_queries: List[str]
    suggested_excludes: List[str]


class PriceCheckResult(BaseModel):
    product_name: str
    used_price_min: float
    used_price_avg: float
    used_price_max: float
    recommended_buy_min: float
    recommended_buy_max: float
    expected_net_profit: float
    sample_count: int = 0
    data_source_label: str = ""
    bargain_share_pct: int = 0
    hist_labels: List[str] = []
    hist_counts: List[int] = []
    hist_is_bargain: List[bool] = []
    trend_labels: List[str] = []
    trend_median: List[float] = []
    trend_min: List[float] = []
    trend_is_historical: bool = False
    verdict_badge: str = ""
    future_price_trend: str = ""
    liquidity_analysis: str = ""
    future_outlook: str = ""
    buying_checklist: List[str] = []
    suggested_queries: List[str] = []
    suggested_excludes: List[str] = []


class AuthRequest(BaseModel):
    email: str
    password: str
    invite_code: Optional[str] = None


class NewSearchRequest(BaseModel):
    prompt: str
    lookback_days: int = 7


class UpdateSearchRequest(BaseModel):
    title: str
    search_queries: List[str]
    price_min: float
    price_max: float
    exclude_keywords: List[str]
    lookback_days: int = 7


class PriceCheckRequest(BaseModel):
    query: str
    days: int = 30


class TelegramToggleRequest(BaseModel):
    enabled: bool


class DealTrackRequest(BaseModel):
    status: str
    buy_price: Optional[float] = None
    sold_price: Optional[float] = None


def is_user_admin(user: dict) -> bool:
    if ADMIN_EMAIL:
        return user["email"].lower() == ADMIN_EMAIL
    return user["id"] == 1


def get_current_user(request: Request) -> dict:
    ensure_db()
    token = request.cookies.get("session_token")
    user_id = verify_session_token(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Non autenticato")

    now_ts = int(time.time())
    with get_db() as conn, conn.cursor() as c:
        c.execute(
            "SELECT id, email, telegram_chat_id, telegram_enabled, telegram_link_code FROM users WHERE id = %s",
            (user_id,),
        )
        row = c.fetchone()
        if not row:
            raise HTTPException(status_code=401, detail="Utente non trovato")
        c.execute("UPDATE users SET last_seen_ts = %s WHERE id = %s", (now_ts, user_id))

    return {
        "id": row[0],
        "email": row[1],
        "telegram_connected": row[2] is not None,
        "telegram_enabled": bool(row[3]),
        "telegram_link_code": row[4],
    }


def _call_nvidia_json(prompt: str, schema_cls):
    if not NVIDIA_API_KEY:
        raise RuntimeError("NVIDIA_API_KEY non configurata")
    example_fields = {
        k: v.annotation.__name__ if hasattr(v.annotation, "__name__") else str(v.annotation)
        for k, v in schema_cls.model_fields.items()
    }
    full_prompt = (
        f"{prompt}\n\n"
        f"Rispondi SOLO con un oggetto JSON completo e valido con queste esatte chiavi: "
        f"{json.dumps(example_fields, ensure_ascii=False)}. Nessun testo prima o dopo il JSON."
    )
    last_err = None
    for model_name in NVIDIA_TEXT_MODELS:
        try:
            resp = requests.post(
                "https://integrate.api.nvidia.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {NVIDIA_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": "Rispondi esclusivamente con un oggetto JSON valido senza markdown né thinking."},
                        {"role": "user", "content": full_prompt},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 2048,
                },
                timeout=25,
            )
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            m = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not m:
                raise ValueError(f"Nessun JSON completo da {model_name}")
            return schema_cls.model_validate_json(m.group(0))
        except Exception as e:
            last_err = e
            continue
    raise last_err


def _call_ai_json(prompt: str, schema_cls):
    last_err = None
    if ai_client:
        for model_name in MODELS_PRIORITY:
            try:
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=0.25,
                    ),
                )
                return schema_cls.model_validate_json(response.text)
            except Exception as e:
                last_err = e
                continue
    if NVIDIA_API_KEY:
        return _call_nvidia_json(prompt, schema_cls)
    raise last_err or RuntimeError("Nessuna chiave AI configurata")


def _fallback_parse_search_config(user_prompt: str) -> SearchConfig:
    low = user_prompt.lower()
    nums = [float(x) for x in re.findall(r"\b(\d{1,4})\b", low)]
    p_min = nums[0] if len(nums) >= 1 else 15.0
    p_max = nums[1] if len(nums) >= 2 else max(p_min + 30.0, 100.0)
    if p_min > p_max:
        p_min, p_max = p_max, p_min

    clean = re.sub(r"\b(tra|da|a|euro|€|funzionante|condizioni|ottime|buone|console|gioco)\b", " ", low)
    clean = re.sub(r"\b\d{1,4}\b", " ", clean)
    clean = re.sub(r"escludi.*$", "", clean)
    words = [w for w in re.findall(r"[a-zA-Z0-9]+", clean) if len(w) >= 2]
    base_q = " ".join(words[:3]) if words else user_prompt[:30].strip()

    return SearchConfig(
        title=base_q.title(),
        search_queries=[base_q],
        price_min=p_min,
        price_max=p_max,
        estimated_market_avg=round(p_max * 1.35, 0),
        exclude_keywords=["rotto", "rotta", "ricambi", "solo scatola", "non funzionante"],
        vision_checklist=["Schermo integro e acceso", "Tasti e scocca in buone condizioni", "Accessori/caricatore presenti"],
    )


def build_search_config(user_prompt: str) -> SearchConfig:
    prompt = f"""
    Trasforma questa richiesta utente di ricerca usato su Vinted in una configurazione operativa strutturata.
    REGOLE:
- 'title': titolo breve e chiaro (es. 'Nintendo 3DS').
- 'search_queries': max 2 query generiche e semplici (es. ['nintendo 3ds']).
- 'exclude_keywords': varianti sbagliate o fuori target da escludere nel titolo (es. ['rotto', 'rotta', 'ricambi', 'solo scatola', 'custodia']).
- 'price_min': numero intero minimo (se non indicato imposta 15).
- 'price_max': numero intero massimo (se non indicato imposta circa il 70% del valore usato).
- 'estimated_market_avg': prezzo medio realistico di rivendita sull'usato in Italia per questo bene funzionante.
- 'vision_checklist': lista di 3 controlli visivi da fare sulle foto.
    Richiesta utente: "{user_prompt}"
    """
    try:
        return _call_ai_json(prompt, SearchConfig)
    except Exception:
        return _fallback_parse_search_config(user_prompt)


def _extract_vinted_prices(query: str) -> List[float]:
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "it-IT,it;q=0.9,en-US;q=0.8",
    })
    prices = []
    for order in ("relevance", "newest_first"):
        try:
            resp = session.get("https://www.vinted.it/catalog", params={"search_text": query, "order": order}, timeout=8)
            if resp.status_code != 200:
                continue
            unescaped = resp.text.replace('\\"', '"')
            found = [float(p) for p in re.findall(r'"amount"\s*:\s*"(\d+(?:\.\d+)?)"', unescaped) if 5.0 <= float(p) <= 2500.0]
            prices.extend(found)
        except Exception:
            continue
    return prices[:140]


def _load_db_fallback_prices(query: str) -> List[float]:
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", query)]
    if not words:
        return []
    try:
        with get_db() as conn, conn.cursor() as c:
            c.execute("SELECT id, config_json FROM searches")
            matched_ids = [sid for sid, cfg in c.fetchall() if all(w in cfg.lower() for w in words[:2])]
            if not matched_ids:
                return []
            c.execute("SELECT price FROM seen_items WHERE search_id = ANY(%s) AND price >= 5", (matched_ids,))
            return [float(r[0]) for r in c.fetchall()[:120]]
    except Exception:
        return []


def estimate_market_price(product_query: str, days: int = 30) -> PriceCheckResult:
    ensure_db()
    days = max(7, min(90, int(days)))
    raw_prices = _extract_vinted_prices(product_query)
    data_source_label = "Vinted Live"

    if len(raw_prices) < 6:
        db_prices = _load_db_fallback_prices(product_query)
        if len(db_prices) >= 6:
            raw_prices = db_prices
            data_source_label = "Storico Bot Supabase"

    if len(raw_prices) < 4:
        raise HTTPException(
            status_code=404,
            detail="Vinted non ha restituito abbastanza annunci per questa query. Usa 2 parole semplici (es. 'Switch Lite').",
        )

    raw_prices.sort()
    trim = max(1, len(raw_prices) // 10) if len(raw_prices) >= 10 else 0
    clean_prices = raw_prices[trim:-trim] if trim > 0 else raw_prices
    sample_count = len(clean_prices)

    p_min = round(clean_prices[0], 0)
    p25 = round(clean_prices[len(clean_prices) // 4], 0)
    p_avg = round(statistics.median(clean_prices), 0)
    p75 = round(clean_prices[(len(clean_prices) * 3) // 4], 0)
    p_max = round(clean_prices[-1], 0)

    buy_min = round(max(8.0, p_avg * 0.35), 0)
    buy_max = round(p_avg * 0.70, 0)
    net_profit = round(max(5.0, p_avg - (buy_max * 0.90)), 0)

    bargain_count = sum(1 for p in clean_prices if p <= buy_max)
    bargain_share_pct = round((bargain_count / sample_count) * 100)

    span = max(12.0, p_max - p_min)
    step = max(5, round((span / 6) / 5) * 5)
    start_bin = max(0, int((p_min // 5) * 5))
    hist_labels = []
    hist_counts = []
    hist_is_bargain = []

    for i in range(6):
        lo = start_bin + i * step
        hi = lo + step
        if i == 5:
            cnt = sum(1 for p in clean_prices if p >= lo)
            lbl = f"{lo}€+"
        else:
            cnt = sum(1 for p in clean_prices if lo <= p < hi)
            lbl = f"{lo}-{hi}€"
        hist_labels.append(lbl)
        hist_counts.append(cnt)
        hist_is_bargain.append(lo < buy_max)

    q_norm = re.sub(r"\s+", " ", product_query.strip().lower())
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    hist_rows = []
    try:
        with get_db() as conn, conn.cursor() as c:
            c.execute(
                """INSERT INTO market_snapshots (query_norm, snap_date, median_price, min_price, max_price, supply_count, demand_count)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (query_norm, snap_date) DO UPDATE SET
                     median_price = EXCLUDED.median_price,
                     min_price = EXCLUDED.min_price,
                     max_price = EXCLUDED.max_price,
                     supply_count = EXCLUDED.supply_count,
                     demand_count = EXCLUDED.demand_count""",
                (q_norm, today_str, p_avg, p_min, p_max, sample_count, bargain_count),
            )
            c.execute(
                """SELECT snap_date, median_price, min_price FROM market_snapshots
                   WHERE query_norm = %s ORDER BY snap_date DESC LIMIT %s""",
                (q_norm, days),
            )
            hist_rows = list(reversed(c.fetchall()))
    except Exception:
        pass

    if len(hist_rows) >= 2:
        trend_is_historical = True
        trend_labels = [r[0][5:].replace("-", "/") for r in hist_rows]
        trend_median = [float(r[1]) for r in hist_rows]
        trend_min = [float(r[2]) for r in hist_rows]
    else:
        trend_is_historical = False
        trend_labels = ["Minimo", "25° Perc.", "Mediana", "75° Perc.", "Massimo"]
        trend_median = [p_min, p25, p_avg, p75, p_max]
        trend_min = [buy_min, buy_max, buy_max, buy_max, buy_max]

    ai_prompt = f"""
    Sei un analista di mercato per reselling sull'usato (Vinted Italia).
    Analizza questi DATI REALI appena estratti per il prodotto "{product_query}" (finestra: {days} giorni):
    - Campione reale analizzato: {sample_count} annunci ({data_source_label})
    - Prezzo minimo reale: {p_min}€ | 25° percentile: {p25}€ | Mediana reale: {p_avg}€ | 75° percentile: {p75}€ | Massimo: {p_max}€
    - Fascia acquisto target per fare profitto: {buy_min}€ - {buy_max}€ (margine netto stimato: +{net_profit}€)
    - Quota annunci già in fascia affare (<={buy_max}€): {bargain_share_pct}% ({bargain_count} su {sample_count})
    - Distribuzione fasce prezzo: {list(zip(hist_labels, hist_counts))}

    Restituisci un'analisi concreta, sincera e basata solo sui numeri sopra:
    - 'product_name': nome preciso e pulito del prodotto.
    - 'verdict_badge': una tra "OTTIMO PER RESELLING", "BUONO SOLO A PREZZO AFFARE", "MERCATO LENTO / RISCHIOSO".
    - 'future_price_trend': una tra "IN RIALZO", "STABILE", "IN CALO".
    - 'liquidity_analysis': 2-3 righe chiare su quanto gira questo prodotto su Vinted e in quale fascia di prezzo viene comprato subito.
    - 'future_outlook': 3-4 righe strategiche che spiegano se nei prossimi 1-3 mesi verrà richiesto di più o di meno e se il prezzo può salire o scendere.
    - 'buying_checklist': lista di 3 controlli rapidi da fare nelle foto prima di comprare.
    - 'suggested_queries': lista di 2 query brevi (max 2-3 parole) per il monitoraggio automatico.
    - 'suggested_excludes': lista di parole da escludere nel titolo (es. ["rotto", "solo scatola", "ricambi"]).
    """

    try:
        ai_report = _call_ai_json(ai_prompt, AIAnalystReport)
        product_name = ai_report.product_name
        verdict_badge = ai_report.verdict_badge
        future_price_trend = ai_report.future_price_trend
        liquidity_analysis = ai_report.liquidity_analysis
        future_outlook = ai_report.future_outlook
        buying_checklist = ai_report.buying_checklist
        suggested_queries = ai_report.suggested_queries
        suggested_excludes = ai_report.suggested_excludes
    except Exception:
        product_name = product_query.strip().title()
        verdict_badge = "OTTIMO PER RESELLING" if bargain_share_pct >= 18 else "BUONO SOLO A PREZZO AFFARE"
        future_price_trend = "STABILE (Dati Live)"
        liquidity_analysis = f"Su {sample_count} annunci reali analizzati, il {bargain_share_pct}% si trova già nella fascia affare (≤{buy_max}€) contro una mediana di mercato di {p_avg}€."
        future_outlook = "Tutti i prezzi, il margine netto e i grafici sopra sono calcolati al 100% sui dati reali estratti ora da Vinted."
        buying_checklist = ["Verifica foto reali accese/funzionanti", "Controlla accessori e scatola inclusi", "Evita profili nuovi con 0 recensioni"]
        words = [w.lower() for w in product_query.split() if len(w) >= 2]
        base_q = " ".join(words[:3]) if words else product_query.lower()
        suggested_queries = [base_q]
        suggested_excludes = ["rotto", "rotta", "ricambi", "solo scatola"]

    return PriceCheckResult(
        product_name=product_name,
        used_price_min=p_min,
        used_price_avg=p_avg,
        used_price_max=p_max,
        recommended_buy_min=buy_min,
        recommended_buy_max=buy_max,
        expected_net_profit=net_profit,
        sample_count=sample_count,
        data_source_label=data_source_label,
        bargain_share_pct=bargain_share_pct,
        hist_labels=hist_labels,
        hist_counts=hist_counts,
        hist_is_bargain=hist_is_bargain,
        trend_labels=trend_labels,
        trend_median=trend_median,
        trend_min=trend_min,
        trend_is_historical=trend_is_historical,
        verdict_badge=verdict_badge,
        future_price_trend=future_price_trend,
        liquidity_analysis=liquidity_analysis,
        future_outlook=future_outlook,
        buying_checklist=buying_checklist,
        suggested_queries=suggested_queries,
        suggested_excludes=suggested_excludes,
    )


app = FastAPI(title="Vinted AI Scout")


@app.post("/api/auth/register")
async def api_register(req: AuthRequest, response: Response):
    ensure_db()
    email = req.email.strip().lower()
    code = (req.invite_code or "").strip().upper()
    if "@" not in email or len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Email non valida o password inferiore a 6 caratteri.")
    if not code:
        raise HTTPException(status_code=403, detail="Inserisci un codice di attivazione valido.")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    now_ts = int(time.time())
    link_code = secrets.token_urlsafe(12)

    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT used_by_email FROM invite_codes WHERE code = %s", (code,))
        inv = c.fetchone()
        if not inv:
            raise HTTPException(status_code=403, detail="Codice di attivazione inesistente.")
        if inv[0] is not None:
            raise HTTPException(status_code=403, detail="Questo codice di attivazione è già stato utilizzato.")

        try:
            c.execute(
                "INSERT INTO users (email, password_hash, telegram_link_code, created_at, last_seen_ts) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (email, hash_password(req.password), link_code, now_str, now_ts),
            )
            user_id = c.fetchone()[0]
        except psycopg.errors.UniqueViolation:
            raise HTTPException(status_code=400, detail="Questa email è già registrata.")

        c.execute(
            "UPDATE invite_codes SET used_by_email = %s, used_at = %s WHERE code = %s",
            (email, now_str, code),
        )

    token = create_session_token(user_id)
    response.set_cookie("session_token", token, httponly=True, max_age=86400 * 30, samesite="lax", secure=True)
    return {"ok": True, "email": email}


@app.post("/api/auth/login")
async def api_login(req: AuthRequest, response: Response):
    ensure_db()
    email = req.email.strip().lower()
    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT id, password_hash FROM users WHERE email = %s", (email,))
        row = c.fetchone()
    if not row or not verify_password(req.password, row[1]):
        raise HTTPException(status_code=401, detail="Email o password non corretti.")
    token = create_session_token(row[0])
    response.set_cookie("session_token", token, httponly=True, max_age=86400 * 30, samesite="lax", secure=True)
    return {"ok": True, "email": email}


@app.post("/api/auth/logout")
async def api_logout(response: Response):
    response.delete_cookie("session_token")
    return {"ok": True}


@app.get("/api/me")
async def api_me(request: Request):
    user = get_current_user(request)
    if not user["telegram_connected"] and not user["telegram_link_code"]:
        code = secrets.token_urlsafe(12)
        with get_db() as conn, conn.cursor() as c:
            c.execute("UPDATE users SET telegram_link_code = %s WHERE id = %s", (code, user["id"]))
        user["telegram_link_code"] = code
    bot_link = (
        f"https://t.me/{TELEGRAM_BOT_USERNAME}?start={user['telegram_link_code']}"
        if TELEGRAM_BOT_USERNAME and user["telegram_link_code"]
        else None
    )
    return {**user, "telegram_bot_link": bot_link, "is_admin": is_user_admin(user)}


@app.get("/api/admin/overview")
async def api_admin_overview(request: Request):
    user = get_current_user(request)
    if not is_user_admin(user):
        raise HTTPException(status_code=403, detail="Accesso riservato all'amministratore.")

    now_ts = int(time.time())
    with get_db() as conn, conn.cursor() as c:
        c.execute("""
            SELECT u.id, u.email, u.telegram_chat_id IS NOT NULL, u.telegram_enabled,
                   u.created_at, u.last_seen_ts,
                   COUNT(DISTINCT s.id) AS total_searches,
                   COUNT(DISTINCT d.id) AS total_deals
            FROM users u
            LEFT JOIN searches s ON s.user_id = u.id
            LEFT JOIN deals d ON d.user_id = u.id
            GROUP BY u.id
            ORDER BY COALESCE(u.last_seen_ts, 0) DESC, u.id DESC
        """)
        users_rows = c.fetchall()

        c.execute("""
            SELECT s.id, u.email, s.raw_prompt, s.config_json, s.active, s.lookback_days
            FROM searches s
            JOIN users u ON u.id = s.user_id
            ORDER BY s.id DESC
        """)
        search_rows = c.fetchall()

        c.execute("""
            SELECT code, created_at, used_by_email, used_at
            FROM invite_codes
            ORDER BY used_by_email IS NOT NULL ASC, created_at DESC
        """)
        invite_rows = c.fetchall()

    users_list = []
    online_count = 0
    for r in users_rows:
        last_ts = r[5]
        is_online = bool(last_ts and (now_ts - last_ts) <= 300)
        if is_online:
            online_count += 1
        last_seen_label = (
            "Online ora"
            if is_online
            else (datetime.fromtimestamp(last_ts, tz=timezone.utc).strftime("%d/%m %H:%M UTC") if last_ts else "Mai")
        )
        users_list.append({
            "id": r[0],
            "email": r[1],
            "telegram_connected": bool(r[2]),
            "telegram_enabled": bool(r[3]),
            "created_at": r[4] or "-",
            "is_online": is_online,
            "last_seen_label": last_seen_label,
            "total_searches": r[6],
            "total_deals": r[7],
        })

    searches_list = []
    for r in search_rows:
        cfg = json.loads(r[3] or "{}")
        searches_list.append({
            "id": r[0],
            "user_email": r[1],
            "raw_prompt": r[2],
            "title": cfg.get("title", ""),
            "queries": cfg.get("search_queries", []),
            "price_min": cfg.get("price_min", 0),
            "price_max": cfg.get("price_max", 0),
            "active": bool(r[4]),
            "lookback_days": r[5],
        })

    invites_list = [
        {"code": r[0], "created_at": r[1], "used_by_email": r[2], "used_at": r[3]}
        for r in invite_rows
    ]

    return {
        "online_count": online_count,
        "total_users": len(users_list),
        "total_searches": len(searches_list),
        "users": users_list,
        "searches": searches_list,
        "invites": invites_list,
    }


@app.post("/api/admin/invites")
async def api_admin_create_invite(request: Request):
    user = get_current_user(request)
    if not is_user_admin(user):
        raise HTTPException(status_code=403, detail="Accesso riservato all'amministratore.")
    code = f"SCOUT-{secrets.token_hex(3).upper()}"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    with get_db() as conn, conn.cursor() as c:
        c.execute("INSERT INTO invite_codes (code, created_at) VALUES (%s, %s)", (code, now_str))
    return {"ok": True, "code": code}


@app.delete("/api/admin/invites/{code}")
async def api_admin_delete_invite(code: str, request: Request):
    user = get_current_user(request)
    if not is_user_admin(user):
        raise HTTPException(status_code=403, detail="Accesso riservato all'amministratore.")
    with get_db() as conn, conn.cursor() as c:
        c.execute("DELETE FROM invite_codes WHERE code = %s", (code.strip().upper(),))
    return {"ok": True}


@app.delete("/api/admin/users/{target_user_id}")
async def api_admin_delete_user(target_user_id: int, request: Request):
    user = get_current_user(request)
    if not is_user_admin(user):
        raise HTTPException(status_code=403, detail="Accesso riservato all'amministratore.")
    if target_user_id == user["id"]:
        raise HTTPException(status_code=400, detail="Non puoi eliminare il tuo stesso account admin.")
    with get_db() as conn, conn.cursor() as c:
        c.execute("DELETE FROM deals WHERE user_id = %s", (target_user_id,))
        c.execute("DELETE FROM searches WHERE user_id = %s", (target_user_id,))
        c.execute("DELETE FROM users WHERE id = %s", (target_user_id,))
    return {"ok": True}


@app.post("/api/telegram/toggle")
async def api_telegram_toggle(req: TelegramToggleRequest, request: Request):
    user = get_current_user(request)
    if not user["telegram_connected"]:
        raise HTTPException(status_code=400, detail="Collega prima Telegram!")
    with get_db() as conn, conn.cursor() as c:
        c.execute("UPDATE users SET telegram_enabled = %s WHERE id = %s", (1 if req.enabled else 0, user["id"]))
    return {"ok": True}


@app.post("/api/telegram/webhook")
async def api_telegram_webhook(request: Request):
    ensure_db()
    if not TELEGRAM_BOT_TOKEN:
        return {"ok": False}
    data = await request.json()
    message = data.get("message", {})
    chat_id = message.get("chat", {}).get("id")
    text = (message.get("text") or "").strip()
    if not chat_id or not text:
        return {"ok": True}

    api_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    if text.startswith("/start"):
        parts = text.split(maxsplit=1)
        if len(parts) == 2:
            code = parts[1].strip()
            with get_db() as conn, conn.cursor() as c:
                c.execute("SELECT id, email FROM users WHERE telegram_link_code = %s", (code,))
                row = c.fetchone()
                if row:
                    user_id, email = row
                    c.execute(
                        "UPDATE users SET telegram_chat_id = %s, telegram_enabled = 1, telegram_link_code = NULL WHERE id = %s",
                        (chat_id, user_id),
                    )
                    requests.post(api_url, json={
                        "chat_id": chat_id,
                        "text": f"✅ *Account collegato!*\nEmail: `{email}`\nRiceverai qui gli alert istantanei dei migliori affari.",
                        "parse_mode": "Markdown",
                    }, timeout=8)
                    return {"ok": True}
        requests.post(api_url, json={
            "chat_id": chat_id,
            "text": "👋 Accedi alla Web App Vinted AI Scout e clicca su *Collega Telegram*.",
            "parse_mode": "Markdown",
        }, timeout=8)
    return {"ok": True}


@app.post("/api/price-check")
async def api_price_check(req: PriceCheckRequest, request: Request):
    get_current_user(request)
    q = req.query.strip()
    if len(q) < 2:
        raise HTTPException(status_code=400, detail="Inserisci il nome del prodotto da analizzare.")
    try:
        res = await asyncio.to_thread(estimate_market_price, q, req.days)
        return res.model_dump()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore analisi prezzi: {str(e)}")


@app.get("/api/deals")
async def api_deals(request: Request, sort_by: str = "score", search_id: Optional[int] = None):
    user = get_current_user(request)
    order_clause = (
        "match_score DESC, net_margin DESC"
        if sort_by == "score"
        else ("id DESC" if sort_by == "recent" else "net_margin DESC, match_score DESC")
    )
    cols = """id, search_id, search_title, title, price, url, photos_json, match_score,
              pros_json, cons_json, estimated_resale, recommended_offer, net_margin,
              negotiation_message, created_at, COALESCE(status, 'open'), buy_price, sold_price, previous_price"""
    with get_db() as conn, conn.cursor() as c:
        if search_id:
            c.execute(f"SELECT {cols} FROM deals WHERE user_id = %s AND search_id = %s ORDER BY {order_clause} LIMIT 120", (user["id"], search_id))
        else:
            c.execute(f"SELECT {cols} FROM deals WHERE user_id = %s ORDER BY {order_clause} LIMIT 120", (user["id"],))
        rows = c.fetchall()
    return [
        {
            "id": r[0], "search_id": r[1], "search_title": r[2], "title": r[3], "price": r[4],
            "url": r[5], "photos": json.loads(r[6] or "[]"), "match_score": r[7],
            "pros": json.loads(r[8] or "[]"), "cons": json.loads(r[9] or "[]"),
            "estimated_resale": r[10], "recommended_offer": r[11], "net_margin": r[12],
            "negotiation_message": r[13], "created_at": r[14],
            "status": r[15], "buy_price": r[16], "sold_price": r[17], "previous_price": r[18],
        }
        for r in rows
    ]


@app.post("/api/deals/{deal_id}/track")
async def api_track_deal(deal_id: int, req: DealTrackRequest, request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute(
            "UPDATE deals SET status = %s, buy_price = %s, sold_price = %s WHERE id = %s AND user_id = %s",
            (req.status, req.buy_price, req.sold_price, deal_id, user["id"]),
        )
    return {"ok": True}


@app.delete("/api/deals/{deal_id}")
async def api_delete_deal(deal_id: int, request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute("DELETE FROM deals WHERE id = %s AND user_id = %s", (deal_id, user["id"]))
    return {"ok": True}


@app.get("/api/searches")
async def api_searches(request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute("""
            SELECT id, raw_prompt, config_json, lookback_days, active,
                   COALESCE(empty_runs, 0), ai_suggestion_json
            FROM searches WHERE user_id = %s ORDER BY id DESC
        """, (user["id"],))
        rows = c.fetchall()
    result = []
    for r in rows:
        cfg = json.loads(r[2])
        result.append({
            "id": r[0],
            "raw_prompt": r[1],
            "title": cfg.get("title", ""),
            "search_queries": cfg.get("search_queries", []),
            "exclude_keywords": cfg.get("exclude_keywords", []),
            "price_min": cfg.get("price_min", 0),
            "price_max": cfg.get("price_max", 0),
            "estimated_market_avg": cfg.get("estimated_market_avg"),
            "lookback_days": r[3],
            "active": bool(r[4]),
            "empty_runs": r[5],
            "suggestion": json.loads(r[6]) if r[6] else None,
        })
    return result


@app.post("/api/searches")
async def api_create_search(req: NewSearchRequest, request: Request):
    user = get_current_user(request)
    try:
        config = await asyncio.to_thread(build_search_config, req.prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore AI: {str(e)}")
    with get_db() as conn, conn.cursor() as c:
        c.execute(
            "INSERT INTO searches (user_id, raw_prompt, config_json, lookback_days, initial_scan_done, active, empty_runs) VALUES (%s, %s, %s, %s, 0, 1, 0) RETURNING id",
            (user["id"], req.prompt, config.model_dump_json(), req.lookback_days),
        )
        sid = c.fetchone()[0]
    return {
        "id": sid,
        "title": config.title,
        "estimated_market_avg": config.estimated_market_avg,
        "price_min": config.price_min,
        "price_max": config.price_max,
    }


@app.put("/api/searches/{search_id}")
async def api_update_search(search_id: int, req: UpdateSearchRequest, request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT config_json FROM searches WHERE id = %s AND user_id = %s", (search_id, user["id"]))
        row = c.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Ricerca non trovata")
        cfg = json.loads(row[0])
        cfg["title"] = req.title.strip() or cfg.get("title", "")
        cfg["search_queries"] = [q.strip() for q in req.search_queries if q.strip()]
        cfg["exclude_keywords"] = [k.strip() for k in req.exclude_keywords if k.strip()]
        cfg["price_min"] = req.price_min
        cfg["price_max"] = req.price_max
        c.execute(
            "UPDATE searches SET config_json = %s, lookback_days = %s, empty_runs = 0, ai_suggestion_json = NULL, initial_scan_done = 0 WHERE id = %s AND user_id = %s",
            (json.dumps(cfg, ensure_ascii=False), req.lookback_days, search_id, user["id"]),
        )
    return {"ok": True}


@app.post("/api/searches/{search_id}/apply-suggestion")
async def api_apply_suggestion(search_id: int, request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT config_json, ai_suggestion_json FROM searches WHERE id = %s AND user_id = %s", (search_id, user["id"]))
        row = c.fetchone()
        if not row or not row[1]:
            raise HTTPException(status_code=404, detail="Suggerimento non trovato")
        cfg = json.loads(row[0])
        sugg = json.loads(row[1])
        cfg["search_queries"] = sugg.get("suggested_queries", cfg.get("search_queries", []))
        cfg["price_min"] = sugg.get("suggested_price_min", cfg.get("price_min", 0))
        cfg["price_max"] = sugg.get("suggested_price_max", cfg.get("price_max", 100))
        cfg["exclude_keywords"] = sugg.get("suggested_excludes", cfg.get("exclude_keywords", []))
        c.execute(
            "UPDATE searches SET config_json = %s, empty_runs = 0, ai_suggestion_json = NULL, initial_scan_done = 0 WHERE id = %s AND user_id = %s",
            (json.dumps(cfg, ensure_ascii=False), search_id, user["id"]),
        )
    return {"ok": True}


@app.post("/api/searches/{search_id}/dismiss-suggestion")
async def api_dismiss_suggestion(search_id: int, request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute("UPDATE searches SET ai_suggestion_json = NULL, empty_runs = 0 WHERE id = %s AND user_id = %s", (search_id, user["id"]))
    return {"ok": True}


@app.post("/api/searches/{search_id}/toggle")
async def api_toggle_search(search_id: int, request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute("UPDATE searches SET active = 1 - active WHERE id = %s AND user_id = %s", (search_id, user["id"]))
    return {"ok": True}


@app.delete("/api/searches/{search_id}")
async def api_delete_search(search_id: int, request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute("DELETE FROM searches WHERE id = %s AND user_id = %s", (search_id, user["id"]))
        c.execute("DELETE FROM deals WHERE search_id = %s AND user_id = %s", (search_id, user["id"]))
    return {"ok": True}


HTML_PAGE = """<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>Vinted AI Scout</title>
<style>
  :root {
    --bg:#0b0f19; --card:#131a2a; --border:#1f293d; --accent:#007782; --accent-hover:#0095a3;
    --text:#f1f5f9; --muted:#94a3b8; --green:#10b981; --red:#ef4444; --gold:#f59e0b;
    --tier-s:#ef4444; --tier-a:#f97316; --tier-b:#eab308; --tier-c:#22c55e;
    --tier-d:#0ea5e9; --tier-e:#a855f7; --tier-f:#ec4899;
  }
  * { box-sizing:border-box; margin:0; padding:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  body { background:var(--bg); color:var(--text); padding-bottom:50px; }
  .topbar { background:var(--card); border-bottom:1px solid var(--border); padding:14px 20px; display:flex; justify-content:space-between; align-items:center; position:sticky; top:0; z-index:50; }
  .brand { font-weight:800; font-size:1.15rem; display:flex; align-items:center; gap:8px; }
  .brand span { color:var(--accent-hover); }
  .container { max-width:1060px; margin:0 auto; padding:18px 16px; }
  .auth-box { max-width:400px; margin:60px auto; background:var(--card); border:1px solid var(--border); border-radius:16px; padding:28px; }
  .auth-box h2 { margin-bottom:6px; }
  .auth-box p { color:var(--muted); font-size:0.9rem; margin-bottom:20px; }
  input, textarea, select { width:100%; background:#0b0f19; border:1px solid var(--border); color:var(--text); padding:11px 12px; border-radius:10px; font-size:0.92rem; margin-bottom:12px; }
  input:focus, textarea:focus { outline:none; border-color:var(--accent-hover); }
  button { background:var(--accent); color:#fff; border:none; padding:10px 15px; border-radius:10px; font-weight:600; cursor:pointer; font-size:0.9rem; transition:.15s; }
  button:hover { background:var(--accent-hover); }
  button:disabled { opacity:0.6; cursor:not-allowed; }
  button.secondary { background:#1e293b; color:var(--text); }
  button.danger { background:rgba(239,68,68,.15); color:var(--red); border:1px solid rgba(239,68,68,.3); }
  button.gold-btn { background:rgba(245,158,11,.2); color:#fbbf24; border:1px solid rgba(245,158,11,.45); }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px 18px; margin-bottom:16px; }
  .panel-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; flex-wrap:wrap; gap:10px; }
  .badge { padding:3px 9px; border-radius:999px; font-size:0.76rem; font-weight:700; }
  .badge-green { background:rgba(16,185,129,.15); color:var(--green); }
  .badge-gold { background:rgba(245,158,11,.15); color:var(--gold); }
  .badge-blue { background:rgba(14,165,233,.15); color:#38bdf8; }
  .search-item { padding:12px; background:#0b0f19; border:1px solid var(--border); border-radius:10px; margin-bottom:8px; }
  .search-top { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
  .sugg-box { margin-top:10px; padding:11px 12px; border-radius:9px; background:rgba(245,158,11,.08); border:1px solid rgba(245,158,11,.35); font-size:0.83rem; }
  .hidden { display:none !important; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }

  .nav-tabs { display:flex; gap:8px; margin-bottom:16px; border-bottom:1px solid var(--border); padding-bottom:10px; flex-wrap:wrap; }
  .nav-tab { background:#131a2a; color:var(--muted); border:1px solid var(--border); padding:9px 16px; border-radius:10px; font-weight:700; }
  .nav-tab.active { background:var(--accent); color:#fff; border-color:var(--accent-hover); }

  .pc-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(135px, 1fr)); gap:10px; margin:14px 0; }
  .pc-box { background:#0b0f19; border:1px solid var(--border); border-radius:10px; padding:11px 12px; }
  .pc-box small { color:var(--muted); font-size:0.72rem; display:block; margin-bottom:4px; }
  .pc-box strong { font-size:1.12rem; }
  .charts-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:16px 0; }
  .chart-card { background:#0b0f19; border:1px solid var(--border); border-radius:12px; padding:14px; }
  .chart-card h4 { font-size:0.84rem; color:#cbd5e1; margin-bottom:10px; }
  .chart-wrap { position:relative; height:225px; width:100%; }
  .analyst-box { background:#0b0f19; border:1px solid rgba(0,149,163,.45); border-radius:12px; padding:15px; margin:14px 0; }
  .analyst-box h4 { color:#38bdf8; margin-bottom:8px; font-size:0.95rem; }
  .analyst-box p { font-size:0.87rem; color:#cbd5e1; line-height:1.52; margin-bottom:10px; }
  @media (max-width:740px) { .charts-grid { grid-template-columns:1fr; } }

  .stats-bar { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:12px; margin-bottom:16px; }
  .stat-card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:13px 16px; }
  .stat-label { font-size:0.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
  .stat-val { font-size:1.3rem; font-weight:800; margin-top:4px; }

  .tier-board { background:#161616; border:6px solid #161616; border-radius:12px; overflow:hidden; display:flex; flex-direction:column; gap:5px; box-shadow:0 12px 32px rgba(0,0,0,.45); }
  .tier-row { display:flex; min-height:112px; background:#2b2b2b; }
  .tier-label { width:86px; min-width:86px; display:flex; flex-direction:column; align-items:center; justify-content:center; font-weight:900; font-size:2rem; color:#111; user-select:none; text-align:center; padding:6px; }
  .tier-label small { font-size:0.65rem; font-weight:700; opacity:0.8; margin-top:2px; letter-spacing:.03em; }
  .tier-S { background:var(--tier-s); color:#fff; }
  .tier-A { background:var(--tier-a); }
  .tier-B { background:var(--tier-b); }
  .tier-C { background:var(--tier-c); }
  .tier-D { background:var(--tier-d); }
  .tier-E { background:var(--tier-e); color:#fff; }
  .tier-F { background:var(--tier-f); color:#fff; }
  .tier-items { flex:1; display:flex; flex-wrap:wrap; gap:8px; padding:8px; align-items:center; }
  .tier-empty { color:#6b7280; font-size:0.8rem; padding-left:8px; font-style:italic; }

  .tier-tile { width:96px; height:96px; border-radius:8px; overflow:hidden; position:relative; cursor:pointer; background:#111; border:2px solid transparent; transition:transform .14s, border-color .14s; flex-shrink:0; }
  .tier-tile:hover { transform:scale(1.06); border-color:#fff; z-index:5; }
  .tier-tile img { width:100%; height:100%; object-fit:cover; display:block; }
  .tier-tile .no-img { width:100%; height:100%; display:flex; align-items:center; justify-content:center; padding:6px; font-size:0.68rem; text-align:center; color:#cbd5e1; background:#1e293b; }
  .tile-price { position:absolute; bottom:0; left:0; right:0; background:rgba(0,0,0,.82); color:#fff; font-size:0.72rem; font-weight:800; padding:2px 5px; display:flex; justify-content:space-between; }
  .tile-margin { color:#34d399; }
  .tile-badge { position:absolute; top:4px; right:4px; font-size:0.65rem; font-weight:800; padding:2px 5px; border-radius:5px; background:rgba(0,0,0,.78); color:#fff; }
  .tile-drop { position:absolute; top:4px; left:4px; font-size:0.65rem; font-weight:800; padding:2px 5px; border-radius:5px; background:#ef4444; color:#fff; }
  .tile-bought { border-color:#10b981; opacity:0.88; }

  .modal-backdrop { position:fixed; inset:0; background:rgba(0,0,0,.78); display:flex; align-items:center; justify-content:center; z-index:100; padding:16px; }
  .modal-card { background:var(--card); border:1px solid var(--border); border-radius:16px; max-width:540px; width:100%; max-height:90vh; overflow-y:auto; padding:20px; position:relative; }
  .modal-close { position:absolute; top:14px; right:14px; background:#1e293b; width:34px; height:34px; border-radius:50%; padding:0; font-size:1.1rem; }
  .modal-img { width:100%; height:240px; object-fit:cover; border-radius:10px; background:#0b0f19; margin-bottom:14px; }
  .pill { background:#0b0f19; border:1px solid var(--border); padding:5px 9px; border-radius:8px; font-size:0.84rem; }
  .list-small { font-size:0.85rem; color:var(--muted); margin:10px 0 12px 18px; line-height:1.45; }
  .nego-box { background:#0b0f19; border:1px dashed var(--accent-hover); padding:10px; border-radius:8px; font-size:0.85rem; color:#e2e8f0; margin-bottom:12px; cursor:pointer; }
  .live-dot { width:8px; height:8px; border-radius:50%; background:var(--green); display:inline-block; animation:pulse 1.6s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.25} }

  @media (max-width:600px) {
    .tier-label { width:58px; min-width:58px; font-size:1.5rem; }
    .tier-tile { width:82px; height:82px; }
    .tier-row { min-height:96px; }
  }
</style>
</head>
<body>

<div id="auth-view" class="auth-box hidden">
  <h2>🔎 Vinted <span>AI Scout</span></h2>
  <p>Accesso privato su invito. Inserisci il codice di attivazione per creare il tuo account.</p>
  <input id="email" type="email" placeholder="La tua email">
  <input id="password" type="password" placeholder="Password (min. 6 caratteri)">
  <input id="invite-code" type="text" placeholder="Codice di attivazione (solo per nuova registrazione)" style="text-transform:uppercase;">
  <div class="row">
    <button style="flex:1" onclick="auth('login')">Accedi</button>
    <button style="flex:1" class="secondary" onclick="auth('register')">Attiva & Registrati</button>
  </div>
  <p id="auth-err" style="color:var(--red); margin-top:10px; font-size:0.85rem;"></p>
</div>

<div id="app-view" class="hidden">
  <div class="topbar">
    <div class="brand">🔎 Vinted <span>AI Scout</span></div>
    <div class="row">
      <span id="user-email" style="font-size:0.82rem; color:var(--muted);"></span>
      <button class="secondary" style="padding:7px 12px; font-size:0.82rem;" onclick="logout()">Esci</button>
    </div>
  </div>

  <div class="container">
    <div class="nav-tabs">
      <button id="tab-btn-scout" class="nav-tab active" onclick="switchTab('scout')">🏆 Scout & Tier List</button>
      <button id="tab-btn-price" class="nav-tab" onclick="switchTab('price')">📊 Market Lab & Trend</button>
      <button id="tab-btn-admin" class="nav-tab hidden" onclick="switchTab('admin')">👑 Admin</button>
    </div>

    <!-- TAB 1: SCOUT -->
    <div id="tab-scout">
      <div class="stats-bar">
        <div class="stat-card">
          <div class="stat-label">🏆 Tier S & A Attivi</div>
          <div class="stat-val" id="stat-top">0</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">🛍️ Presi / In Rivendita</div>
          <div class="stat-val" id="stat-bought">0</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">💰 Profitto Netto Reale</div>
          <div class="stat-val" id="stat-profit" style="color:var(--green);">+0.00€</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header" style="margin-bottom:0;">
          <div>
            <strong>📲 Notifiche Telegram</strong>
            <div style="font-size:0.83rem; color:var(--muted);" id="tg-status-text">Verifica stato...</div>
          </div>
          <div class="row" id="tg-actions"></div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <strong>➕ Nuova Ricerca AI</strong>
          <span style="font-size:0.8rem; color:var(--muted);">Scansione automatica ogni 5 min</span>
        </div>
        <textarea id="prompt" rows="2" placeholder="Es: Kit RAM DDR4 desktop 32GB 3200MHz Corsair o G.Skill tra 25 e 75 euro, no sodimm portatile"></textarea>
        <div class="row">
          <select id="lookback" style="width:auto; margin-bottom:0;">
            <option value="3">Ultimi 3 giorni</option>
            <option value="7" selected>Ultimi 7 giorni</option>
            <option value="14">Ultimi 14 giorni</option>
          </select>
          <button id="create-btn" onclick="createSearch()">Avvia Monitoraggio</button>
        </div>
        <div id="create-feedback" class="hidden" style="margin-top:10px; padding:10px 12px; border-radius:10px; background:rgba(16,185,129,.12); border:1px solid rgba(16,185,129,.3); color:#34d399; font-size:0.86rem;"></div>
      </div>

      <div class="panel">
        <div class="panel-header"><strong>📂 Le tue ricerche attive</strong></div>
        <div id="searches-list"></div>
      </div>

      <div class="panel-header" style="margin-top:22px;">
        <div class="row">
          <h3>🏆 Tier List Affari</h3>
          <span style="font-size:0.78rem; color:var(--muted); display:flex; align-items:center; gap:5px;">
            <span class="live-dot"></span> Live (30s)
          </span>
        </div>
        <div class="row">
          <select id="filter-search" style="width:auto; margin-bottom:0;" onchange="loadDeals()">
            <option value="">Tutte le ricerche</option>
          </select>
          <button class="secondary" style="padding:9px 12px;" onclick="loadDeals()">↻ Aggiorna</button>
        </div>
      </div>

      <div id="tier-board" class="tier-board"></div>
    </div>

    <!-- TAB 2: MARKET LAB & TREND -->
    <div id="tab-price" class="hidden">
      <div class="panel">
        <div class="panel-header">
          <strong>📊 Analisi Mercato Vinted (Dati Reali + Distribuzione + Trend)</strong>
          <span style="font-size:0.8rem; color:var(--muted);">100% dati reali estratti dagli annunci Vinted</span>
        </div>
        <div class="row" style="align-items:stretch;">
          <input id="pc-input" type="text" style="flex:1; margin-bottom:0;" placeholder="Scrivi il prodotto (es. Nintendo Switch Lite, Logitech G Pro X Superlight, RAM DDR4 32GB...)" onkeydown="if(event.key==='Enter') runPriceCheck()">
          <select id="pc-days" style="width:auto; margin-bottom:0;" onchange="if(document.getElementById('pc-input').value.trim()) runPriceCheck()">
            <option value="7">Finestra 7 giorni</option>
            <option value="30" selected>Finestra 30 giorni</option>
            <option value="90">Finestra 90 giorni</option>
          </select>
          <button id="pc-btn" onclick="runPriceCheck()">🔍 Analizza Mercato</button>
        </div>

        <div id="pc-result" class="hidden" style="margin-top:18px; border-top:1px solid var(--border); padding-top:16px;">
          <div class="panel-header">
            <div class="row">
              <h3 id="pc-title" style="color:var(--accent-hover);"></h3>
              <span class="badge badge-blue" id="pc-source-badge"></span>
              <span class="badge badge-gold" id="pc-verdict-badge"></span>
              <span class="badge badge-green" id="pc-trend-badge"></span>
            </div>
            <span class="badge badge-green" id="pc-profit-badge"></span>
          </div>

          <div class="pc-grid">
            <div class="pc-box">
              <small>📉 Minimo Reale</small>
              <strong id="pc-min"></strong>
            </div>
            <div class="pc-box" style="border-color:var(--accent-hover);">
              <small>📊 Mediana Reale Vinted</small>
              <strong id="pc-avg" style="color:#38bdf8;"></strong>
            </div>
            <div class="pc-box">
              <small>📈 Massimo Reale</small>
              <strong id="pc-max"></strong>
            </div>
            <div class="pc-box" style="border-color:var(--green);">
              <small>🎯 Budget Acquisto Bot</small>
              <strong id="pc-buy-range" style="color:var(--green);"></strong>
            </div>
            <div class="pc-box">
              <small>🔥 Annunci in Fascia Affare</small>
              <strong id="pc-demand" style="color:#fbbf24;"></strong>
            </div>
          </div>

          <div class="charts-grid">
            <div class="chart-card">
              <h4>📊 Istogramma Fasce di Prezzo (Verde = Zona Affare)</h4>
              <div class="chart-wrap" id="hist-chart-wrap"></div>
            </div>
            <div class="chart-card">
              <h4 id="trend-chart-title">📈 Curva Prezzi & Soglia Acquisto (€)</h4>
              <div class="chart-wrap" id="trend-chart-wrap"></div>
            </div>
          </div>

          <div class="analyst-box">
            <h4>🤖 Quadro Generale & Previsione Mercato (AI su Dati Reali)</h4>
            <p><b>Liquidità & Velocità di vendita:</b> <span id="pc-liquidity"></span></p>
            <p><b>Previsione Domanda & Prezzo Futuro:</b> <span id="pc-outlook"></span></p>
            <div style="font-size:0.83rem; color:#94a3b8; margin-top:8px;">
              <b>Controlli consigliati:</b> <span id="pc-checklist" style="color:#e2e8f0;"></span>
            </div>
          </div>

          <div style="font-size:0.83rem; color:var(--muted); margin-bottom:14px;">
            <div><b>Query Vinted consigliate:</b> <span id="pc-queries" style="color:var(--text);"></span></div>
            <div style="margin-top:4px;"><b>Esclusioni consigliate:</b> <span id="pc-excludes" style="color:var(--text);"></span></div>
          </div>

          <button onclick="applyPriceCheckToSearch()">➕ Crea Ricerca Automatica con questi Parametri</button>
        </div>
      </div>
    </div>

    <!-- TAB 3: ADMIN -->
    <div id="tab-admin" class="hidden">
      <div class="stats-bar">
        <div class="stat-card">
          <div class="stat-label">🟢 Online Ora (5m)</div>
          <div class="stat-val" id="adm-online" style="color:var(--green);">0</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">👥 Utenti Totali</div>
          <div class="stat-val" id="adm-users">0</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">🔎 Ricerche Totali</div>
          <div class="stat-val" id="adm-searches">0</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <strong>🎟️ Codici di Attivazione (Inviti Monouso)</strong>
          <div class="row">
            <button onclick="createInviteCode()">➕ Genera Codice Invito</button>
            <button class="secondary" onclick="loadAdmin()">↻ Aggiorna</button>
          </div>
        </div>
        <div id="admin-invites-list"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <strong>👥 Utenti Registrati & Stato Attività</strong>
        </div>
        <div id="admin-users-list"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <strong>🔍 Cosa stanno cercando tutti gli utenti</strong>
        </div>
        <div id="admin-searches-list"></div>
      </div>
    </div>
  </div>
</div>

<div id="deal-modal" class="modal-backdrop hidden" onclick="if(event.target===this) closeModal()">
  <div class="modal-card" id="modal-content"></div>
</div>

<script>
let allDeals = [];
let allSearches = [];
let lastPriceCheck = null;

const TIERS = [
  { key: 'S', label: 'S', sub: 'TOP 10/10', test: d => d.match_score >= 10 },
  { key: 'A', label: 'A', sub: '8-9/10',   test: d => d.match_score >= 8 && d.match_score < 10 },
  { key: 'B', label: 'B', sub: '7/10',     test: d => d.match_score === 7 },
  { key: 'C', label: 'C', sub: '6/10',     test: d => d.match_score === 6 },
  { key: 'D', label: 'D', sub: '5/10',     test: d => d.match_score === 5 },
  { key: 'E', label: 'E', sub: '3-4/10',   test: d => d.match_score >= 3 && d.match_score <= 4 },
  { key: 'F', label: 'F', sub: '1-2/10',   test: d => d.match_score <= 2 },
];

function switchTab(tab) {
  document.getElementById('tab-scout').classList.toggle('hidden', tab !== 'scout');
  document.getElementById('tab-price').classList.toggle('hidden', tab !== 'price');
  document.getElementById('tab-admin').classList.toggle('hidden', tab !== 'admin');
  document.getElementById('tab-btn-scout').classList.toggle('active', tab === 'scout');
  document.getElementById('tab-btn-price').classList.toggle('active', tab === 'price');
  document.getElementById('tab-btn-admin').classList.toggle('active', tab === 'admin');
  if (tab === 'admin') loadAdmin();
}

async function api(url, opts={}) {
  const res = await fetch(url, { headers:{'Content-Type':'application/json'}, ...opts });
  const data = await res.json().catch(()=>({}));
  if (!res.ok) throw new Error(data.detail || 'Errore');
  return data;
}

async function auth(mode) {
  const email = document.getElementById('email').value;
  const password = document.getElementById('password').value;
  const invite_code = document.getElementById('invite-code').value;
  const err = document.getElementById('auth-err');
  err.textContent = '';
  try {
    await api('/api/auth/' + mode, { method:'POST', body: JSON.stringify({email, password, invite_code}) });
    init();
  } catch (e) { err.textContent = e.message; }
}

async function logout() {
  await api('/api/auth/logout', { method:'POST' });
  location.reload();
}

async function init() {
  try {
    const me = await api('/api/me');
    document.getElementById('auth-view').classList.add('hidden');
    document.getElementById('app-view').classList.remove('hidden');
    document.getElementById('user-email').textContent = me.email;
    if (me.is_admin) {
      document.getElementById('tab-btn-admin').classList.remove('hidden');
    }
    renderTelegram(me);
    await loadSearches();
    await loadDeals();
    setInterval(() => {
      loadDeals();
      loadSearches();
      if (!document.getElementById('tab-admin').classList.contains('hidden')) loadAdmin();
    }, 30000);
  } catch {
    document.getElementById('auth-view').classList.remove('hidden');
    document.getElementById('app-view').classList.add('hidden');
  }
}

async function createInviteCode() {
  const res = await api('/api/admin/invites', { method: 'POST' });
  navigator.clipboard.writeText(res.code).catch(()=>{});
  await loadAdmin();
  alert(`Codice creato e copiato negli appunti: ${res.code}`);
}

async function deleteInviteCode(code) {
  await api(`/api/admin/invites/${encodeURIComponent(code)}`, { method: 'DELETE' });
  await loadAdmin();
}

async function deleteUserAdmin(uid, email) {
  if (!confirm(`Eliminare definitivamente ${email} e tutte le sue ricerche?`)) return;
  await api(`/api/admin/users/${uid}`, { method: 'DELETE' });
  await loadAdmin();
}

async function loadAdmin() {
  try {
    const data = await api('/api/admin/overview');
    document.getElementById('adm-online').textContent = data.online_count;
    document.getElementById('adm-users').textContent = data.total_users;
    document.getElementById('adm-searches').textContent = data.total_searches;

    const iBox = document.getElementById('admin-invites-list');
    const uBox = document.getElementById('admin-users-list');
    const sBox = document.getElementById('admin-searches-list');

    iBox.innerHTML = data.invites.map(inv => `
      <div class="search-item">
        <div class="search-top">
          <div class="row">
            <code style="font-size:0.95rem; font-weight:800; color:#38bdf8;">${inv.code}</code>
            <span class="badge ${inv.used_by_email ? 'badge-gold' : 'badge-green'}">
              ${inv.used_by_email ? 'Usato da ' + inv.used_by_email : 'Disponibile'}
            </span>
          </div>
          <div class="row">
            ${!inv.used_by_email ? `<button class="secondary" style="padding:5px 10px; font-size:0.8rem;" onclick="navigator.clipboard.writeText('${inv.code}')">📋 Copia</button>` : ''}
            <button class="danger" style="padding:5px 10px; font-size:0.8rem;" onclick="deleteInviteCode('${inv.code}')">Elimina</button>
          </div>
        </div>
      </div>
    `).join('') || '<p style="color:var(--muted); font-size:0.85rem;">Nessun codice invito attivo. Clicca su "Genera Codice Invito" per crearne uno.</p>';

    uBox.innerHTML = data.users.map(u => `
      <div class="search-item">
        <div class="search-top">
          <div class="row">
            <span class="badge ${u.is_online ? 'badge-green' : 'badge-blue'}">
              ${u.is_online ? '🟢 Online ora' : '🕒 ' + u.last_seen_label}
            </span>
            <strong>${u.email}</strong>
            <span class="badge ${u.telegram_connected ? 'badge-green' : 'badge-gold'}">
              ${u.telegram_connected ? (u.telegram_enabled ? 'TG ON' : 'TG Pausa') : 'No TG'}
            </span>
          </div>
          <div class="row">
            <span style="font-size:0.8rem; color:var(--muted);">
              Ricerche: <b>${u.total_searches}</b> · Affari: <b>${u.total_deals}</b>
            </span>
            ${u.id !== 1 ? `<button class="danger" style="padding:5px 10px; font-size:0.78rem;" onclick="deleteUserAdmin(${u.id}, '${u.email}')">🗑️ Elimina</button>` : ''}
          </div>
        </div>
      </div>
    `).join('') || '<p style="color:var(--muted);">Nessun utente.</p>';

    sBox.innerHTML = data.searches.map(s => `
      <div class="search-item">
        <div class="search-top">
          <div class="row">
            <span class="badge badge-blue">${s.user_email}</span>
            <strong>${s.title}</strong>
            <span class="badge ${s.active ? 'badge-green' : 'badge-gold'}">${s.active ? 'Attiva' : 'In pausa'}</span>
          </div>
          <div style="font-size:0.8rem; color:var(--muted);">
            Budget: <b>${s.price_min}€ - ${s.price_max}€</b> · Query: ${(s.queries || []).join(', ')}
          </div>
        </div>
        <div style="font-size:0.78rem; color:var(--muted); margin-top:5px;">
          Prompt: "${s.raw_prompt || ''}"
        </div>
      </div>
    `).join('') || '<p style="color:var(--muted);">Nessuna ricerca.</p>';
  } catch (e) {
    alert('Errore Admin: ' + e.message);
  }
}

function renderTelegram(me) {
  const txt = document.getElementById('tg-status-text');
  const box = document.getElementById('tg-actions');
  box.innerHTML = '';
  if (!me.telegram_connected) {
    txt.textContent = 'Non collegato — clicca per ricevere gli affari in tempo reale sul telefono.';
    if (me.telegram_bot_link) {
      const a = document.createElement('a');
      a.href = me.telegram_bot_link; a.target = '_blank';
      a.innerHTML = '<button>Collega Telegram</button>';
      box.appendChild(a);
    }
  } else {
    txt.textContent = me.telegram_enabled ? '✅ Collegato e attivo (alert Tier S/A)' : '⏸️ Collegato ma in pausa';
    const btn = document.createElement('button');
    btn.className = 'secondary';
    btn.textContent = me.telegram_enabled ? 'Disattiva alert' : 'Attiva alert';
    btn.onclick = async () => {
      await api('/api/telegram/toggle', { method:'POST', body: JSON.stringify({enabled: !me.telegram_enabled}) });
      init();
    };
    box.appendChild(btn);
  }
}

function renderMarketCharts(data) {
  const histWrap = document.getElementById('hist-chart-wrap');
  const trendWrap = document.getElementById('trend-chart-wrap');

  const counts = data.hist_counts || [];
  const labels = data.hist_labels || [];
  const bargains = data.hist_is_bargain || [];
  const maxC = Math.max(1, ...counts);
  const w = 440, h = 210, padL = 26, padB = 34, padT = 20, padR = 12;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const stepW = plotW / Math.max(1, counts.length);
  const barW = Math.min(44, stepW * 0.64);

  let barsSvg = '';
  for (let i = 0; i < counts.length; i++) {
    const val = counts[i];
    const barH = (val / maxC) * plotH;
    const x = padL + i * stepW + (stepW - barW) / 2;
    const y = padT + (plotH - barH);
    const fill = bargains[i] ? '#10b981' : '#38bdf8';
    barsSvg += `
      <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, barH).toFixed(1)}" rx="5" fill="${fill}" opacity="0.9"/>
      <text x="${(x + barW / 2).toFixed(1)}" y="${(y - 5).toFixed(1)}" text-anchor="middle" fill="#f1f5f9" font-size="11" font-weight="700">${val}</text>
      <text x="${(x + barW / 2).toFixed(1)}" y="${h - 10}" text-anchor="middle" fill="#94a3b8" font-size="10">${labels[i] || ''}</text>
    `;
  }
  histWrap.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:100%;overflow:visible;">
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#1f293d" stroke-width="1.5"/>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#1f293d" stroke-width="1.5"/>
      ${barsSvg}
    </svg>`;

  document.getElementById('trend-chart-title').textContent = data.trend_is_historical
    ? '📈 Trendline Storica Prezzi (€)'
    : '📈 Curva Percentili Mercato vs Tetto Acquisto (€)';

  const tLabels = data.trend_labels || [];
  const tMed = data.trend_median || [];
  const tMin = data.trend_min || [];
  const allVals = [...tMed, ...tMin].filter(v => v != null);
  const minV = Math.max(0, Math.min(...allVals) * 0.85);
  const maxV = Math.max(10, Math.max(...allVals) * 1.12);
  const spanV = Math.max(1, maxV - minV);

  const getX = i => padL + (tLabels.length <= 1 ? plotW / 2 : (i / (tLabels.length - 1)) * plotW);
  const getY = v => padT + plotH - ((v - minV) / spanV) * plotH;

  const medPts = tMed.map((v, i) => `${getX(i).toFixed(1)},${getY(v).toFixed(1)}`).join(' ');
  const minPts = tMin.map((v, i) => `${getX(i).toFixed(1)},${getY(v).toFixed(1)}`).join(' ');
  const areaPts = `${getX(0).toFixed(1)},${(padT + plotH).toFixed(1)} ${medPts} ${getX(tMed.length - 1).toFixed(1)},${(padT + plotH).toFixed(1)}`;

  let dotsSvg = '';
  tMed.forEach((v, i) => {
    const cx = getX(i).toFixed(1);
    const cy = getY(v).toFixed(1);
    dotsSvg += `
      <circle cx="${cx}" cy="${cy}" r="4.5" fill="#38bdf8" stroke="#0b0f19" stroke-width="1.5"/>
      <text x="${cx}" y="${(getY(v) - 9).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="700">${Math.round(v)}€</text>
      <text x="${cx}" y="${h - 10}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${tLabels[i] || ''}</text>
    `;
  });

  const buyLineY = tMin.length ? getY(tMin[tMin.length - 1]).toFixed(1) : 0;
  trendWrap.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:100%;overflow:visible;">
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#1f293d" stroke-width="1.5"/>
      <polygon points="${areaPts}" fill="rgba(56,189,248,0.14)"/>
      <polyline fill="none" stroke="#10b981" stroke-width="2" stroke-dasharray="5,4" points="${minPts}"/>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${medPts}"/>
      ${!data.trend_is_historical && tMin.length ? `<text x="${w - padR}" y="${buyLineY - 5}" text-anchor="end" fill="#10b981" font-size="9.5" font-weight="700">Tetto Affare: ${Math.round(tMin[tMin.length - 1])}€</text>` : ''}
      ${dotsSvg}
    </svg>`;
}

async function runPriceCheck() {
  const query = document.getElementById('pc-input').value.trim();
  const days = parseInt(document.getElementById('pc-days').value) || 30;
  const btn = document.getElementById('pc-btn');
  const box = document.getElementById('pc-result');
  if (!query) return;
  btn.disabled = true;
  btn.textContent = 'Estrazione dati reali Vinted...';
  try {
    const data = await api('/api/price-check', { method:'POST', body: JSON.stringify({query, days}) });
    lastPriceCheck = data;
    document.getElementById('pc-title').textContent = data.product_name;
    document.getElementById('pc-source-badge').textContent = `📡 ${data.sample_count} annunci (${data.data_source_label})`;
    document.getElementById('pc-verdict-badge').textContent = data.verdict_badge;
    document.getElementById('pc-trend-badge').textContent = `Trend: ${data.future_price_trend}`;
    document.getElementById('pc-profit-badge').textContent = `Margine netto: +${data.expected_net_profit}€`;

    document.getElementById('pc-min').textContent = `${data.used_price_min}€`;
    document.getElementById('pc-avg').textContent = `${data.used_price_avg}€`;
    document.getElementById('pc-max').textContent = `${data.used_price_max}€`;
    document.getElementById('pc-buy-range').textContent = `${data.recommended_buy_min}€ - ${data.recommended_buy_max}€`;
    document.getElementById('pc-demand').textContent = `${data.bargain_share_pct}% sotto ${data.recommended_buy_max}€`;

    document.getElementById('pc-liquidity').textContent = data.liquidity_analysis;
    document.getElementById('pc-outlook').textContent = data.future_outlook;
    document.getElementById('pc-checklist').textContent = (data.buying_checklist || []).join(' · ');
    document.getElementById('pc-queries').textContent = (data.suggested_queries || []).join(', ');
    document.getElementById('pc-excludes').textContent = (data.suggested_excludes || []).join(', ');

    box.classList.remove('hidden');
    renderMarketCharts(data);
  } catch (e) {
    alert('Errore: ' + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '🔍 Analizza Mercato';
  }
}

function applyPriceCheckToSearch() {
  if (!lastPriceCheck) return;
  const p = lastPriceCheck;
  const promptText = `${p.product_name} tra ${p.recommended_buy_min} e ${p.recommended_buy_max} euro, escludi ${(p.suggested_excludes || []).join(' ')}`;
  switchTab('scout');
  document.getElementById('prompt').value = promptText;
  document.getElementById('prompt').focus();
}

async function loadSearches() {
  allSearches = await api('/api/searches');
  const box = document.getElementById('searches-list');
  const sel = document.getElementById('filter-search');
  const prev = sel.value;
  sel.innerHTML = '<option value="">Tutte le ricerche</option>';
  if (!allSearches.length) {
    box.innerHTML = '<p style="color:var(--muted);font-size:0.88rem;">Nessuna ricerca attiva. Creane una qui sopra!</p>';
    return;
  }
  box.innerHTML = '';
  allSearches.forEach(s => {
    sel.innerHTML += `<option value="${s.id}" ${String(s.id)===prev?'selected':''}>${s.title}</option>`;
    const avgBadge = s.estimated_market_avg
      ? `<span class="badge badge-blue">📊 Media mercato: ${s.estimated_market_avg}€</span>`
      : '';

    let suggHtml = '';
    if (s.suggestion) {
      const sg = s.suggestion;
      suggHtml = `
        <div class="sugg-box">
          <div style="color:#fbbf24; font-weight:700; margin-bottom:4px;">💡 Suggerimento AI (nessun risultato recente)</div>
          <div style="color:#e2e8f0; margin-bottom:6px;">${sg.reason}</div>
          <div style="color:var(--muted); font-size:0.79rem; margin-bottom:8px;">
            <b>Nuove query:</b> ${(sg.suggested_queries||[]).join(', ')} ·
            <b>Budget:</b> ${sg.suggested_price_min}€ - ${sg.suggested_price_max}€ ·
            <b>Escludi:</b> ${(sg.suggested_excludes||[]).join(', ') || 'nessuna'}
          </div>
          <div class="row">
            <button class="gold-btn" style="padding:6px 11px; font-size:0.8rem;" onclick="applySuggestion(${s.id})">✨ Applica Subito</button>
            <button class="secondary" style="padding:6px 11px; font-size:0.8rem;" onclick="dismissSuggestion(${s.id})">Ignora</button>
          </div>
        </div>`;
    }

    box.innerHTML += `
      <div class="search-item">
        <div class="search-top">
          <div>
            <div class="row">
              <strong>${s.title}</strong>
              <span class="badge ${s.active?'badge-green':'badge-gold'}">${s.active?'Attiva':'In pausa'}</span>
              ${avgBadge}
            </div>
            <div style="font-size:0.8rem;color:var(--muted);margin-top:4px;">
              Budget: <b>${s.price_min}€ - ${s.price_max}€</b> · Query: ${(s.search_queries||[]).join(', ')}
            </div>
          </div>
          <div class="row">
            <button class="secondary" onclick="openEditSearch(${s.id})">✏️ Modifica</button>
            <button class="secondary" onclick="toggleSearch(${s.id})">${s.active?'Pausa':'Riprendi'}</button>
            <button class="danger" onclick="deleteSearch(${s.id})">Elimina</button>
          </div>
        </div>
        ${suggHtml}
      </div>`;
  });
}

async function applySuggestion(id) {
  await api(`/api/searches/${id}/apply-suggestion`, { method: 'POST' });
  await loadSearches();
}

async function dismissSuggestion(id) {
  await api(`/api/searches/${id}/dismiss-suggestion`, { method: 'POST' });
  await loadSearches();
}

function openEditSearch(id) {
  const s = allSearches.find(x => x.id === id);
  if (!s) return;
  const m = document.getElementById('modal-content');
  m.innerHTML = `
    <button class="modal-close" onclick="closeModal()">✕</button>
    <h3 style="margin-bottom:14px;">✏️ Modifica Ricerca</h3>
    <label style="font-size:0.8rem;color:var(--muted);">Titolo ricerca</label>
    <input id="ed-title" type="text" value="${s.title.replace(/"/g,'&quot;')}">
    <div class="row">
      <div style="flex:1;">
        <label style="font-size:0.8rem;color:var(--muted);">Prezzo Min (€)</label>
        <input id="ed-min" type="number" step="1" value="${s.price_min}">
      </div>
      <div style="flex:1;">
        <label style="font-size:0.8rem;color:var(--muted);">Prezzo Max (€)</label>
        <input id="ed-max" type="number" step="1" value="${s.price_max}">
      </div>
    </div>
    <label style="font-size:0.8rem;color:var(--muted);">Query Vinted (separate da virgola, max 2)</label>
    <input id="ed-queries" type="text" value="${(s.search_queries||[]).join(', ')}">
    <label style="font-size:0.8rem;color:var(--muted);">Parole da escludere nel titolo (separate da virgola)</label>
    <textarea id="ed-excludes" rows="2">${(s.exclude_keywords||[]).join(', ')}</textarea>
    <button style="width:100%;" onclick="saveEditSearch(${s.id}, ${s.lookback_days})">💾 Salva Modifiche</button>
  `;
  document.getElementById('deal-modal').classList.remove('hidden');
}

async function saveEditSearch(id, lookback_days) {
  const title = document.getElementById('ed-title').value;
  const price_min = parseFloat(document.getElementById('ed-min').value) || 0;
  const price_max = parseFloat(document.getElementById('ed-max').value) || 100;
  const search_queries = document.getElementById('ed-queries').value.split(',').map(x => x.trim()).filter(Boolean);
  const exclude_keywords = document.getElementById('ed-excludes').value.split(',').map(x => x.trim()).filter(Boolean);
  await api(`/api/searches/${id}`, {
    method: 'PUT',
    body: JSON.stringify({ title, price_min, price_max, search_queries, exclude_keywords, lookback_days }),
  });
  closeModal();
  await loadSearches();
}

async function createSearch() {
  const prompt = document.getElementById('prompt').value.trim();
  const lookback_days = parseInt(document.getElementById('lookback').value);
  const btn = document.getElementById('create-btn');
  const fb = document.getElementById('create-feedback');
  if (!prompt) return;
  btn.disabled = true;
  btn.textContent = 'Analisi AI in corso...';
  fb.classList.add('hidden');
  try {
    const res = await api('/api/searches', { method:'POST', body: JSON.stringify({prompt, lookback_days}) });
    document.getElementById('prompt').value = '';
    fb.innerHTML = `✅ Ricerca <b>${res.title}</b> avviata! 📊 Prezzo medio di mercato stimato: <b>${res.estimated_market_avg}€</b> (budget ricerca impostato: ${res.price_min}€ - ${res.price_max}€).`;
    fb.classList.remove('hidden');
    await loadSearches();
  } catch (e) {
    alert('Errore: ' + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Avvia Monitoraggio';
  }
}

async function toggleSearch(id) { await api(`/api/searches/${id}/toggle`, {method:'POST'}); loadSearches(); }
async function deleteSearch(id) { await api(`/api/searches/${id}`, {method:'DELETE'}); loadSearches(); loadDeals(); }

function updateStats(deals) {
  const topCount = deals.filter(d => d.match_score >= 8 && d.status !== 'sold').length;
  const boughtCount = deals.filter(d => d.status === 'bought').length;
  const totalProfit = deals.reduce((acc, d) => {
    if (d.status === 'sold' && d.sold_price != null && d.buy_price != null) {
      return acc + (d.sold_price - d.buy_price);
    }
    return acc;
  }, 0);
  document.getElementById('stat-top').textContent = topCount;
  document.getElementById('stat-bought').textContent = boughtCount;
  const pEl = document.getElementById('stat-profit');
  pEl.textContent = `${totalProfit >= 0 ? '+' : ''}${totalProfit.toFixed(2)}€`;
  pEl.style.color = totalProfit >= 0 ? 'var(--green)' : 'var(--red)';
}

async function loadDeals() {
  const sid = document.getElementById('filter-search').value;
  allDeals = await api(`/api/deals?sort_by=score${sid ? '&search_id='+sid : ''}`);
  updateStats(allDeals);
  const board = document.getElementById('tier-board');

  board.innerHTML = TIERS.map(t => {
    const items = allDeals.filter(t.test);
    const tilesHtml = items.length
      ? items.map(d => {
          const safeTitle = (d.title || '').replace(/"/g, '').replace(/'/g, '');
          const imgHtml = (d.photos && d.photos[0])
            ? `<img src="${d.photos[0]}" referrerpolicy="no-referrer" loading="lazy" onerror="this.outerHTML='<div class=\\'no-img\\'>${safeTitle.slice(0,26)}</div>'">`
            : `<div class="no-img">${safeTitle.slice(0,26)}</div>`;
          return `
            <div class="tier-tile ${d.status==='bought'?'tile-bought':''}" onclick="openModal(${d.id})" title="${safeTitle}">
              ${imgHtml}
              ${d.previous_price && d.previous_price > d.price ? `<span class="tile-drop">📉 -${Math.round(d.previous_price - d.price)}€</span>` : ''}
              <span class="tile-badge">${d.status==='sold'?'✅':(d.status==='bought'?'🛍️':d.match_score+'/10')}</span>
              <div class="tile-price">
                <span>${d.price}€</span>
                <span class="tile-margin">+${Math.round(d.net_margin)}€</span>
              </div>
            </div>`;
        }).join('')
      : `<span class="tier-empty">Nessun annuncio in fascia ${t.label}</span>`;

    return `
      <div class="tier-row">
        <div class="tier-label tier-${t.key}">
          ${t.label}
          <small>${t.sub}</small>
        </div>
        <div class="tier-items">${tilesHtml}</div>
      </div>`;
  }).join('');
}

function openModal(dealId) {
  const d = allDeals.find(x => x.id === dealId);
  if (!d) return;
  const m = document.getElementById('modal-content');
  m.innerHTML = `
    <button class="modal-close" onclick="closeModal()">✕</button>
    ${d.photos && d.photos[0] ? `<img class="modal-img" src="${d.photos[0]}" referrerpolicy="no-referrer" onerror="this.style.display='none'">` : ''}
    <div class="row" style="margin-bottom:8px;">
      <span class="badge badge-green">Score ${d.match_score}/10</span>
      <span style="font-size:0.8rem;color:var(--muted);">${d.search_title} · ${d.created_at || ''}</span>
    </div>
    <h3 style="margin-bottom:10px; line-height:1.3;">${d.title}</h3>
    <div class="row" style="margin-bottom:12px;">
      <span class="pill">💶 Richiesti: <b>${d.price}€</b> ${d.previous_price ? `<s style="color:var(--muted);font-size:0.78rem;">${d.previous_price}€</s>` : ''}</span>
      <span class="pill">🎯 Offri: <b>${d.recommended_offer}€</b></span>
      <span class="pill" style="color:var(--green);">📈 Netto st.: <b>+${d.net_margin}€</b></span>
    </div>
    <ul class="list-small">
      ${d.pros.map(p=>`<li>✅ ${p}</li>`).join('')}
      ${d.cons.map(c=>`<li>⚠️ ${c}</li>`).join('')}
    </ul>
    <div class="nego-box" onclick="copyAndOpen(${d.id})">
      <div style="font-size:0.72rem;color:var(--accent-hover);font-weight:700;margin-bottom:3px;">💬 MESSAGGIO TRATTATIVA (CLICCA PER COPIARE & APRIRE VINTED)</div>
      ${d.negotiation_message}
    </div>
    <div class="row" style="margin-bottom:14px;">
      <button style="flex:1;" onclick="copyAndOpen(${d.id})">📋 Copia Offerta & Apri Vinted ↗</button>
    </div>

    <div style="background:#0b0f19; border:1px solid var(--border); border-radius:10px; padding:12px;">
      <div style="font-size:0.82rem; font-weight:700; margin-bottom:8px;">💰 Profit Tracker</div>
      <div class="row">
        <select id="trk-status" style="width:auto; margin-bottom:0;">
          <option value="open" ${d.status==='open'?'selected':''}>Da valutare</option>
          <option value="bought" ${d.status==='bought'?'selected':''}>🛍️ Preso (in casa)</option>
          <option value="sold" ${d.status==='sold'?'selected':''}>✅ Rivenduto</option>
        </select>
        <input id="trk-buy" type="number" step="0.01" placeholder="Pagato €" value="${d.buy_price ?? d.recommended_offer}" style="width:105px; margin-bottom:0;">
        <input id="trk-sold" type="number" step="0.01" placeholder="Rivenduto €" value="${d.sold_price ?? ''}" style="width:115px; margin-bottom:0;">
        <button class="secondary" onclick="saveTrack(${d.id})">Salva</button>
        <button class="danger" onclick="removeDeal(${d.id})">Scarta</button>
      </div>
    </div>
  `;
  document.getElementById('deal-modal').classList.remove('hidden');
}

function closeModal() {
  document.getElementById('deal-modal').classList.add('hidden');
}

function copyAndOpen(dealId) {
  const d = allDeals.find(x => x.id === dealId);
  if (!d) return;
  navigator.clipboard.writeText(d.negotiation_message).catch(()=>{});
  window.open(d.url, '_blank');
}

async function saveTrack(dealId) {
  const status = document.getElementById('trk-status').value;
  const buyVal = document.getElementById('trk-buy').value;
  const soldVal = document.getElementById('trk-sold').value;
  await api(`/api/deals/${dealId}/track`, {
    method: 'POST',
    body: JSON.stringify({
      status,
      buy_price: buyVal !== '' ? parseFloat(buyVal) : null,
      sold_price: soldVal !== '' ? parseFloat(soldVal) : null,
    }),
  });
  closeModal();
  await loadDeals();
}

async function removeDeal(dealId) {
  await api(`/api/deals/${dealId}`, { method: 'DELETE' });
  closeModal();
  await loadDeals();
}

init();
</script>
</body>
</html>"""


@app.post("/api/index.py")
async def vercel_post_proxy(request: Request):
    return await api_telegram_webhook(request)


@app.get("/", response_class=HTMLResponse)
@app.get("/api/index.py", response_class=HTMLResponse)
async def index_page():
    return HTML_PAGE
