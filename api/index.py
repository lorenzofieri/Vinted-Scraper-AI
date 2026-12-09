import asyncio
import hashlib
import hmac
import json
import os
import secrets
from datetime import datetime
from typing import List, Optional

import psycopg
import requests
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_BOT_USERNAME = (os.environ.get("TELEGRAM_BOT_USERNAME", "") or "VintedScraperAIbot").strip().lstrip("@")
SECRET_KEY = os.environ.get("SECRET_KEY", "vinted-ai-scout-secret-2026")

ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
MODEL_ID = "gemini-3.5-flash-lite"


def get_db():
    return psycopg.connect(DATABASE_URL, autocommit=True)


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
    exclude_keywords: List[str]
    vision_checklist: List[str]


class AuthRequest(BaseModel):
    email: str
    password: str


class NewSearchRequest(BaseModel):
    prompt: str
    lookback_days: int = 7


class TelegramToggleRequest(BaseModel):
    enabled: bool


def get_current_user(request: Request) -> dict:
    ensure_db()
    token = request.cookies.get("session_token")
    user_id = verify_session_token(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Non autenticato")

    with get_db() as conn, conn.cursor() as c:
        c.execute(
            "SELECT id, email, telegram_chat_id, telegram_enabled, telegram_link_code FROM users WHERE id = %s",
            (user_id,),
        )
        row = c.fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="Utente non trovato")

    return {
        "id": row[0],
        "email": row[1],
        "telegram_connected": row[2] is not None,
        "telegram_enabled": bool(row[3]),
        "telegram_link_code": row[4],
    }


def build_search_config(user_prompt: str) -> SearchConfig:
    prompt = f"""
    Trasforma questa richiesta utente di ricerca usato su Vinted in una configurazione operativa strutturata.
    REGOLE:
- 'search_queries': max 2 query generiche e semplici (es. 'nintendo switch').
- 'exclude_keywords': varianti sbagliate da escludere nel titolo (es. 'lite', 'oled', 'solo scatola', 'rotta').
- 'price_min': se non indicato imposta un minimo ragionevole (es. 20).
    Richiesta utente: "{user_prompt}"
    """
    response = ai_client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SearchConfig,
            temperature=0.2,
        ),
    )
    return SearchConfig.model_validate_json(response.text)


app = FastAPI(title="Vinted AI Scout")


@app.post("/api/auth/register")
async def api_register(req: AuthRequest, response: Response):
    ensure_db()
    email = req.email.strip().lower()
    if "@" not in email or len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Email non valida o password inferiore a 6 caratteri.")
    link_code = secrets.token_urlsafe(12)
    try:
        with get_db() as conn, conn.cursor() as c:
            c.execute(
                "INSERT INTO users (email, password_hash, telegram_link_code, created_at) VALUES (%s, %s, %s, %s) RETURNING id",
                (email, hash_password(req.password), link_code, datetime.now().strftime("%Y-%m-%d %H:%M")),
            )
            user_id = c.fetchone()[0]
    except psycopg.errors.UniqueViolation:
        raise HTTPException(status_code=400, detail="Questa email è già registrata.")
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
    return {**user, "telegram_bot_link": bot_link}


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
    text = message.get("text", "").strip()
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


@app.get("/api/deals")
async def api_deals(request: Request, sort_by: str = "score", search_id: Optional[int] = None):
    user = get_current_user(request)
    order_clause = (
        "match_score DESC, net_margin DESC"
        if sort_by == "score"
        else ("id DESC" if sort_by == "recent" else "net_margin DESC, match_score DESC")
    )
    with get_db() as conn, conn.cursor() as c:
        if search_id:
            c.execute(f"SELECT * FROM deals WHERE user_id = %s AND search_id = %s ORDER BY {order_clause} LIMIT 60", (user["id"], search_id))
        else:
            c.execute(f"SELECT * FROM deals WHERE user_id = %s ORDER BY {order_clause} LIMIT 60", (user["id"],))
        rows = c.fetchall()
    return [
        {
            "id": r[0], "search_id": r[3], "search_title": r[4], "title": r[5], "price": r[6],
            "url": r[7], "photos": json.loads(r[8] or "[]"), "match_score": r[9],
            "pros": json.loads(r[10] or "[]"), "cons": json.loads(r[11] or "[]"),
            "estimated_resale": r[12], "recommended_offer": r[13], "net_margin": r[14],
            "negotiation_message": r[15], "created_at": r[16],
        }
        for r in rows
    ]


@app.get("/api/searches")
async def api_searches(request: Request):
    user = get_current_user(request)
    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT id, raw_prompt, config_json, lookback_days, active FROM searches WHERE user_id = %s ORDER BY id DESC", (user["id"],))
        rows = c.fetchall()
    return [
        {
            "id": r[0], "raw_prompt": r[1], "title": json.loads(r[2]).get("title", ""),
            "price_min": json.loads(r[2]).get("price_min", 0), "price_max": json.loads(r[2]).get("price_max", 0),
            "lookback_days": r[3], "active": bool(r[4]),
        }
        for r in rows
    ]


@app.post("/api/searches")
async def api_create_search(req: NewSearchRequest, request: Request):
    user = get_current_user(request)
    if not ai_client:
        raise HTTPException(status_code=500, detail="Chiave GEMINI_API_KEY mancante su Vercel.")
    try:
        config = await asyncio.to_thread(build_search_config, req.prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore Gemini: {str(e)}")
    with get_db() as conn, conn.cursor() as c:
        c.execute(
            "INSERT INTO searches (user_id, raw_prompt, config_json, lookback_days, initial_scan_done, active) VALUES (%s, %s, %s, %s, 0, 1) RETURNING id",
            (user["id"], req.prompt, config.model_dump_json(), req.lookback_days),
        )
        sid = c.fetchone()[0]
    return {"id": sid, "title": config.title}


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
  :root { --bg:#0b0f19; --card:#131a2a; --border:#1f293d; --accent:#007782; --accent-hover:#0095a3; --text:#f1f5f9; --muted:#94a3b8; --green:#10b981; --red:#ef4444; --gold:#f59e0b; }
  * { box-sizing:border-box; margin:0; padding:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  body { background:var(--bg); color:var(--text); padding-bottom:40px; }
  .topbar { background:var(--card); border-bottom:1px solid var(--border); padding:14px 20px; display:flex; justify-content:space-between; align-items:center; position:sticky; top:0; z-index:50; }
  .brand { font-weight:800; font-size:1.15rem; display:flex; align-items:center; gap:8px; }
  .brand span { color:var(--accent-hover); }
  .container { max-width:960px; margin:0 auto; padding:18px 16px; }
  .auth-box { max-width:400px; margin:60px auto; background:var(--card); border:1px solid var(--border); border-radius:16px; padding:28px; }
  .auth-box h2 { margin-bottom:6px; }
  .auth-box p { color:var(--muted); font-size:0.9rem; margin-bottom:20px; }
  input, textarea, select { width:100%; background:#0b0f19; border:1px solid var(--border); color:var(--text); padding:12px; border-radius:10px; font-size:0.95rem; margin-bottom:12px; }
  input:focus, textarea:focus { outline:none; border-color:var(--accent-hover); }
  button { background:var(--accent); color:#fff; border:none; padding:11px 16px; border-radius:10px; font-weight:600; cursor:pointer; font-size:0.92rem; transition:.15s; }
  button:hover { background:var(--accent-hover); }
  button:disabled { opacity:0.6; cursor:not-allowed; }
  button.secondary { background:#1e293b; color:var(--text); }
  button.danger { background:rgba(239,68,68,.15); color:var(--red); border:1px solid rgba(239,68,68,.3); }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:18px; margin-bottom:18px; }
  .panel-header { display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; flex-wrap:wrap; gap:10px; }
  .badge { padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:700; }
  .badge-green { background:rgba(16,185,129,.15); color:var(--green); }
  .badge-gold { background:rgba(245,158,11,.15); color:var(--gold); }
  .search-item { display:flex; justify-content:space-between; align-items:center; padding:12px; background:#0b0f19; border:1px solid var(--border); border-radius:10px; margin-bottom:8px; gap:10px; flex-wrap:wrap; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(290px, 1fr)); gap:16px; }
  .deal-card { background:var(--card); border:1px solid var(--border); border-radius:14px; overflow:hidden; display:flex; flex-direction:column; }
  .deal-img { width:100%; height:210px; object-fit:cover; background:#0b0f19; }
  .deal-body { padding:15px; flex:1; display:flex; flex-direction:column; }
  .deal-title { font-weight:700; font-size:1rem; margin-bottom:8px; line-height:1.3; }
  .price-row { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px; font-size:0.85rem; }
  .pill { background:#0b0f19; border:1px solid var(--border); padding:4px 8px; border-radius:8px; }
  .list-small { font-size:0.83rem; color:var(--muted); margin-bottom:10px; padding-left:16px; }
  .nego-box { background:#0b0f19; border:1px dashed var(--border); padding:9px; border-radius:8px; font-size:0.82rem; color:#cbd5e1; margin-bottom:12px; cursor:pointer; }
  .hidden { display:none !important; }
  .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
</style>
</head>
<body>

<div id="auth-view" class="auth-box hidden">
  <h2>🔎 Vinted <span>AI Scout</span></h2>
  <p>Accedi o crea il tuo account gratuito per monitorare gli affari su Vinted con l'AI.</p>
  <input id="email" type="email" placeholder="La tua email">
  <input id="password" type="password" placeholder="Password (min. 6 caratteri)">
  <div class="row">
    <button style="flex:1" onclick="auth('login')">Accedi</button>
    <button style="flex:1" class="secondary" onclick="auth('register')">Registrati</button>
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
    <div class="panel">
      <div class="panel-header">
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
        <span style="font-size:0.8rem; color:var(--muted);">Scansione automatica ogni 10 min</span>
      </div>
      <textarea id="prompt" rows="2" placeholder="Es: Nintendo Switch completa con joycon e dock sotto i 140 euro, no Lite e no rotta"></textarea>
      <div class="row">
        <select id="lookback" style="width:auto; margin-bottom:0;">
          <option value="3">Ultimi 3 giorni</option>
          <option value="7" selected>Ultimi 7 giorni</option>
          <option value="14">Ultimi 14 giorni</option>
        </select>
        <button id="create-btn" onclick="createSearch()">Avvia Monitoraggio</button>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header"><strong>📂 Le tue ricerche attive</strong></div>
      <div id="searches-list"></div>
    </div>

    <div class="panel-header" style="margin-top:24px;">
      <h3>🔥 Migliori Affari Trovati</h3>
      <div class="row">
        <select id="filter-search" style="width:auto; margin-bottom:0;" onchange="loadDeals()">
          <option value="">Tutte le ricerche</option>
        </select>
        <select id="sort-by" style="width:auto; margin-bottom:0;" onchange="loadDeals()">
          <option value="score">Score AI più alto</option>
          <option value="margin">Margine netto €</option>
          <option value="recent">Più recenti</option>
        </select>
      </div>
    </div>
    <div id="deals-grid" class="grid"></div>
  </div>
</div>

<script>
async function api(url, opts={}) {
  const res = await fetch(url, { headers:{'Content-Type':'application/json'}, ...opts });
  const data = await res.json().catch(()=>({}));
  if (!res.ok) throw new Error(data.detail || 'Errore');
  return data;
}

async function auth(mode) {
  const email = document.getElementById('email').value;
  const password = document.getElementById('password').value;
  const err = document.getElementById('auth-err');
  err.textContent = '';
  try {
    await api('/api/auth/' + mode, { method:'POST', body: JSON.stringify({email, password}) });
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
    renderTelegram(me);
    await loadSearches();
    await loadDeals();
  } catch {
    document.getElementById('auth-view').classList.remove('hidden');
    document.getElementById('app-view').classList.add('hidden');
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
    txt.textContent = me.telegram_enabled ? '✅ Collegato e attivo' : '⏸️ Collegato ma in pausa';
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

async function loadSearches() {
  const list = await api('/api/searches');
  const box = document.getElementById('searches-list');
  const sel = document.getElementById('filter-search');
  sel.innerHTML = '<option value="">Tutte le ricerche</option>';
  if (!list.length) { box.innerHTML = '<p style="color:var(--muted);font-size:0.88rem;">Nessuna ricerca attiva. Creane una qui sopra!</p>'; return; }
  box.innerHTML = '';
  list.forEach(s => {
    sel.innerHTML += `<option value="${s.id}">${s.title}</option>`;
    box.innerHTML += `
      <div class="search-item">
        <div>
          <strong>${s.title}</strong> <span class="badge ${s.active?'badge-green':'badge-gold'}">${s.active?'Attiva':'In pausa'}</span>
          <div style="font-size:0.8rem;color:var(--muted);margin-top:3px;">Budget: ${s.price_min}€ - ${s.price_max}€ · "${s.raw_prompt}"</div>
        </div>
        <div class="row">
          <button class="secondary" onclick="toggleSearch(${s.id})">${s.active?'Pausa':'Riprendi'}</button>
          <button class="danger" onclick="deleteSearch(${s.id})">Elimina</button>
        </div>
      </div>`;
  });
}

async function createSearch() {
  const prompt = document.getElementById('prompt').value.trim();
  const lookback_days = parseInt(document.getElementById('lookback').value);
  const btn = document.getElementById('create-btn');
  if (!prompt) return;
  btn.disabled = true;
  btn.textContent = 'Analisi AI in corso...';
  try {
    await api('/api/searches', { method:'POST', body: JSON.stringify({prompt, lookback_days}) });
    document.getElementById('prompt').value = '';
    await loadSearches();
    alert('Ricerca creata! Alla prossima scansione automatica troverai gli affari qui sotto e su Telegram.');
  } catch (e) {
    alert('Errore: ' + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Avvia Monitoraggio';
  }
}

async function toggleSearch(id) { await api(`/api/searches/${id}/toggle`, {method:'POST'}); loadSearches(); }
async function deleteSearch(id) { await api(`/api/searches/${id}`, {method:'DELETE'}); loadSearches(); loadDeals(); }

async function loadDeals() {
  const sort = document.getElementById('sort-by').value;
  const sid = document.getElementById('filter-search').value;
  const deals = await api(`/api/deals?sort_by=${sort}${sid ? '&search_id='+sid : ''}`);
  const grid = document.getElementById('deals-grid');
  if (!deals.length) { grid.innerHTML = '<p style="color:var(--muted);">Nessun affare salvato ancora. Attendi la prossima scansione di GitHub Actions.</p>'; return; }
  grid.innerHTML = deals.map(d => `
    <div class="deal-card">
      ${d.photos[0] ? `<img class="deal-img" src="${d.photos[0]}" loading="lazy">` : ''}
      <div class="deal-body">
        <div class="row" style="justify-content:space-between;margin-bottom:6px;">
          <span class="badge badge-green">Score ${d.match_score}/10</span>
          <span style="font-size:0.75rem;color:var(--muted);">${d.search_title}</span>
        </div>
        <div class="deal-title">${d.title}</div>
        <div class="price-row">
          <span class="pill">💶 <b>${d.price}€</b></span>
          <span class="pill">🎯 Offri <b>${d.recommended_offer}€</b></span>
          <span class="pill" style="color:var(--green);">📈 +${d.net_margin}€</span>
        </div>
        <ul class="list-small">
          ${d.pros.slice(0,2).map(p=>`<li>✅ ${p}</li>`).join('')}
          ${d.cons.slice(0,2).map(c=>`<li>⚠️ ${c}</li>`).join('')}
        </ul>
        <div class="nego-box" title="Clicca per copiare" onclick="navigator.clipboard.writeText(this.innerText);alert('Messaggio copiato!')">💬 ${d.negotiation_message}</div>
        <a href="${d.url}" target="_blank" style="margin-top:auto;"><button style="width:100%;">Apri su Vinted ↗</button></a>
      </div>
    </div>
  `).join('');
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
