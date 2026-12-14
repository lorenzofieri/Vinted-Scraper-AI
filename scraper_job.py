import asyncio
import base64
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
from typing import List
from urllib.parse import urlencode

import psycopg
import requests
from curl_cffi import requests as cffi_requests
from PIL import Image
from playwright.async_api import async_playwright
from pydantic import BaseModel

NVIDIA_API_KEY = os.environ["NVIDIA_API_KEY"].strip()
DATABASE_URL = os.environ["DATABASE_URL"].strip()
TELEGRAM_BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
APP_URL = (os.environ.get("APP_URL") or "https://vinted-scraper-ai.vercel.app").strip().rstrip("/")

SHARD_INDEX = int(os.environ.get("SHARD_INDEX", "0"))
TOTAL_SHARDS = max(1, int(os.environ.get("TOTAL_SHARDS", "1")))

NVIDIA_VISION_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
NVIDIA_REASONING_MODELS = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3.5-bolt-e4b",
]

MAX_RUNTIME_SECONDS = 280
CONCURRENT_TABS_PER_SHARD = 2
PARALLEL_AI_WORKERS = 6


class DealEvaluation(BaseModel):
    is_valid_match: bool
    match_score: int
    pros: List[str]
    cons: List[str]
    estimated_resale: float
    recommended_offer: float
    net_margin: float
    negotiation_message: str


class QueryRefinement(BaseModel):
    reason: str
    suggested_queries: List[str]
    suggested_price_min: float
    suggested_price_max: float
    suggested_excludes: List[str]


def get_db():
    return psycopg.connect(DATABASE_URL, autocommit=True, prepare_threshold=None)


def ensure_schema():
    with get_db() as conn, conn.cursor() as c:
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'open'")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS buy_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS sold_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS previous_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE searches ADD COLUMN IF NOT EXISTS empty_runs INTEGER DEFAULT 0")
        c.execute("ALTER TABLE searches ADD COLUMN IF NOT EXISTS ai_suggestion_json TEXT DEFAULT NULL")


def _extract_json_block(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    decoder = json.JSONDecoder()
    candidates = []
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    candidates.append(json.dumps(obj, ensure_ascii=False))
            except Exception:
                continue
    if candidates:
        return candidates[-1]
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return m.group(0) if m else cleaned


def _is_valid_product_photo(url: str) -> bool:
    if not url or not url.startswith("http"):
        return False
    low = url.lower()
    bad_tokens = ("logo", "avatar", "icon", "badge", ".svg", "/assets/", "placeholder", "flag", "star")
    if any(t in low for t in bad_tokens):
        return False
    return "vinted.net/t/" in low or "vinted" in low


def _is_bot_challenge_title(title: str) -> bool:
    low = (title or "").strip().lower()
    return low in ("please wait", "just a moment", "just a moment...", "attention required!", "access denied") or len(low) < 3


def _post_nvidia_full_reasoning(model_name: str, user_content) -> str:
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Sei un analista senior di reselling su Vinted Italia. "
                    "Ragiona con precisione (puoi usare <think>...</think>) per verificare se l'oggetto "
                    "corrisponde esattamente a ciò che cerca l'utente e non è un accessorio, custodia, gioco singolo, "
                    "scatola vuota o oggetto rotto. Alla fine del ragionamento scrivi un singolo oggetto JSON valido."
                ),
            },
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.25,
        "max_tokens": 3072,
    }

    resp = requests.post(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=50,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code} ({model_name}): {resp.text[:160]}")
    msg = resp.json()["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def call_nvidia_deep_json(prompt: str, schema_cls, image_bytes_list: List[bytes] = None):
    image_bytes_list = image_bytes_list or []
    example_fields = {
        k: v.annotation.__name__ if hasattr(v.annotation, "__name__") else str(v.annotation)
        for k, v in schema_cls.model_fields.items()
    }
    full_prompt = (
        f"{prompt}\n\n"
        f"Dopo il tuo ragionamento, concludi con UN SOLO oggetto JSON completo e valido con queste esatte chiavi: "
        f"{json.dumps(example_fields, ensure_ascii=False)}."
    )

    last_err = None

    if image_bytes_list:
        content_parts = [{"type": "text", "text": full_prompt}]
        for img_b in image_bytes_list[:1]:
            b64 = base64.b64encode(img_b).decode("utf-8")
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        try:
            raw_text = _post_nvidia_full_reasoning(NVIDIA_VISION_MODEL, content_parts)
            return schema_cls.model_validate_json(_extract_json_block(raw_text))
        except Exception as e:
            last_err = e

    for m_name in NVIDIA_REASONING_MODELS:
        try:
            raw_text = _post_nvidia_full_reasoning(m_name, full_prompt)
            return schema_cls.model_validate_json(_extract_json_block(raw_text))
        except Exception as e:
            last_err = e
            continue

    raise last_err


def download_and_compress_image(url: str) -> bytes | None:
    if not _is_valid_product_photo(url):
        return None
    try:
        resp = cffi_requests.get(url, impersonate="chrome124", timeout=6)
        if resp.status_code != 200:
            return None
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        img.thumbnail((512, 512))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=68)
        return buf.getvalue()
    except Exception:
        return None


def send_telegram_alert(chat_id: int, search_title: str, item: dict, ev: DealEvaluation, price_drop_from: float = None):
    if not TELEGRAM_BOT_TOKEN or not chat_id:
        return
    drop_line = f"📉 *RIBASSO PREZZO!* Era `{price_drop_from}€` → ora `{item['price']}€`\n" if price_drop_from else ""
    text = (
        f"🔥 *AFFARE VINTED ({ev.match_score}/10)*\n"
        f"{drop_line}"
        f"📂 Ricerca: _{search_title}_\n"
        f"📦 *{item['title'][:75]}*\n\n"
        f"💶 Richiesti: *{item['price']}€* | 🎯 Offri: *{ev.recommended_offer}€*\n"
        f"📈 Rivendita st.: *{ev.estimated_resale}€* (Netto: *+{ev.net_margin}€*)\n\n"
        f"💬 *Messaggio pronto:*\n`{ev.negotiation_message}`\n\n"
        f"🔗 [Apri su Vinted]({item['url']}) · [Dashboard]({APP_URL})"
    )
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown", "disable_web_page_preview": False},
            timeout=8,
        )
    except Exception as e:
        print(f"  ⚠️ Errore invio Telegram: {e}")


async def cleanup_sold_deals():
    with get_db() as conn, conn.cursor() as c:
        c.execute("""
            SELECT id, url, title FROM deals
            WHERE COALESCE(status, 'open') = 'open' AND match_score >= 6
            ORDER BY RANDOM() LIMIT 6
        """)
        rows = c.fetchall()

    if not rows:
        return

    removed = 0
    for deal_id, url, title in rows:
        try:
            resp = cffi_requests.get(url, impersonate="chrome124", timeout=5)
            html_low = resp.text.lower()
            is_sold = (
                resp.status_code == 404
                or '"is_closed":true' in html_low
                or ('"venduto"' in html_low and '"compra subito"' not in html_low)
            )
            if is_sold:
                with get_db() as conn, conn.cursor() as c:
                    c.execute("DELETE FROM deals WHERE id = %s", (deal_id,))
                removed += 1
                print(f"  🧹 Rimosso annuncio già venduto: {title[:45]}")
        except Exception:
            pass
    if removed:
        print(f"✅ Pulizia completata: {removed} annunci venduti rimossi dalla Tier List.")


def generate_ai_refinement(raw_prompt: str, config: dict) -> QueryRefinement | None:
    prompt = f"""
    Questa ricerca su Vinted Italia non sta trovando annunci validi:
    - Richiesta originale: "{raw_prompt}"
    - Query attuali: {config.get('search_queries')} | Budget: {config.get('price_min')}€ - {config.get('price_max')}€
    - Esclusioni attuali: {config.get('exclude_keywords')}
    Suggerisci parametri più efficaci in italiano ('reason', 'suggested_queries', 'suggested_price_min', 'suggested_price_max', 'suggested_excludes').
    """
    try:
        return call_nvidia_deep_json(prompt, QueryRefinement)
    except Exception:
        return None


async def _handle_route(route):
    try:
        if route.request.resource_type in ("stylesheet", "font", "media"):
            await route.abort()
        else:
            await route.continue_()
    except Exception:
        pass


async def _new_fast_page(context):
    page = await context.new_page()
    await page.route("**/*", _handle_route)
    return page


async def scrape_vinted_catalog(
    context,
    tab_sem: asyncio.Semaphore,
    query: str,
    price_min: float,
    price_max: float,
    order: str = "newest_first",
) -> List[dict]:
    params = {
        "search_text": query,
        "order": order,
        "price_from": int(price_min),
        "price_to": int(price_max),
    }
    url = f"https://www.vinted.it/catalog?{urlencode(params)}"
    items = []
    async with tab_sem:
        await asyncio.sleep(random.uniform(0.35, 1.25))
        page = await _new_fast_page(context)
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=18000)
            await page.wait_for_timeout(1600)

            page_title = await page.title()
            if _is_bot_challenge_title(page_title):
                print(f"  🛡️ Challenge anti-bot Vinted su '{query}' ({order}), attendo 4s...")
                await page.wait_for_timeout(4000)

            raw_items = await page.evaluate("""() => {
                const results = [];
                const links = document.querySelectorAll('a[href*="/items/"]');
                const seen = new Set();
                for (const a of links) {
                    const href = a.href || '';
                    const m = href.match(/\\/items\\/(\\d+)/);
                    if (!m || seen.has(m[1])) continue;
                    seen.add(m[1]);
                    const card = a.closest('[data-testid*="grid-item"]') || a.parentElement?.parentElement || a;
                    const text = (card.innerText || a.title || '').trim();
                    const imgs = Array.from(card.querySelectorAll('img'));
                    let bestPhoto = '';
                    for (const im of imgs) {
                        const s = im.currentSrc || im.src || im.getAttribute('data-src') || '';
                        if (s && s.includes('vinted.net/t/') && !s.includes('avatars')) {
                            bestPhoto = s;
                            break;
                        }
                    }
                    results.push({
                        id: m[1],
                        url: href.split('?')[0],
                        raw_text: text,
                        photo: bestPhoto
                    });
                    if (results.length >= 24) break;
                }
                return results;
            }""")
            for r in raw_items:
                lines = [ln.strip() for ln in r["raw_text"].splitlines() if ln.strip()]
                price = None
                for ln in lines:
                    pm = re.search(r"(\d+(?:[.,]\d{1,2})?)\s*€", ln)
                    if pm:
                        price = float(pm.group(1).replace(",", "."))
                        break
                if price is None or price < price_min or price > price_max:
                    continue
                title = lines[0] if lines else f"Articolo Vinted #{r['id']}"
                if _is_bot_challenge_title(title):
                    continue
                items.append({
                    "id": r["id"],
                    "title": title,
                    "price": price,
                    "url": r["url"],
                    "photos": [r["photo"]] if r["photo"] else [],
                })
        except Exception as e:
            print(f"  ⚠️ Errore scraping catalogo '{query}' ({order}): {e}")
        finally:
            await page.close()
    return items


async def inspect_item_detail(context, tab_sem: asyncio.Semaphore, item: dict) -> dict | None:
    async with tab_sem:
        await asyncio.sleep(random.uniform(0.25, 0.9))
        page = await _new_fast_page(context)
        try:
            await page.goto(item["url"], wait_until="domcontentloaded", timeout=13000)
            await page.wait_for_timeout(1000)
            detail = await page.evaluate("""() => {
                const h1 = document.querySelector('h1');
                const descEl = document.querySelector('[itemprop="description"]') || document.querySelector('[data-testid="item-description"]');
                const domImgs = Array.from(document.querySelectorAll('img'))
                    .map(i => i.currentSrc || i.src || i.getAttribute('data-src') || '')
                    .filter(s => s.includes('vinted.net/t/') && !s.includes('avatars'));
                return {
                    page_title: document.title || '',
                    title: h1 ? h1.innerText.trim() : '',
                    description: descEl ? descEl.innerText.trim() : '',
                    dom_photos: domImgs,
                    html: document.documentElement.innerHTML
                };
            }""")
            if _is_bot_challenge_title(detail.get("page_title")) or _is_bot_challenge_title(detail.get("title")):
                return None

            if detail.get("title"):
                item["title"] = detail["title"]
            item["description"] = detail.get("description", "")

            html_clean = (detail.get("html") or "").replace("\\/", "/")
            cdn_matches = re.findall(r'https://images\d*\.vinted\.net/t/[^"\'\s<>]+', html_clean)
            all_photos = []
            for u in (detail.get("dom_photos") or []) + cdn_matches + item.get("photos", []):
                if u and "avatars" not in u and _is_valid_product_photo(u) and u not in all_photos:
                    all_photos.append(u)
            if all_photos:
                item["photos"] = all_photos[:4]
            return item
        except Exception:
            return item
        finally:
            await page.close()


def evaluate_deal_multimodal(item: dict, raw_prompt: str, config: dict) -> DealEvaluation | None:
    market_avg = config.get("estimated_market_avg") or (config.get("price_max", 100) * 1.35)
    min_vinted_offer = round(item["price"] * 0.60, 2)

    prompt = f"""
    Analizza con attenzione questo annuncio Vinted rispetto a ciò che l'utente vuole comprare per fare reselling:
    - Cosa cerca l'utente: "{raw_prompt}"
    - Checklist controlli: {config.get('vision_checklist', [])}
    - Titolo annuncio: "{item['title']}"
    - Descrizione venditore: "{item.get('description', '')[:700]}"
    - Prezzo richiesto: {item['price']}€
    - Prezzo medio di rivendita stimato dell'oggetto principale funzionante: {market_avg}€

    CRITERI FONDAMENTALI DI SCELTA:
    1. CORRISPONDENZA ESATTA ('is_valid_match'):
       - Se l'utente cerca una console/dispositivo (es. Nintendo Switch Lite, 3DS, DSi, iPhone, Ryzen, MX Master) e l'annuncio vende invece una CUSTODIA, COVER, PELLICOLA, CARICATORE, JOY-CON/CONTROLLER SINGOLO, GIOCO SINGOLO, CARTUCCIA GAME BOY, SCATOLA VUOTA o RICAMBI -> imposta 'is_valid_match': false e 'match_score': 1.
       - Se l'utente cerca un gioco specifico (es. Yo-kai Watch 3, Solatorobo, Super Mario 3D All-Stars) e l'annuncio vende un altro gioco, una guida o solo la custodia -> imposta 'is_valid_match': false e 'match_score': 1.
    2. PUNTEGGIO ('match_score'): intero da 1 a 10 (10 = affare clamoroso subito rivendibile con alto margine, 7 = buon affare, 4 = prezzo di mercato senza margine, 1 = non pertinente).
    3. OFFERTA ('recommended_offer'): su Vinted l'offerta minima consentita è il 60% del prezzo richiesto (>= {min_vinted_offer}€). Proponi un'offerta realistica tra {min_vinted_offer}€ e {item['price']}€.
    4. MARGINE ('net_margin'): 'estimated_resale' meno 'recommended_offer'.
    5. MESSAGGIO ('negotiation_message'): breve messaggio cordiale in italiano per proporre 'recommended_offer'€.
    """

    img_bytes_list = []
    for photo_url in item.get("photos", [])[:1]:
        img_bytes = download_and_compress_image(photo_url)
        if img_bytes:
            img_bytes_list.append(img_bytes)

    try:
        ev = call_nvidia_deep_json(prompt, DealEvaluation, image_bytes_list=img_bytes_list)
        if ev.match_score > 10:
            ev.match_score = max(1, min(10, round(ev.match_score / 10)))
        else:
            ev.match_score = max(1, min(10, ev.match_score))
        return ev
    except Exception as e:
        print(f"  ⚠️ Errore NVIDIA su {item['id']} ({item['title'][:30]}): {e}")
        return None


async def evaluate_batch_parallel(items_to_eval: list, raw_prompt: str, cfg: dict) -> list:
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=PARALLEL_AI_WORKERS) as pool:
        tasks = [
            loop.run_in_executor(pool, evaluate_deal_multimodal, it, raw_prompt, cfg)
            for it, _, _ in items_to_eval
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    paired = []
    for (it, old_price, is_new), res in zip(items_to_eval, results):
        if isinstance(res, Exception) or res is None:
            paired.append((it, old_price, is_new, None))
        else:
            paired.append((it, old_price, is_new, res))
    return paired


async def run_job():
    start_time = time.monotonic()
    ensure_schema()

    if SHARD_INDEX == 0:
        await cleanup_sold_deals()

    with get_db() as conn, conn.cursor() as c:
        c.execute("""
            SELECT s.id, s.user_id, s.raw_prompt, s.config_json, s.lookback_days,
                   s.initial_scan_done, COALESCE(s.empty_runs, 0), s.ai_suggestion_json,
                   u.telegram_chat_id, u.telegram_enabled
            FROM searches s
            JOIN users u ON u.id = s.user_id
            WHERE s.active = 1 AND MOD(s.id, %s) = %s
            ORDER BY RANDOM()
        """, (TOTAL_SHARDS, SHARD_INDEX))
        searches = c.fetchall()

    print(
        f"🚀 Avvio Shard {SHARD_INDEX + 1}/{TOTAL_SHARDS} "
        f"({len(searches)} ricerche assegnate, {CONCURRENT_TABS_PER_SHARD} tab parallele, {PARALLEL_AI_WORKERS} AI worker)..."
    )

    if not searches:
        print("Nessuna ricerca assegnata a questo shard.")
        return

    tab_sem = asyncio.Semaphore(CONCURRENT_TABS_PER_SHARD)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            locale="it-IT",
        )

        for row in searches:
            if time.monotonic() - start_time > MAX_RUNTIME_SECONDS:
                print(f"⏱️ Budget tempo ({MAX_RUNTIME_SECONDS}s) raggiunto su Shard {SHARD_INDEX + 1}: chiusura pulita.")
                break

            sid, uid, raw_prompt, cfg_json, lookback_days, init_done, empty_runs, sugg_json, tg_chat, tg_enabled = row
            cfg = json.loads(cfg_json)
            title = cfg.get("title", "Ricerca")
            queries = cfg.get("search_queries", [])[:2]
            excludes = [k.lower() for k in cfg.get("exclude_keywords", [])]
            p_min = float(cfg.get("price_min", 10))
            p_max = float(cfg.get("price_max", 200))

            print(f"\n🔎 [Shard {SHARD_INDEX + 1}] Scansione [{title}] ({p_min}€ - {p_max}€)...")

            # Doppia strategia parallela: Cecchino (newest_first) + Rete a strascico (price_low_to_high)
            scrape_tasks = []
            for q in queries:
                scrape_tasks.append(scrape_vinted_catalog(context, tab_sem, q, p_min, p_max, order="newest_first"))
                scrape_tasks.append(scrape_vinted_catalog(context, tab_sem, q, p_min, p_max, order="price_low_to_high"))

            catalog_batches = await asyncio.gather(*scrape_tasks, return_exceptions=True)

            candidates = {}
            for batch in catalog_batches:
                if isinstance(batch, Exception):
                    continue
                for it in batch:
                    low_t = it["title"].lower()
                    if any(ex in low_t for ex in excludes):
                        continue
                    candidates[it["id"]] = it

            new_or_dropped = []
            with get_db() as conn, conn.cursor() as c:
                for iid, it in candidates.items():
                    c.execute("SELECT price FROM seen_items WHERE item_id = %s AND search_id = %s", (iid, sid))
                    seen_row = c.fetchone()
                    if not seen_row:
                        new_or_dropped.append((it, None, True))
                    elif it["price"] < float(seen_row[0]) - 0.5:
                        old_p = float(seen_row[0])
                        new_or_dropped.append((it, old_p, False))

            if not new_or_dropped:
                new_empty = empty_runs + 1
                with get_db() as conn, conn.cursor() as c:
                    c.execute("UPDATE searches SET empty_runs = %s WHERE id = %s", (new_empty, sid))
                if new_empty >= 4 and not sugg_json:
                    sugg = generate_ai_refinement(raw_prompt, cfg)
                    if sugg:
                        with get_db() as conn, conn.cursor() as c:
                            c.execute("UPDATE searches SET ai_suggestion_json = %s WHERE id = %s", (sugg.model_dump_json(), sid))
                continue

            with get_db() as conn, conn.cursor() as c:
                c.execute("UPDATE searches SET empty_runs = 0, initial_scan_done = 1 WHERE id = %s", (sid,))

            # Ispezione dettaglio annunci in parallelo sulle tab Chromium
            batch_size = 6 if not init_done else 5
            target_items = new_or_dropped[:batch_size]
            inspect_tasks = [inspect_item_detail(context, tab_sem, it) for it, _, _ in target_items]
            inspected_results = await asyncio.gather(*inspect_tasks, return_exceptions=True)

            inspected_batch = []
            for (it, old_price, is_new), res in zip(target_items, inspected_results):
                if isinstance(res, Exception) or res is None:
                    print(f"  🛡️ Pagina challenge Vinted saltata per {it['id']}")
                    continue
                inspected_batch.append((res, old_price, is_new))

            if not inspected_batch:
                continue

            # Valutazione AI in parallelo su NVIDIA NIM
            evaluated_batch = await evaluate_batch_parallel(inspected_batch, raw_prompt, cfg)

            for it, old_price, is_new, ev in evaluated_batch:
                if ev is None:
                    continue

                with get_db() as conn, conn.cursor() as c:
                    if is_new:
                        c.execute(
                            "INSERT INTO seen_items (item_id, search_id, price) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                            (it["id"], sid, it["price"]),
                        )
                    else:
                        c.execute(
                            "UPDATE seen_items SET price = %s WHERE item_id = %s AND search_id = %s",
                            (it["price"], it["id"], sid),
                        )

                if not ev.is_valid_match:
                    print(f"  ⏭️ Scartato dall'AI: {it['title'][:45]} ({it['price']}€)")
                    continue

                now_str = datetime.now(timezone.utc).strftime("%d/%m %H:%M")
                with get_db() as conn, conn.cursor() as c:
                    c.execute(
                        """INSERT INTO deals (
                            user_id, item_id, search_id, search_title, title, price, url,
                            photos_json, match_score, pros_json, cons_json, estimated_resale,
                            recommended_offer, net_margin, negotiation_message, created_at, previous_price
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        ON CONFLICT (item_id, search_id) DO UPDATE SET
                            price = EXCLUDED.price,
                            previous_price = COALESCE(EXCLUDED.previous_price, deals.previous_price),
                            photos_json = COALESCE(NULLIF(EXCLUDED.photos_json, '[]'), deals.photos_json),
                            match_score = EXCLUDED.match_score,
                            recommended_offer = EXCLUDED.recommended_offer,
                            net_margin = EXCLUDED.net_margin""",
                        (
                            uid, it["id"], sid, title, it["title"], it["price"], it["url"],
                            json.dumps(it["photos"]), ev.match_score, json.dumps(ev.pros, ensure_ascii=False),
                            json.dumps(ev.cons, ensure_ascii=False), ev.estimated_resale,
                            ev.recommended_offer, ev.net_margin, ev.negotiation_message, now_str, old_price,
                        ),
                    )
                print(f"  ✅ Salvato [{ev.match_score}/10] {it['title'][:40]} ({it['price']}€ -> +{ev.net_margin}€) [foto: {len(it['photos'])}]")
                if ev.match_score >= 8 and tg_enabled and tg_chat:
                    send_telegram_alert(tg_chat, title, it, ev, price_drop_from=old_price)

        await browser.close()
    print(f"🏁 Shard {SHARD_INDEX + 1}/{TOTAL_SHARDS} completato in {round(time.monotonic() - start_time, 1)}s.")


if __name__ == "__main__":
    asyncio.run(run_job())
