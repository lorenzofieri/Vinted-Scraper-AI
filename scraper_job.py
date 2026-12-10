import sys
print("0. Script Python avviato!", flush=True)

import asyncio
import functools
import io
import json
import os
import random
import re
import statistics
import time
from datetime import datetime
from typing import List, Optional
from urllib.parse import urlencode

import psycopg
import requests
from curl_cffi import requests as cffi_requests
from google import genai
from google.genai import types
from PIL import Image
from playwright.async_api import async_playwright
from pydantic import BaseModel

print = functools.partial(print, flush=True)
print("1. Librerie importate correttamente.")

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
DATABASE_URL = os.environ["DATABASE_URL"].strip()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()

ai_client = genai.Client(api_key=GEMINI_API_KEY, http_options={"timeout": 15000})
MODELS_PRIORITY = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
MAX_CANDIDATES_PER_SEARCH = 6
CONCURRENCY_LIMIT = 2
EMPTY_RUNS_THRESHOLD = 12  # ~1 ora a vuoto (12 giri da 5 min)
QUOTA_EXHAUSTED_ALL = False


class SearchConfig(BaseModel):
    title: str
    search_queries: List[str]
    price_min: float
    price_max: float
    estimated_market_avg: Optional[float] = None
    exclude_keywords: List[str]
    vision_checklist: List[str]


class SearchSuggestion(BaseModel):
    reason: str
    suggested_queries: List[str]
    suggested_price_min: float
    suggested_price_max: float
    suggested_excludes: List[str]


class DealReport(BaseModel):
    is_valid_match: bool
    match_score: int
    pros: List[str]
    cons: List[str]
    estimated_resale_price: float
    recommended_offer: float
    net_margin_eur: float
    negotiation_message: str


def get_db():
    return psycopg.connect(DATABASE_URL, autocommit=True, connect_timeout=10, prepare_threshold=None)


def ensure_columns():
    with get_db() as conn, conn.cursor() as c:
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'open'")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS buy_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS sold_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE deals ADD COLUMN IF NOT EXISTS previous_price REAL DEFAULT NULL")
        c.execute("ALTER TABLE searches ADD COLUMN IF NOT EXISTS empty_runs INTEGER DEFAULT 0")
        c.execute("ALTER TABLE searches ADD COLUMN IF NOT EXISTS ai_suggestion_json TEXT DEFAULT NULL")


def score_to_tier(score: int) -> str:
    if score >= 10:
        return "S"
    if score >= 8:
        return "A"
    if score == 7:
        return "B"
    if score == 6:
        return "C"
    if score == 5:
        return "D"
    if score >= 3:
        return "E"
    return "F"


def get_market_stats(search_id: int) -> dict:
    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT price FROM seen_items WHERE search_id = %s AND price > 5", (search_id,))
        prices = [row[0] for row in c.fetchall()]
    if len(prices) < 5:
        return {"count": len(prices), "median": None, "p25": None}
    prices.sort()
    return {
        "count": len(prices),
        "median": round(statistics.median(prices), 2),
        "p25": round(prices[len(prices) // 4], 2),
    }


def download_and_resize_image(url: str) -> Optional[Image.Image]:
    try:
        resp = cffi_requests.get(url, impersonate="chrome124", timeout=6)
        if resp.status_code == 200:
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img.thumbnail((720, 720))
            return img
    except Exception:
        pass
    return None


async def generate_search_suggestion(raw_prompt: str, config: SearchConfig, raw_found_count: int) -> Optional[SearchSuggestion]:
    global QUOTA_EXHAUSTED_ALL
    if QUOTA_EXHAUSTED_ALL:
        return None

    situation = (
        "Vinted non sta restituendo nessun nuovo annuncio per queste query (probabilmente query troppo lunghe o specifiche rispetto a come scrivono i venditori)."
        if raw_found_count == 0
        else f"Vinted ha trovato {raw_found_count} annunci ma nessuno ha superato i filtri di prezzo/esclusione o il margine minimo di rivendita."
    )

    prompt = f"""
    Sei un esperto di ricerche su Vinted Italia. Una ricerca automatica gira a vuoto da oltre un'ora senza trovare affari validi.
    Richiesta originale utente: "{raw_prompt}"
    Configurazione attuale:
    - Query: {json.dumps(config.search_queries, ensure_ascii=False)}
    - Prezzo Min/Max: {config.price_min}€ - {config.price_max}€
    - Esclusioni: {json.dumps(config.exclude_keywords, ensure_ascii=False)}
    Situazione osservata: {situation}

    Proponi una modifica concreta e più efficace:
    - 'reason': spiegazione chiara in 1 frase del perché non sta trovando nulla (es. query troppo lunga, tetto di prezzo troppo basso, o esclusioni che tagliano troppo).
    - 'suggested_queries': 2 query più ampie e naturali come le scrivono davvero gli utenti su Vinted (max 2-3 parole ciascuna).
    - 'suggested_price_min' e 'suggested_price_max': fascia di prezzo più realistica per intercettare annunci trattabili.
    - 'suggested_excludes': lista pulita solo delle parole davvero dannose (non escludere parole utili).
    """

    for model_name in MODELS_PRIORITY:
        def _call(m=model_name):
            resp = ai_client.models.generate_content(
                model=m,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=SearchSuggestion,
                    temperature=0.3,
                ),
            )
            return SearchSuggestion.model_validate_json(resp.text)

        try:
            return await asyncio.wait_for(asyncio.to_thread(_call), timeout=14)
        except Exception as e:
            err_str = str(e)
            if any(k in err_str for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "404", "NOT_FOUND")):
                continue
            break
    return None


async def analyze_item_with_ai(item: dict, config: SearchConfig, market_stats: dict) -> Optional[DealReport]:
    global QUOTA_EXHAUSTED_ALL
    if QUOTA_EXHAUSTED_ALL:
        return None

    photo_urls = item.get("photos", [])[:4]
    downloaded_imgs = await asyncio.gather(*[asyncio.to_thread(download_and_resize_image, u) for u in photo_urls])
    contents = [img for img in downloaded_imgs if img is not None]

    if market_stats["median"]:
        stats_text = f"Mediana osservata su {market_stats['count']} annunci: {market_stats['median']}€ (25° percentile: {market_stats['p25']}€)."
    elif config.estimated_market_avg:
        stats_text = f"Prezzo medio stimato dell'usato in Italia per questo bene: {config.estimated_market_avg}€."
    else:
        stats_text = "Basati sui prezzi reali dell'usato in Italia."

    prompt = f"""
    Sei un esperto di flipping sull'usato (Vinted Italia). Analizza questo annuncio con regole realistiche di trattativa:
    1. LIMITE PIATTAFORMA VINTED: su Vinted non è possibile offrire meno del 60% del prezzo richiesto. Quindi 'recommended_offer' DEVE essere sempre almeno il 65-70% di {item['price']}€ (sconto massimo 30-35%, mai offerte al -50% o -60%).
    2. FILTRO FUORI MERCATO: se il prezzo richiesto ({item['price']}€) è superiore al valore reale di rivendita sull'usato, oppure se offrendo il 65-70% di {item['price']}€ il margine netto ('net_margin_eur') risulta inferiore a 12€, imposta 'is_valid_match': false e 'match_score': 1 (non ha senso trattare su prezzi gonfiati).
    3. SCALA VOTI (solo se is_valid_match=true): 10 = affare imperdibile Tier S (margine >35€ già al prezzo richiesto o con -15%), 8-9 = ottimo affare Tier A, 6-7 = buono con trattativa, <=5 = margine basso.
    4. MESSAGGIO TRATTATIVA: scrivi un messaggio breve, educato e amichevole in italiano (senza mai dire "il tuo prezzo è fuori mercato" o fare polemica), proponendo 'recommended_offer' con acquisto immediato.

    OBIETTIVO: {config.title}
    CHECKLIST: {json.dumps(config.vision_checklist, ensure_ascii=False)}
    DATI MERCATO: {stats_text}
    ANNUNCIO: Titolo: {item['title']} | Prezzo: {item['price']}€ | Info: {item.get('raw_info', '')} | Descrizione: {item.get('description', '')}
    """
    contents.append(prompt)

    quota_errors = 0
    for model_name in MODELS_PRIORITY:
        def _call(m=model_name):
            resp = ai_client.models.generate_content(
                model=m,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=DealReport,
                    temperature=0.2,
                ),
            )
            return DealReport.model_validate_json(resp.text)

        try:
            report = await asyncio.wait_for(asyncio.to_thread(_call), timeout=16)
            if item["price"] > 0:
                min_allowed_offer = round(item["price"] * 0.65, 2)
                if report.recommended_offer < min_allowed_offer:
                    report.recommended_offer = min_allowed_offer
                    report.net_margin_eur = round(report.estimated_resale_price - min_allowed_offer, 2)
                    if report.net_margin_eur < 12:
                        report.is_valid_match = False
                        report.match_score = 1
            return report
        except Exception as e:
            err_str = str(e)
            if any(k in err_str for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "404", "NOT_FOUND")) or "Timeout" in type(e).__name__:
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    quota_errors += 1
                print(f"  [~] {model_name} non disponibile su '{item['title'][:30]}', provo fallback...")
                continue
            print(f"  [!] Errore Gemini ({model_name}) su '{item['title'][:30]}': {e}")
            break

    if quota_errors >= len(MODELS_PRIORITY):
        QUOTA_EXHAUSTED_ALL = True
        print("  [STOP] Quota giornaliera esaurita su tutti i modelli Gemini fino al reset delle 09:00.")
    return None


def send_telegram_alert(user_id: int, item: dict, report: DealReport, search_title: str, price_drop_from: Optional[float] = None):
    if not TELEGRAM_BOT_TOKEN:
        return
    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT telegram_chat_id, telegram_enabled FROM users WHERE id = %s", (user_id,))
        row = c.fetchone()
    if not row or not row[0] or not row[1]:
        return

    chat_id = row[0]
    tier = score_to_tier(report.match_score)
    pros_txt = "\n".join([f"• {p}" for p in report.pros]) or "• Nessuno"
    cons_txt = "\n".join([f"• {c}" for c in report.cons]) or "• Nessuno"
    safe_title = item["title"].replace("*", "").replace("_", "").replace("`", "")
    header = (
        f"📉 *RIBASSO PREZZO ({price_drop_from:.2f}€ → {item['price']:.2f}€) — TIER {tier}*\n"
        if price_drop_from
        else f"🔥 *TIER {tier} ({report.match_score}/10)*\n"
    )
    caption = (
        f"{header}"
        f"📂 _{search_title}_\n\n"
        f"📌 *{safe_title}*\n"
        f"💶 *Richiesti:* {item['price']:.2f}€ | *Offri:* *{report.recommended_offer:.2f}€* | *Netto:* *+{report.net_margin_eur:.2f}€*\n\n"
        f"✅ *PRO:*\n{pros_txt}\n\n"
        f"⚠️ *CONTRO:*\n{cons_txt}\n\n"
        f"💬 `{report.negotiation_message}`\n\n"
        f"🔗 [Apri su Vinted]({item['url']})"
    )
    api_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
    try:
        if item.get("photos"):
            requests.post(f"{api_url}/sendPhoto", json={
                "chat_id": chat_id, "photo": item["photos"][0], "caption": caption[:1020], "parse_mode": "Markdown"
            }, timeout=8)
        else:
            requests.post(f"{api_url}/sendMessage", json={
                "chat_id": chat_id, "text": caption, "parse_mode": "Markdown"
            }, timeout=8)
        print(f"  [TG] Alert Tier {tier} inviato per '{item['title'][:35]}'")
    except Exception as e:
        print(f"  [!] Errore Telegram: {e}")


def parse_price(text: str) -> float:
    matches = re.findall(r"(?:(\d+[.,]\d{2}|\d+)\s*€|€\s*(\d+[.,]\d{2}|\d+))", text.replace("\xa0", " "))
    prices = [float((m1 or m2).replace(",", ".")) for m1, m2 in matches]
    return prices[0] if prices else 0.0


async def cleanup_sold_deals():
    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT id, url, title FROM deals WHERE COALESCE(status, 'open') = 'open' AND match_score >= 8 LIMIT 8")
        rows = c.fetchall()
    if not rows:
        return
    print(f"  [Cleanup] Verifico disponibilità di {len(rows)} annunci Tier S/A...")
    for deal_id, url, title in rows:
        try:
            resp = await asyncio.to_thread(cffi_requests.get, url, impersonate="chrome124", timeout=6)
            is_gone = resp.status_code == 404 or ('"is_closed":true' in resp.text) or ("Venduto" in resp.text and "Compra subito" not in resp.text)
            if is_gone:
                with get_db() as conn, conn.cursor() as c:
                    c.execute("DELETE FROM deals WHERE id = %s", (deal_id,))
                print(f"  [Cleanup] Rimosso annuncio venduto: '{title[:35]}'")
        except Exception:
            pass


async def scrape_vinted_pages(query: str, price_from: float, price_to: float, search_id: int, max_pages: int = 2) -> List[dict]:
    collected = []
    print(f"  [Vinted] Avvio Chromium per query='{query}' ({price_from}€ - {price_to}€)...")
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            locale="it-IT",
        )
        page = await context.new_page()
        raw_cards = []
        for page_num in range(1, max_pages + 1):
            params = urlencode({"search_text": query, "price_from": int(price_from), "price_to": int(price_to), "order": "newest_first", "page": page_num})
            url = f"https://www.vinted.it/catalog?{params}"
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=18000)
                await page.wait_for_selector("a[href*='/items/']", timeout=8000)
                await page.wait_for_timeout(800)
            except Exception as e:
                print(f"  [Vinted] Pagina {page_num} interrotta: {e}")
                break

            cards = await page.evaluate("""
                () => Array.from(document.querySelectorAll("a[href*='/items/']")).map(a => {
                    const m = a.href.match(/\\/items\\/(\\d+)/);
                    if (!m) return null;
                    const card = a.closest("[data-testid*='grid-item']") || a.parentElement?.parentElement || a;
                    const img = card.querySelector("img");
                    return {
                        id: m[1], url: a.href.split("?")[0],
                        title: a.getAttribute("title") || img?.alt || "",
                        raw_text: card.innerText || "",
                        thumb: img ? (img.src || img.getAttribute("data-src") || "") : ""
                    };
                }).filter(Boolean)
            """)
            if not cards:
                break
            raw_cards.extend(cards)
            await asyncio.sleep(random.uniform(0.4, 0.8))
        await browser.close()

    with get_db() as conn, conn.cursor() as c:
        c.execute("SELECT item_id, price FROM seen_items WHERE search_id = %s", (search_id,))
        seen_map = {row[0]: (row[1] or 0) for row in c.fetchall()}

        seen_local = set()
        price_updates = []
        for card in raw_cards:
            iid = card["id"]
            if iid in seen_local:
                continue
            seen_local.add(iid)
            new_price = parse_price(card["raw_text"])
            price_drop_from = None

            if iid in seen_map:
                old_price = seen_map[iid]
                if new_price > 0 and old_price > 0 and (old_price - new_price) >= 2.0:
                    price_drop_from = old_price
                    price_updates.append((new_price, iid, search_id))
                else:
                    continue

            collected.append({
                "id": iid,
                "title": card["title"].split(", prezzo:")[0].strip() or f"Articolo #{iid}",
                "price": new_price,
                "previous_price": price_drop_from,
                "url": card["url"],
                "raw_info": card["raw_text"].replace("\n", " | "),
                "photos": [card["thumb"]] if card["thumb"] else [],
            })

        if price_updates:
            c.executemany("UPDATE seen_items SET price = %s WHERE item_id = %s AND search_id = %s", price_updates)

    print(f"  [Vinted] Nuovi annunci o ribassi trovati: {len(collected)}")
    return collected


async def enrich_item(item: dict) -> dict:
    try:
        resp = await asyncio.to_thread(cffi_requests.get, item["url"], impersonate="chrome124", timeout=8)
        if resp.status_code == 200:
            html = resp.text
            photos = [u for u in re.findall(r'https://images\d+\.vinted\.net/t/[^"\'\\]+', html) if "f800" in u or "1000" in u]
            if photos:
                item["photos"] = list(dict.fromkeys(photos))
            desc = re.search(r'<meta property="og:description" content="([^"]*)"', html)
            if desc:
                item["description"] = desc.group(1)
    except Exception:
        pass
    return item


async def process_candidate(sem: asyncio.Semaphore, idx: int, total: int, item: dict, user_id: int, search_id: int, config: SearchConfig, market_stats: dict) -> bool:
    if QUOTA_EXHAUSTED_ALL:
        return False
    async with sem:
        if QUOTA_EXHAUSTED_ALL:
            return False
        print(f"  [AI {idx}/{total}] Analizzo: '{item['title'][:45]}' ({item['price']}€)")
        item = await enrich_item(item)
        report = await analyze_item_with_ai(item, config, market_stats)
        if not report:
            return False
        tier = score_to_tier(report.match_score)
        print(f"    -> Esito [{idx}/{total}]: valid={report.is_valid_match}, Tier {tier} ({report.match_score}/10), margine={report.net_margin_eur}€")
        if report.is_valid_match:
            with get_db() as conn, conn.cursor() as c:
                c.execute(
                    """INSERT INTO deals (user_id, item_id, search_id, search_title, title, price, previous_price, url, photos_json,
                       match_score, pros_json, cons_json, estimated_resale, recommended_offer, net_margin, negotiation_message, created_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (item_id, search_id) DO UPDATE SET
                         price = EXCLUDED.price,
                         previous_price = EXCLUDED.previous_price,
                         match_score = EXCLUDED.match_score,
                         recommended_offer = EXCLUDED.recommended_offer,
                         net_margin = EXCLUDED.net_margin,
                         negotiation_message = EXCLUDED.negotiation_message""",
                    (
                        user_id, item["id"], search_id, config.title, item["title"], item["price"], item.get("previous_price"),
                        item["url"], json.dumps(item.get("photos", [])), report.match_score, json.dumps(report.pros),
                        json.dumps(report.cons), report.estimated_resale_price, report.recommended_offer,
                        report.net_margin_eur, report.negotiation_message, datetime.now().strftime("%Y-%m-%d %H:%M"),
                    ),
                )
            if report.match_score >= 8:
                send_telegram_alert(user_id, item, report, config.title, price_drop_from=item.get("previous_price"))
            return True
        return False


async def main():
    t0 = time.time()
    print("2. Connessione a Supabase in corso...")
    ensure_columns()
    await cleanup_sold_deals()

    with get_db() as conn, conn.cursor() as c:
        c.execute("""
            SELECT id, user_id, raw_prompt, config_json, lookback_days, initial_scan_done,
                   COALESCE(empty_runs, 0), ai_suggestion_json
            FROM searches WHERE active = 1
        """)
        searches = c.fetchall()

    print(f"3. Connesso! Trovate {len(searches)} ricerche attive.")
    sem = asyncio.Semaphore(CONCURRENCY_LIMIT)

    for search_id, user_id, raw_prompt, config_json, lookback_days, initial_scan_done, empty_runs, ai_suggestion_json in searches:
        if QUOTA_EXHAUSTED_ALL:
            break
        config = SearchConfig.model_validate_json(config_json)
        print(f"\n--- Ricerca #{search_id}: '{config.title}' (giri a vuoto: {empty_runs}) ---")
        market_stats = get_market_stats(search_id)
        max_pages = 2 if initial_scan_done == 0 else 1
        candidates = []
        all_seen_rows = []
        raw_found_total = 0

        for query in config.search_queries:
            items = await scrape_vinted_pages(query, config.price_min, config.price_max, search_id, max_pages=max_pages)
            raw_found_total += len(items)
            for item in items:
                all_seen_rows.append((item["id"], search_id, item["price"]))
                if any(b.lower() in item["title"].lower() for b in config.exclude_keywords):
                    continue
                if item["price"] > 0 and (item["price"] < config.price_min or item["price"] > config.price_max):
                    continue
                if len(candidates) < MAX_CANDIDATES_PER_SEARCH:
                    candidates.append(item)

        if all_seen_rows:
            with get_db() as conn, conn.cursor() as c:
                c.executemany(
                    "INSERT INTO seen_items (item_id, search_id, price) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                    all_seen_rows,
                )

        valid_found = 0
        if candidates and not QUOTA_EXHAUSTED_ALL:
            tasks = [
                process_candidate(sem, i + 1, len(candidates), item, user_id, search_id, config, market_stats)
                for i, item in enumerate(candidates)
            ]
            results = await asyncio.gather(*tasks)
            valid_found = sum(1 for r in results if r)

        with get_db() as conn, conn.cursor() as c:
            if initial_scan_done == 0:
                c.execute("UPDATE searches SET initial_scan_done = 1 WHERE id = %s", (search_id,))

            if valid_found > 0:
                c.execute("UPDATE searches SET empty_runs = 0, ai_suggestion_json = NULL WHERE id = %s", (search_id,))
            else:
                new_empty = empty_runs + 1
                c.execute("UPDATE searches SET empty_runs = %s WHERE id = %s", (new_empty, search_id))
                if new_empty >= EMPTY_RUNS_THRESHOLD and not ai_suggestion_json and not QUOTA_EXHAUSTED_ALL:
                    print(f"  [Auto-Tune] Genero suggerimento AI per ricerca #{search_id} dopo {new_empty} giri a vuoto...")
                    sugg = await generate_search_suggestion(raw_prompt or config.title, config, raw_found_total)
                    if sugg:
                        c.execute(
                            "UPDATE searches SET ai_suggestion_json = %s WHERE id = %s",
                            (sugg.model_dump_json(), search_id),
                        )
                        print(f"  [Auto-Tune] Suggerimento salvato per '{config.title}'!")

    print(f"\n4. Scansione completata in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    asyncio.run(main())
