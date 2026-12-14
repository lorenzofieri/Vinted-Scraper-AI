import asyncio
import base64
import json
import os
import re
import time
from datetime import datetime, timezone
from io import BytesIO
from typing import List
from urllib.parse import urlencode

import psycopg
import requests
from curl_cffi import requests as cffi_requests
from google import genai
from google.genai import types
from PIL import Image
from playwright.async_api import async_playwright
from pydantic import BaseModel

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
NVIDIA_API_KEY = (os.environ.get("NVIDIA_API_KEY") or "").strip()
DATABASE_URL = os.environ["DATABASE_URL"].strip()
TELEGRAM_BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
APP_URL = (os.environ.get("APP_URL") or "https://vinted-scraper-ai.vercel.app").strip().rstrip("/")

ai_client = genai.Client(api_key=GEMINI_API_KEY)
MODELS_PRIORITY = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

# Vision con timeout corto; se lento passa istantaneamente al modello veloce Bolt E4B (~1.5s)
NVIDIA_VISION_MODELS = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
]
NVIDIA_TEXT_MODELS = [
    "nvidia/nemotron-3.5-bolt-e4b",
    "nvidia/nemotron-3-ultra-550b-a55b",
]

GEMINI_EXHAUSTED = False
MAX_RUNTIME_SECONDS = 195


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
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return m.group(0) if m else text


def _post_nvidia_chat(model_name: str, user_content, req_timeout: int = 15) -> str:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Rispondi esclusivamente con un oggetto JSON valido senza markdown né thinking."},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.2,
        "max_tokens": 1200,
    }

    resp = requests.post(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=req_timeout,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code} ({model_name}): {resp.text[:160]}")
    msg = resp.json()["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def call_nvidia_multimodal_json(prompt: str, image_bytes_list: List[bytes], schema_cls):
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

    # 1. Prova Vision con timeout corto (12s): se è carico non blocca il ciclo
    if image_bytes_list:
        content_parts = [{"type": "text", "text": full_prompt}]
        for img_b in image_bytes_list[:1]:
            b64 = base64.b64encode(img_b).decode("utf-8")
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        for v_model in NVIDIA_VISION_MODELS:
            try:
                raw_text = _post_nvidia_chat(v_model, content_parts, req_timeout=12)
                return schema_cls.model_validate_json(_extract_json_block(raw_text))
            except Exception as e:
                last_err = e

    # 2. Fallback istantaneo su modello testo veloce (Bolt E4B risponde in ~1-2s)
    for t_model in NVIDIA_TEXT_MODELS:
        try:
            raw_text = _post_nvidia_chat(t_model, full_prompt, req_timeout=14)
            return schema_cls.model_validate_json(_extract_json_block(raw_text))
        except Exception as e:
            last_err = e

    raise last_err


def call_ai_with_fallback(contents, schema_cls, prompt_text: str = "", image_bytes_list: List[bytes] = None):
    global GEMINI_EXHAUSTED
    image_bytes_list = image_bytes_list or []
    last_err = None

    if not GEMINI_EXHAUSTED:
        for model_name in MODELS_PRIORITY:
            try:
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=0.2,
                    ),
                )
                return schema_cls.model_validate_json(response.text)
            except Exception as e:
                last_err = e
                err_str = str(e)
                if any(k in err_str for k in ("429", "RESOURCE_EXHAUSTED")):
                    GEMINI_EXHAUSTED = True
                    print("    ⚡ Quota Gemini esaurita: salto Gemini per tutto il resto del run -> fisso su NVIDIA NIM.")
                    break
                if any(k in err_str for k in ("503", "UNAVAILABLE", "404")):
                    continue
                raise

    if NVIDIA_API_KEY:
        return call_nvidia_multimodal_json(prompt_text, image_bytes_list, schema_cls)

    raise last_err


def download_and_compress_image(url: str) -> bytes | None:
    try:
        resp = cffi_requests.get(url, impersonate="chrome124", timeout=5)
        if resp.status_code != 200:
            return None
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        img.thumbnail((384, 384))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=60)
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
    Questa ricerca su Vinted Italia non sta trovando annunci validi da diverse scansioni consecutive:
    - Richiesta originale utente: "{raw_prompt}"
    - Query attuali: {config.get('search_queries')}
    - Budget attuale: {config.get('price_min')}€ - {config.get('price_max')}€
    - Esclusioni attuali: {config.get('exclude_keywords')}

    Suggerisci come ottimizzare i parametri per intercettare annunci reali senza perdere margine:
    - 'reason': spiegazione chiara in italiano di 1-2 righe sul perché non trova nulla.
    - 'suggested_queries': max 2 query più efficaci su Vinted.
    - 'suggested_price_min': nuovo minimo consigliato.
    - 'suggested_price_max': nuovo massimo consigliato (realistico per l'usato).
    - 'suggested_excludes': parole da escludere pulite.
    """
    try:
        return call_ai_with_fallback([prompt], QueryRefinement, prompt_text=prompt)
    except Exception:
        return None


async def scrape_vinted_catalog(page, query: str, price_min: float, price_max: float) -> List[dict]:
    params = {
        "search_text": query,
        "order": "newest_first",
        "price_from": int(price_min),
        "price_to": int(price_max),
    }
    base_url = "https://www.vinted.it/catalog"
    url = f"{base_url}?{urlencode(params)}"
    items = []
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=18000)
        await page.wait_for_timeout(1500)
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
                const img = card.querySelector('img');
                results.push({
                    id: m[1],
                    url: href.split('?')[0],
                    raw_text: text,
                    photo: img ? (img.src || img.getAttribute('data-src') || '') : ''
                });
                if (results.length >= 20) break;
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
            items.append({
                "id": r["id"],
                "title": title,
                "price": price,
                "url": r["url"],
                "photos": [r["photo"]] if r["photo"] else [],
            })
    except Exception as e:
        print(f"  ⚠️ Errore scraping catalogo '{query}': {e}")
    return items


async def inspect_item_detail(page, item: dict) -> dict:
    try:
        await page.goto(item["url"], wait_until="domcontentloaded", timeout=12000)
        await page.wait_for_timeout(800)
        detail = await page.evaluate("""() => {
            const h1 = document.querySelector('h1');
            const descEl = document.querySelector('[itemprop="description"]') || document.querySelector('[data-testid="item-description"]');
            const imgs = Array.from(document.querySelectorAll('img[src*="vinted"]'))
                .map(i => i.src)
                .filter(s => s && !s.includes('avatars') && !s.includes('icon'));
            return {
                title: h1 ? h1.innerText.trim() : '',
                description: descEl ? descEl.innerText.trim() : '',
                photos: [...new Set(imgs)].slice(0, 3)
            };
        }""")
        if detail.get("title"):
            item["title"] = detail["title"]
        item["description"] = detail.get("description", "")
        if detail.get("photos"):
            item["photos"] = detail["photos"]
    except Exception:
        item["description"] = item.get("description", "")
    return item


def evaluate_deal_multimodal(item: dict, raw_prompt: str, config: dict) -> tuple[DealEvaluation | None, bool]:
    """Restituisce (valutazione, ai_ok). Se ai_ok=False (timeout/rete), l'annuncio NON viene marcato come visto."""
    market_avg = config.get("estimated_market_avg") or (config.get("price_max", 100) * 1.35)
    min_vinted_offer = round(item["price"] * 0.60, 2)

    prompt = f"""
    Sei un esperto reseller italiano su Vinted. Valuta questo annuncio rispetto alla richiesta utente:
    - Richiesta utente: "{raw_prompt}"
    - Checklist visiva: {config.get('vision_checklist', [])}
    - Titolo annuncio: "{item['title']}"
    - Descrizione: "{item.get('description', '')[:500]}"
    - Prezzo richiesto: {item['price']}€
    - Prezzo medio di rivendita stimato sul mercato usato: {market_avg}€

    REGOLE RIGIDE DI VALUTAZIONE:
    1. 'match_score': numero intero STRICTAMENTE da 1 a 10 (NON usare scala 1-100! Es. 9 = affare top, 5 = mediocre, 1 = scarto).
    2. Se l'oggetto è rotto, non funzionante, per ricambi, solo scatola o un accessorio/variante diversa da quanto richiesto, imposta 'is_valid_match': false e 'match_score': 1.
    3. Calcola 'recommended_offer': su Vinted l'offerta minima consentita dal sistema è il 60% del prezzo richiesto (cioè >= {min_vinted_offer}€). Non proporre mai un'offerta inferiore a {min_vinted_offer}€ e non superare il prezzo richiesto.
    4. Calcola 'net_margin': 'estimated_resale' meno 'recommended_offer' (considera 0€ di commissioni per chi vende su Vinted).
    5. Scrivi 'negotiation_message': messaggio breve, educato e diretto in italiano per chiedere lo sconto a 'recommended_offer'€.
    """

    contents = [prompt]
    img_bytes_list = []
    max_imgs = 1 if GEMINI_EXHAUSTED else 2
    for photo_url in item.get("photos", [])[:max_imgs]:
        img_bytes = download_and_compress_image(photo_url)
        if img_bytes:
            img_bytes_list.append(img_bytes)
            contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

    try:
        ev = call_ai_with_fallback(contents, DealEvaluation, prompt_text=prompt, image_bytes_list=img_bytes_list)
        if ev.match_score > 10:
            ev.match_score = max(1, min(10, round(ev.match_score / 10)))
        else:
            ev.match_score = max(1, min(10, ev.match_score))
        return ev, True
    except Exception as e:
        print(f"  ⚠️ Errore valutazione AI su {item['id']}: {e}")
        return None, False


async def run_job():
    start_time = time.monotonic()
    ensure_schema()
    await cleanup_sold_deals()

    with get_db() as conn, conn.cursor() as c:
        c.execute("""
            SELECT s.id, s.user_id, s.raw_prompt, s.config_json, s.lookback_days,
                   s.initial_scan_done, COALESCE(s.empty_runs, 0), s.ai_suggestion_json,
                   u.telegram_chat_id, u.telegram_enabled
            FROM searches s
            JOIN users u ON u.id = s.user_id
            WHERE s.active = 1
            ORDER BY RANDOM()
        """)
        searches = c.fetchall()

    if not searches:
        print("Nessuna ricerca attiva.")
        return

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            locale="it-IT",
        )
        page = await context.new_page()

        for row in searches:
            if time.monotonic() - start_time > MAX_RUNTIME_SECONDS:
                print(f"⏱️ Budget tempo ({MAX_RUNTIME_SECONDS}s) raggiunto: chiusura pulita, il resto prosegue al prossimo ciclo.")
                break

            sid, uid, raw_prompt, cfg_json, lookback_days, init_done, empty_runs, sugg_json, tg_chat, tg_enabled = row
            cfg = json.loads(cfg_json)
            title = cfg.get("title", "Ricerca")
            queries = cfg.get("search_queries", [])[:2]
            excludes = [k.lower() for k in cfg.get("exclude_keywords", [])]
            p_min = float(cfg.get("price_min", 10))
            p_max = float(cfg.get("price_max", 200))

            print(f"\n🔎 Scansione [{title}] ({p_min}€ - {p_max}€)...")
            candidates = {}
            for q in queries:
                if time.monotonic() - start_time > MAX_RUNTIME_SECONDS:
                    break
                found = await scrape_vinted_catalog(page, q, p_min, p_max)
                for it in found:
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

            max_evals = 4 if not init_done else 3
            for it, old_price, is_new in new_or_dropped[:max_evals]:
                if time.monotonic() - start_time > MAX_RUNTIME_SECONDS:
                    print(f"⏱️ Stop valutazioni su [{title}] per limite tempo: riprenderà al prossimo run.")
                    break
                it = await inspect_item_detail(page, it)
                ev, ai_ok = evaluate_deal_multimodal(it, raw_prompt, cfg)
                if not ai_ok:
                    continue

                # Segna come visto solo dopo valutazione AI riuscita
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

                if not ev or not ev.is_valid_match:
                    print(f"  ⏭️ Scartato dall'AI: {it['title'][:40]} ({it['price']}€)")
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
                print(f"  ✅ Salvato [{ev.match_score}/10] {it['title'][:40]} ({it['price']}€ -> +{ev.net_margin}€)")
                if ev.match_score >= 8 and tg_enabled and tg_chat:
                    send_telegram_alert(tg_chat, title, it, ev, price_drop_from=old_price)

        await browser.close()
    print(f"🏁 Run completato in {round(time.monotonic() - start_time, 1)}s.")


if __name__ == "__main__":
    asyncio.run(run_job())
