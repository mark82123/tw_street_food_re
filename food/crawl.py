"""Part 1 — Recipe Dataset Construction：從愛料理（icook.tw）公開食譜頁蒐集資料。

    python -m food.crawl                 # 依 food/dishes.py 的清單全部爬取
    python -m food.crawl --dish 蚵仔煎   # 只爬單一小吃
    python -m food.crawl --per-dish 12

禮貌原則：
  * 先讀 robots.txt，凡是不允許的路徑一律略過
  * 單執行緒、每次請求固定間隔（config.CRAWL_DELAY）
  * 原始 HTML／圖片都落地快取，重跑不會重複請求
  * 僅供課程專案之檢索實驗使用；每筆資料保留原始網址與作者以利標示出處
"""
from __future__ import annotations

import argparse
import html as htmllib
import json
import re
import sys
import time
import urllib.parse
import urllib.robotparser

import requests
from bs4 import BeautifulSoup

from . import config
from .dishes import DISH_ALIASES, DISHES

BASE = "https://icook.tw"
_session = requests.Session()
_session.headers["User-Agent"] = config.USER_AGENT
_session.headers["Accept-Language"] = "zh-TW,zh;q=0.9"
_last_request = 0.0
_robots: urllib.robotparser.RobotFileParser | None = None
_robots_at = 0.0


def _polite_get(url: str, binary: bool = False):
    global _last_request
    wait = config.CRAWL_DELAY - (time.time() - _last_request)
    if wait > 0:
        time.sleep(wait)
    for attempt in range(3):
        try:
            r = _session.get(url, timeout=30)
            _last_request = time.time()
            if r.status_code == 200:
                return r.content if binary else r.text
            if r.status_code in (403, 404, 410):
                return None
            time.sleep(5 * (attempt + 1))          # 429 / 5xx：退避後重試
        except requests.RequestException:
            _last_request = time.time()
            time.sleep(5 * (attempt + 1))
    return None


def allowed(url: str) -> bool:
    global _robots, _robots_at
    if _robots is None or time.time() - _robots_at > 86400:     # 長時間執行的伺服器：每天重讀一次
        txt = _polite_get(BASE + "/robots.txt")
        if txt is None:
            if _robots is None:
                return False                                    # 讀不到 robots.txt 就不抓
        else:
            _robots = urllib.robotparser.RobotFileParser()
            _robots.parse(txt.splitlines())
        _robots_at = time.time()
    return _robots.can_fetch(config.USER_AGENT, url)


def fetch_cached(url: str, cache_name: str, max_age_days: float | None = None) -> str | None:
    """max_age_days：快取超過這個天數就重新抓（搜尋結果頁用；食譜頁不設，抓過就不再請求）。"""
    path = config.RAW_HTML / cache_name
    if path.exists() and (max_age_days is None or time.time() - path.stat().st_mtime < max_age_days * 86400):
        return path.read_text(encoding="utf-8")
    if not allowed(url):
        print(f"  robots.txt 不允許：{url}", file=sys.stderr)
        return None
    text = _polite_get(url)
    if text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return text


# ───────────────────────── 解析 ─────────────────────────

def _json_ld(html: str):
    for m in re.finditer(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', html, re.S):
        try:
            yield json.loads(m.group(1))
        except json.JSONDecodeError:
            continue


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def parse_search(html: str) -> list[dict]:
    """搜尋結果頁 → [{id, name, description}]（取 ItemList JSON-LD，順序即站方相關度排序）。"""
    out, seen = [], set()
    for doc in _json_ld(html):
        for node in _walk(doc):
            if node.get("@type") == "ListItem" and "/recipes/" in str(node.get("url", "")):
                m = re.search(r"/recipes/(\d+)", node["url"])
                if m and m.group(1) not in seen:
                    seen.add(m.group(1))
                    name = re.sub(r"\s+by\s+.*$", "", node.get("name", "")).strip()
                    out.append({"id": m.group(1), "name": name,
                                "description": node.get("description", "")})
    return out


def parse_recipe(html: str, rid: str) -> dict | None:
    """食譜頁 → 結構化 dict。食材分組、份量、時間取自 HTML；其餘取自 JSON-LD。"""
    recipe = None
    for doc in _json_ld(html):
        for node in _walk(doc):
            if node.get("@type") == "Recipe":
                recipe = node
                break
        if recipe:
            break
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.select_one("h1#recipe-name")
    if not h1:
        return None
    title = h1.get_text(strip=True)

    groups = []
    for g in soup.select(".ingredients-groups .group"):
        gname = g.select_one(".group-name")
        items = []
        for li in g.select("li.ingredient"):
            n = li.select_one(".ingredient-name")
            u = li.select_one(".ingredient-unit")
            if n and n.get_text(strip=True):
                items.append({"name": n.get_text(strip=True),
                              "amount": u.get_text(strip=True) if u else ""})
        if items:
            groups.append({"group": gname.get_text(strip=True) if gname else "", "items": items})

    steps = []
    if recipe:
        for s in recipe.get("recipeInstructions", []) or []:
            text = s.get("text", "") if isinstance(s, dict) else str(s)
            if text.strip():
                steps.append(htmllib.unescape(text).strip())
    if not steps:
        for s in soup.select(".recipe-step-description-content"):
            steps.append(s.get_text(" ", strip=True))

    def _num(sel):
        el = soup.select_one(sel)
        if el:
            m = re.search(r"\d+", el.get_text())
            return int(m.group()) if m else None
        return None

    desc_el = soup.select_one(".recipe-details-header .description, .recipe-details .description")
    description = desc_el.get_text("\n", strip=True) if desc_el else ""
    if not description:
        meta = soup.select_one('meta[name="description"]')
        description = meta["content"] if meta and meta.get("content") else ""

    image = None
    og = soup.select_one('meta[property="og:image"]')
    if og and og.get("content"):
        image = og["content"]
    elif recipe and recipe.get("image"):
        image = recipe["image"][0] if isinstance(recipe["image"], list) else recipe["image"]

    author = ""
    if recipe and isinstance(recipe.get("author"), dict):
        author = recipe["author"].get("name", "")
    keywords = (recipe or {}).get("keywords") or []
    if isinstance(keywords, str):
        keywords = [k.strip() for k in re.split(r"[,、，]", keywords) if k.strip()]

    return {
        "id": rid,
        "url": f"{BASE}/recipes/{rid}",
        "title": title,
        "author": author,
        "description": description,
        "keywords": keywords,
        "servings": _num(".servings-info .num"),
        "time_min": _num(".time-info .num"),
        "ingredient_groups": groups,
        "steps": steps,
        "image_url": image,
        "published": (recipe or {}).get("datePublished", ""),
    }


def download_image(url: str, rid: str) -> bool:
    path = config.RAW_IMG / f"{rid}.jpg"
    if path.exists() and path.stat().st_size > 2000:
        return True
    url = url.replace("/w:1200/", "/w:640/")          # 檢索用不到原圖解析度，減少對方流量
    data = _polite_get(url, binary=True)
    if not data or len(data) < 2000:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


# ───────────────────────── 主流程 ─────────────────────────

def owner_of(title: str) -> str | None:
    """標題屬於哪一種料理：取標題中出現的最長料理名（「炸雞翅」歸炸雞翅，不歸炸雞）。"""
    best, owner = 0, None
    for dish, names in DISH_ALIASES.items():
        for n in names:
            if len(n) > best and n in title:
                best, owner = len(n), dish
    return owner


def load_raw() -> dict[str, dict]:
    done: dict[str, dict] = {}
    if config.RAW_RECIPES.exists():
        for line in config.RAW_RECIPES.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    return done


def crawl(dishes, per_dish: int, max_pages: int = 3, max_new: int | None = None,
          search_ttl_days: float | None = None, log=print, stop=None) -> list[dict]:
    """回傳這次新增的食譜。max_new：這次最多新增幾篇；stop：可呼叫物件，回傳 True 時提早結束。"""
    config.DATA.mkdir(parents=True, exist_ok=True)
    done = load_raw()
    count: dict[str, int] = {}
    for r in done.values():
        count[r["dish"]] = count.get(r["dish"], 0) + 1
    added: list[dict] = []
    out = config.RAW_RECIPES.open("a", encoding="utf-8")

    def full() -> bool:
        return (max_new is not None and len(added) >= max_new) or bool(stop and stop())

    for name, category, aliases in dishes:
        if full():
            break
        have = count.get(name, 0)
        if have >= per_dish:
            continue
        log(f"[{name}] 已有 {have} 篇")
        for page in range(1, max_pages + 1):
            if have >= per_dish or full():
                break
            q = urllib.parse.quote(name)
            url = f"{BASE}/search/{q}/" + (f"?page={page}" if page > 1 else "")
            html = fetch_cached(url, f"search_{name}_{page}.html", search_ttl_days)
            if not html:
                break
            cands = parse_search(html)
            if not cands:
                break
            for c in cands:
                if have >= per_dish or full():
                    break
                if c["id"] in done:
                    continue
                if owner_of(c["name"]) != name:                 # 標題需含料理名，確保標籤乾淨
                    continue
                rhtml = fetch_cached(f"{BASE}/recipes/{c['id']}", f"recipe_{c['id']}.html")
                if not rhtml:
                    continue
                rec = parse_recipe(rhtml, c["id"])
                if not rec or not rec["image_url"] or not rec["steps"] or not rec["ingredient_groups"]:
                    continue
                if not download_image(rec["image_url"], rec["id"]):
                    continue
                rec["dish"] = name
                rec["category"] = category
                done[rec["id"]] = rec
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                added.append(rec)
                have += 1
                log(f"   + {rec['id']} {rec['title']}")
    out.close()
    log(f"完成，新增 {len(added)} 篇，共 {len(done)} 篇食譜 → {config.RAW_RECIPES}")
    return added


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dish", help="只爬指定小吃")
    ap.add_argument("--per-dish", type=int, default=config.PER_DISH)
    args = ap.parse_args()
    dishes = [d for d in DISHES if not args.dish or d[0] == args.dish]
    crawl(dishes, args.per_dish, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
