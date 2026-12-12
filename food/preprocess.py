"""Part 2 — Text and Image Preprocessing（並呼叫 Part 5 做營養估算），輸出結構化資料庫 recipes.json。

    python -m food.preprocess

文字：全形→半形（NFKC）、去 emoji／網址／hashtag、壓縮空白、去掉站方樣板字。
圖片：解碼檢查 → 轉 RGB → 最長邊縮到 512 → 重新存成 JPEG；壞圖與重複圖（內容雜湊相同）剔除。
結構化欄位：標準食材、主食材、葷素／海鮮／肉種／辣度／烹調法標籤、時間、份數、營養。
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata

from PIL import Image, ImageOps

from . import config, nutrition

_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️‍⭐⭕〰〽]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_HASHTAG = re.compile(r"#\S+")

STAPLE_KINDS = {"spice", "sauce", "oil", "sugar", "water", "aromatic", "aromatic_fried", "starch"}
NON_VEG_KINDS = {"meat", "seafood", "seafood_dry", "processed"}
NON_VEG_CANON = {"豬油", "蠔油", "魚露", "高湯", "肉燥", "味精"}
VEG_OK_PROCESSED = set()
MEAT_TYPES = {"豬": "豬肉", "雞": "雞肉", "牛": "牛肉", "鴨": "鴨肉", "鵝": "鵝肉", "羊": "羊肉"}
PORK_PROCESSED = {"香腸", "培根", "火腿", "貢丸", "肉鬆", "肉燥", "肉羹", "米血糕"}
SPICY_CANON = {"辣椒", "辣油", "辣椒醬", "豆瓣醬", "辣椒粉", "花椒"}
METHODS = [("炸", r"油炸|酥炸|炸至|炸到|下鍋炸|炸熟|炸酥|回炸|氣炸|油溫"), ("煎", r"煎"), ("炒", r"炒"),
           ("蒸", r"蒸|電鍋"), ("滷", r"滷|燉|燜|焢|爌"), ("烤", r"烤"), ("湯", r"湯|羹|煮滾|熬"),
           ("涼拌／冰", r"涼拌|冰鎮|冷藏|冰塊|冷凍")]


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = _URL.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _EMOJI.sub("", s)
    s = re.sub(r"[ \t　]+", " ", s)
    s = re.sub(r"\s*\n\s*", "\n", s)
    return s.strip()


def clean_description(s: str) -> str:
    s = clean_text(s)
    s = re.sub(r"^描述\n?", "", s)
    s = re.sub(r"【?關鍵字】?[:：].*$", "", s, flags=re.S)
    return s.strip()


def clean_title(s: str) -> str:
    s = clean_text(s).replace("\n", " ")
    return re.sub(r"\s+", " ", s).strip(" -|｜/、,，")


def process_image(rid: str) -> tuple[int, int, str] | None:
    src = config.RAW_IMG / f"{rid}.jpg"
    dst = config.IMG_DIR / f"{rid}.jpg"
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if min(im.size) < 120:
                return None
            im.thumbnail((512, 512), Image.LANCZOS)
            digest = hashlib.md5(im.resize((32, 32)).tobytes()).hexdigest()
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=88)
            return im.size[0], im.size[1], digest
    except Exception:
        return None


def estimate_time(steps: list[str]) -> int | None:
    """作者沒填時間時，從步驟文字裡的「N 分鐘／N 小時」粗估（只是下限）。"""
    total = 0.0
    for s in steps:
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:~|-|至|到)?\s*(\d+(?:\.\d+)?)?\s*(分鐘|分|小時|hr|min)", s):
            v = float(m.group(2) or m.group(1))
            total += v * 60 if m.group(3) in ("小時", "hr") else v
        if "半小時" in s:
            total += 30
        if re.search(r"隔夜|一晚|一夜", s):
            total += 480
    if not total:
        return None
    return int(total + 3 * len(steps))                  # 每個步驟再加約 3 分鐘的備料／操作時間


def derive(rec: dict, est: dict) -> dict:
    """由食材對應結果推出結構化標籤。"""
    canon_grams: dict[str, float] = {}
    kinds: dict[str, str] = {}
    for it in est["items"]:
        if it["canon"]:
            canon_grams[it["canon"]] = canon_grams.get(it["canon"], 0.0) + (it["grams"] or 0.0)
            kinds[it["canon"]] = it["kind"]
    core = [c for c in canon_grams if kinds[c] not in STAPLE_KINDS]
    main = sorted(core, key=lambda c: -canon_grams[c])[:6]
    meats = set()
    for c in canon_grams:
        if kinds[c] == "meat":
            for ch, label in MEAT_TYPES.items():
                if c.startswith(ch) or (ch == "雞" and c in ("全雞", "火雞肉")):
                    meats.add(label)
        if c in PORK_PROCESSED:
            meats.add("豬肉")
    seafood = any(kinds[c] == "seafood" for c in canon_grams) or bool({"魚丸", "甜不辣"} & set(canon_grams))
    title = rec["title"]
    vegetarian = (not any(kinds[c] in NON_VEG_KINDS for c in canon_grams)
                  and not (NON_VEG_CANON & set(canon_grams))
                  and not re.search(r"肉|雞|豬|牛|羊|鴨|鵝|魚|蝦|蚵|蟹|海鮮|排骨|香腸|培根|餛飩|水餃|鍋貼|貢丸|腸|肚|四神|小籠|燒賣|親子", re.sub(r"素\S{0,3}", "", title)))
    if not core:                                         # 沒有任何可辨識的主食材：不敢斷定是素的
        vegetarian = False
    if re.search(r"素食|全素|純素|蔬食|vegan|蛋奶素", title, re.I) and not any(kinds[c] == "meat" for c in canon_grams):
        vegetarian = True
    text = title + " " + " ".join(rec["steps"])
    methods = []
    for name, pat in METHODS:
        n = len(re.findall(pat, text))
        if n and (n >= 2 or re.search(pat, title)):
            methods.append(name)
    return {
        "ingredients": sorted(canon_grams),
        "core_ingredients": core,
        "main_ingredients": main,
        "tags": {
            "seafood": seafood, "meats": sorted(meats), "vegetarian": vegetarian,
            "egg": any(kinds[c] == "egg" for c in canon_grams),
            "dairy": any(kinds[c] == "dairy" for c in canon_grams),
            "spicy": bool(SPICY_CANON & set(canon_grams)) or bool(re.search(r"麻辣|香辣|辣味|川味", title)),
            "methods": methods,
        },
    }


def clip_texts(r: dict) -> list[str]:
    """給 CLIP 文字編碼器的短句（Chinese-CLIP 的文字長度上限約 52 token，所以拆成數句再平均）。"""
    # 注意：不放入爬蟲的料理名／類別標籤（那是評估用的標準答案），只用食譜本身的內容
    texts = [r["title"]]
    main = "、".join(r["main_ingredients"][:6])
    if main:
        texts.append(f"食材有{main}")
    if r["description"]:
        texts.append(r["description"].replace("\n", " ")[:48])
    return texts


def run():
    raw = [json.loads(l) for l in config.RAW_RECIPES.read_text(encoding="utf-8").split("\n") if l.strip()]
    out, seen_img, dropped = [], set(), {"image": 0, "duplicate": 0, "empty": 0}
    for rec in raw:
        rec["title"] = clean_title(rec["title"])
        rec["description"] = clean_description(rec.get("description", ""))
        rec["steps"] = [t for t in (clean_text(s) for s in rec["steps"]) if t]
        for g in rec["ingredient_groups"]:
            g["group"] = clean_text(g.get("group", ""))
            for it in g["items"]:
                it["name"] = clean_text(it["name"])
                it["amount"] = clean_text(it.get("amount", ""))
        if not rec["title"] or not rec["steps"]:
            dropped["empty"] += 1
            continue
        img = process_image(rec["id"])
        if not img:
            dropped["image"] += 1
            continue
        w, h, digest = img
        if digest in seen_img:
            dropped["duplicate"] += 1
            continue
        seen_img.add(digest)
        est = nutrition.estimate(rec)
        r = {
            "id": rec["id"], "url": rec["url"], "title": rec["title"], "author": rec.get("author", ""),
            "source": "愛料理 iCook", "dish": rec["dish"], "category": rec["category"],
            "description": rec["description"], "keywords": rec.get("keywords", []),
            "servings": est["servings"], "servings_estimated": est["servings_estimated"],
            "time_min": rec.get("time_min"), "time_estimated": False,
            "ingredient_groups": rec["ingredient_groups"], "steps": rec["steps"],
            "image": f"{rec['id']}.jpg", "image_w": w, "image_h": h,
            "nutrition": est,
        }
        if not r["time_min"]:
            m = re.search(r"(\d+)\s*分鐘", r["title"])     # 標題自己寫了「30分鐘上桌」
            t = int(m.group(1)) if m else estimate_time(rec["steps"])
            if t:
                r["time_min"], r["time_estimated"] = t, True
        r.update(derive(rec, est))
        r["clip_texts"] = clip_texts(r)
        out.append(r)
    config.RECIPES.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"輸入 {len(raw)} 篇 → 保留 {len(out)} 篇；剔除 {dropped}")
    print(f"→ {config.RECIPES}")
    return out


if __name__ == "__main__":
    run()
