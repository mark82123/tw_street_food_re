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
# (名稱, 樣式, 步驟裡至少出現幾次才算；標題出現一次就算)
# 「冷藏」「冷凍」多半是醃肉或保存的步驟，不代表成品是冷的；只有接著「凝固／定型／食用」才算
_COLD = (r"涼拌|冰鎮|冰塊|冰涼|涼麵|涼皮|冰沙|刨冰|剉冰|冷泡|冷[藏凍](?:至|到)(?:凝固|定型|成形)"
         r"|(?:冷[藏凍]|冰箱)[^。，,；;]{0,10}(?:凝固|定型|成形|食用|享用|更好吃|更美味|開動|即完成)"
         r"|冰[過了]?[再後]?(?:吃|喝|食用|享用)")
METHODS = [("炸", r"油炸|酥炸|炸至|炸到|下鍋炸|炸熟|炸酥|回炸|氣炸|油溫", 1), ("煎", r"煎", 1),
           ("炒", r"炒(?!鍋)", 1), ("蒸", r"蒸|電鍋", 1), ("滷", r"滷|燉|燜|焢|爌", 1), ("烤", r"烤(?!肉醬|盤紙)", 1),
           ("湯", r"湯(?![匙勺])|羹|煮滾|熬", 2), ("涼拌／冰", _COLD, 1)]


# 廚具：先看步驟／標題有沒有明講，沒講的再由烹調法推（煎炒炸 → 平底鍋／炒鍋；滷、煮湯 → 湯鍋；蒸 → 蒸鍋）
EQUIPMENT = ["平底鍋／炒鍋", "湯鍋", "電鍋", "蒸籠／蒸鍋", "烤箱", "氣炸鍋", "微波爐", "果汁機／調理機", "壓力鍋",
             "攪拌機／打蛋器", "專用機器／模具"]
_EQUIP_PAT = [
    ("電鍋", r"電鍋|電子鍋|外鍋"), ("烤箱", r"烤箱|上火|下火|上下火"), ("氣炸鍋", r"氣炸"), ("微波爐", r"微波"),
    ("果汁機／調理機", r"果汁機|調理機|料理機|食物處理機|攪拌棒|均質機"), ("壓力鍋", r"壓力鍋|快鍋|萬用鍋"),
    ("蒸籠／蒸鍋", r"蒸籠|蒸鍋|蒸爐|水波爐"), ("平底鍋／炒鍋", r"平底鍋|炒鍋|不沾鍋|鍋鏟"),
    ("湯鍋", r"湯鍋|燉鍋|鑄鐵鍋|砂鍋|深鍋"), ("攪拌機／打蛋器", r"攪拌機|打蛋器|麵包機"),
    ("專用機器／模具", r"鬆餅機|雞蛋糕[機模]|章魚燒[烤機]|車輪餅[機模]|製麵機|刨冰機|烤盤機"),
]


_PAN = r"煎|炒|油炸|酥炸|炸至|炸到|下鍋炸|炸熟|回炸|油溫|熱鍋|起油鍋|爆香"
_POT = r"煮滾|煮熟|水煮|煮至|煮到|煮開|煮軟|熬|滷|燉|汆燙|川燙|燙熟|滾水|水滾|煮\s*\d+\s*分"
_STOVE = r"滾水|水滾|汆燙|川燙|燙熟|煮滾|煮開"


def derive_equipment(text: str, methods: list[str]) -> list[str]:
    """推出來的是「至少需要」的廚具；步驟寫得很簡略的食譜可能漏掉。"""
    eq = {name for name, pat in _EQUIP_PAT if re.search(pat, text)}
    if re.search(_PAN, text.replace("氣炸", "")):
        eq.add("平底鍋／炒鍋")
    if not eq & {"壓力鍋", "湯鍋"} and re.search(_STOVE if "電鍋" in eq else _POT, text):
        eq.add("湯鍋")
    if "蒸" in text and not eq & {"電鍋", "蒸籠／蒸鍋"}:
        eq.add("蒸籠／蒸鍋")
    if "烤" in methods and not eq & {"烤箱", "氣炸鍋"}:
        eq.add("烤箱")
    return [e for e in EQUIPMENT if e in eq]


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
    for name, pat, need in METHODS:
        if len(re.findall(pat, text)) >= need or re.search(pat, title):
            methods.append(name)
    # 甜品與飲料提到冷藏／冰時，成品通常就是冰的（布丁、奶酪、冷泡茶）；鹹食的冷藏多半只是醃或保存
    if "涼拌／冰" not in methods and rec.get("category") in ("甜品", "飲料") and re.search(r"冷藏|冰(?!糖|箱冷凍)", text):
        methods.append("涼拌／冰")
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
            "equipment": derive_equipment(text, methods),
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


def process(rec: dict, seen_img: set, dropped: dict) -> dict | None:
    """一筆爬蟲紀錄 → 資料庫的一筆；不合格回傳 None。"""
    rec = json.loads(json.dumps(rec))                      # 不要改到呼叫端的物件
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
        return None
    img = process_image(rec["id"])
    if not img:
        dropped["image"] += 1
        return None
    w, h, digest = img
    if digest in seen_img:
        dropped["duplicate"] += 1
        return None
    seen_img.add(digest)
    est = nutrition.estimate(rec)
    r = {
        "id": rec["id"], "url": rec["url"], "title": rec["title"], "author": rec.get("author", ""),
        "source": "愛料理 iCook", "dish": rec["dish"], "category": rec["category"],
        "description": rec["description"], "keywords": rec.get("keywords", []),
        "servings": est["servings"], "servings_estimated": est["servings_estimated"],
        "time_min": rec.get("time_min"), "time_estimated": False,
        "ingredient_groups": rec["ingredient_groups"], "steps": rec["steps"],
        "image": f"{rec['id']}.jpg", "image_w": w, "image_h": h, "image_digest": digest,
        "nutrition": est,
    }
    if not r["time_min"]:
        m = re.search(r"(\d+)\s*分鐘", r["title"])     # 標題自己寫了「30分鐘上桌」
        t = int(m.group(1)) if m else estimate_time(rec["steps"])
        if t:
            r["time_min"], r["time_estimated"] = t, True
    r.update(derive(rec, est))
    r["clip_texts"] = clip_texts(r)
    return r


def run(incremental: bool = False, write: bool = True, log=print) -> list[dict]:
    """incremental：保留 recipes.json 既有的紀錄，只處理新爬到的（伺服器背景更新用）。"""
    raw = [json.loads(l) for l in config.RAW_RECIPES.read_text(encoding="utf-8").split("\n") if l.strip()]
    out, seen_img, dropped = [], set(), {"image": 0, "duplicate": 0, "empty": 0}
    known: set[str] = set()
    if incremental and config.RECIPES.exists():
        out = json.loads(config.RECIPES.read_text(encoding="utf-8"))
        known = {r["id"] for r in out}
        seen_img = {r.get("image_digest") for r in out if r.get("image_digest")}
    for rec in raw:
        if rec["id"] in known:
            continue
        known.add(rec["id"])
        r = process(rec, seen_img, dropped)
        if r:
            out.append(r)
    if write:
        save(out)
    log(f"輸入 {len(raw)} 篇 → 資料庫 {len(out)} 篇；這次剔除 {dropped}")
    return out


def save(recipes: list[dict]) -> None:
    tmp = config.RECIPES.with_suffix(".tmp")
    tmp.write_text(json.dumps(recipes, ensure_ascii=False), encoding="utf-8")
    tmp.replace(config.RECIPES)


if __name__ == "__main__":
    run()
