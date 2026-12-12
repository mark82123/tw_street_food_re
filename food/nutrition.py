"""Part 5 — Nutrition and Calorie Estimation。

流程：食材名稱正規化 → 對應標準食材 / TFDA 樣品 → 份量字串解析成克數 → 累加 → 除以份數。

    python -m food.nutrition --check                 # 檢查知識表的 TFDA 名稱是否都能解析
    python -m food.nutrition "雞蛋" "2顆"            # 單筆測試

這是「估算」：家常食譜的份量寫法很自由（適量、1 碗、半顆…），所以每一筆都回報
對應方式（match）與克數來源（basis），並彙整成整道菜的信心度（coverage）。
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from functools import lru_cache

from . import config
from .ingredients import (DENSITY, DENSITY_OVERRIDE, INGREDIENTS, MANUAL, PIECE,
                          SUFFIX_FALLBACK, UNIT_DEFAULT, VAGUE_GRAMS)

NUTRIENTS = ["kcal", "protein", "fat", "carb", "fiber", "sodium_mg"]

# ───────────────────────── TFDA 與知識表 ─────────────────────────


class FoodDB:
    def __init__(self):
        from . import tfda
        self.foods = tfda.build()
        self.by_name = {f["name"]: f for f in self.foods}
        self.canon: dict[str, dict] = {}       # 標準名 → {tfda, kind, nutr}
        self.keys: dict[str, str] = {}         # 任一寫法 → 標準名
        self.unresolved: list[str] = []
        for canon, tname, kind, alts in INGREDIENTS:
            food = self._resolve(tname) if tname else None
            if tname and not food:
                self.unresolved.append(f"{canon} → {tname}")
            nutr = None
            if food:
                nutr = {k: food.get(k) or 0.0 for k in NUTRIENTS}
            elif canon in MANUAL:
                nutr = dict(MANUAL[canon])
            self.canon[canon] = {"canon": canon, "kind": kind, "nutr": nutr,
                                 "tfda_id": food["id"] if food else None,
                                 "tfda_name": food["name"] if food else None,
                                 "tfda_category": food["category"] if food else None,
                                 "unit_weight": food.get("unit_weight") if food else None}
            for k in [canon] + alts:
                self.keys.setdefault(k, canon)
        self._key_list = sorted(self.keys, key=len, reverse=True)
        # 直接用 TFDA 名稱／俗名（長度 ≥ 2）當後備索引
        self.tfda_names: dict[str, dict] = {}
        for f in sorted(self.foods, key=lambda f: (not f["is_average"], len(f["name"]))):
            base = re.sub(r"平均值.*$|\(.*?\)|（.*?）", "", f["name"]).strip()
            for n in [f["name"], base] + f["aliases"]:
                if len(n) >= 2:
                    self.tfda_names.setdefault(n, f)

    def _resolve(self, name: str):
        if name in self.by_name:
            return self.by_name[name]
        if name + "平均值" in self.by_name:
            return self.by_name[name + "平均值"]
        cands = [f for f in self.foods if f["name"].startswith(name)]
        cands.sort(key=lambda f: (not f["is_average"], len(f["name"])))
        return cands[0] if cands else None


@lru_cache(maxsize=1)
def db() -> FoodDB:
    return FoodDB()


# ───────────────────────── 食材名稱正規化 ─────────────────────────

_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️‍⭐⭕]")
_PAREN = re.compile(r"[\(（\[【〔<＜].*?[\)）\]】〕>＞]")
_CUT = re.compile(r"(切|剁|拍|磨|刨|去|洗|泡|擦|壓|剝|撕|汆|燙|蒸熟|煮熟|炒香|炸過|退冰|瀝乾|打散|過篩|備用).*$")
_PREFIX = re.compile(r"^(新鮮|冷凍|有機|市售|現成|自製|自家|台灣|台式|日式|日本|美國|進口|國產|無糖|無鹽|純|特級|"
                     r"熟|生的|生|乾燥|大顆|小顆|大|小|帶皮|去皮|去骨|帶骨|無骨|切片|切絲|薄切|厚切|手切|粗|細|"
                     r"冷壓|初榨|常溫|室溫|冰|熱|溫|煮熟的|隔夜|傳統|古早味|一般|任何|喜歡的|其他|純釀)+")


_VARIANT = str.maketrans("塩盐葱姜猪蚝黄鸡鱼虾酱汤面盐炖卤馅饭饼头鲜干蒜椰萎鼓",
                         "鹽鹽蔥薑豬蠔黃雞魚蝦醬湯麵鹽燉滷餡飯餅頭鮮乾蒜椰荽豉")
_SHAPE = re.compile(r"(絲|丁|末|片|塊|段|碎|泥|粒|圈|珠|條|花|絞肉)$")
_SEASONING_END = re.compile(r"(醬|粉|油|汁|水|酒|醋|湯|露|膏|糖|鹽)$")


def normalize_name(name: str) -> str:
    s = unicodedata.normalize("NFKC", name or "").translate(_VARIANT)
    s = _EMOJI.sub("", s)
    s = _PAREN.sub("", s)
    s = re.split(r"[/、,，;；:：\|]|或是|或者|或|or|OR|\+|&", s)[0]
    s = re.sub(r"[\s\*\-—–~～．。.!！?？#\"'“”「」『』]+", "", s)
    s = re.sub(r"^[A-Za-z0-9]+(?=[一-鿿])", "", s)      # 品牌英數前綴
    s = re.sub(r"(?<=[\u4e00-\u9fff])[A-Za-z0-9 ]+$", "", s)   # 「米 rice」「洋蔥 onion」
    s = _CUT.sub("", s) or s
    if s in db().keys:                                   # 「大排」「小白菜」本身就是食材名，不剝前綴
        return s
    s2 = _PREFIX.sub("", s)
    return s2 or s


def match_ingredient(name: str) -> dict | None:
    """回傳 {canon, kind, nutr, tfda_name, match}；match ∈ exact / alias / tfda / generic。"""
    d = db()
    raw = unicodedata.normalize("NFKC", name or "").strip()
    n = normalize_name(name)
    if not n:
        return None
    for cand, how in ((raw, "exact"), (n, "exact")):
        if cand in d.keys:
            return dict(d.canon[d.keys[cand]], match=how)
    stripped = _SHAPE.sub("", n)
    if stripped != n and stripped in d.keys:             # 洋蔥絲 → 洋蔥（不要被「蔥絲」搶走）
        return dict(d.canon[d.keys[stripped]], match="exact")
    if n.startswith("素") and len(n) >= 3 and not _SEASONING_END.search(n):
        return dict(d.canon["素肉"], match="alias")       # 素肉絲、素火腿、素蚵仔…
    seasoning = bool(_SEASONING_END.search(n))           # 「排骨雞麵醬」是醬不是排骨
    # 先比對 TFDA 完整樣品名（例如「蠔油」「木耳」這類已是標準名的）
    if n in d.tfda_names:
        return _from_tfda(d.tfda_names[n], n, "tfda")
    # 知識表關鍵字包含比對：中文中心語在後 → 結束位置越後越優先，其次越長越好
    best = None
    for k in d._key_list:
        if len(k) < 2:
            continue
        i = n.rfind(k)
        if i >= 0 and (not seasoning or i + len(k) == len(n)):
            score = (i + len(k), len(k))
            if best is None or score > best[0]:
                best = (score, k)
    if best and best[0][1] >= 2:
        return dict(d.canon[d.keys[best[1]]], match="alias")
    # TFDA 名稱包含比對
    bestf = None
    for tn, f in d.tfda_names.items():
        if len(tn) >= 2 and tn in n and (not seasoning or n.endswith(tn)):
            score = (n.rfind(tn) + len(tn), len(tn))
            if bestf is None or score > bestf[0]:
                bestf = (score, f)
    if bestf:
        return _from_tfda(bestf[1], n, "tfda")
    # 單字關鍵字（蛋、蔥、薑、蒜、鹽、糖、油、水、米、麵、飯…）
    if n in d.keys:
        return dict(d.canon[d.keys[n]], match="alias")
    for suf, canon in SUFFIX_FALLBACK:
        if n.endswith(suf):
            return dict(d.canon[canon], match="generic")
    return None


_CAT_KIND = {"魚貝類": "seafood", "肉類": "meat", "蛋類": "egg", "乳品類": "dairy", "蔬菜類": "veg",
             "菇類": "mushroom", "水果類": "fruit", "豆類": "bean", "穀物類": "grain", "澱粉類": "veg",
             "糖類": "sugar", "油脂類": "oil", "調味料及香辛料類": "sauce", "堅果及種子類": "nut",
             "加工調理食品及其他類": "processed", "糕餅點心類": "processed", "飲料類": "drink", "藻類": "veg"}


def _from_tfda(f: dict, name: str, how: str) -> dict:
    return {"canon": name, "kind": _CAT_KIND.get(f["category"], "other"),
            "nutr": {k: f.get(k) or 0.0 for k in NUTRIENTS}, "tfda_id": f["id"], "tfda_name": f["name"],
            "tfda_category": f["category"], "unit_weight": f.get("unit_weight"), "match": how}


# ───────────────────────── 份量解析 ─────────────────────────

_CN = {"零": 0, "一": 1, "ㄧ": 1, "壹": 1, "二": 2, "兩": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6,
       "七": 7, "八": 8, "九": 9, "十": 10, "半": 0.5}
_FRAC = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125}
_VAGUE = re.compile(r"適量|少許|少量|些許|隨意|依喜好|依個人|喜好|酌量|一點|一些|隨喜|適當|看個人|自行|視情況|"
                    r"若干|可省略|可有可無|斟酌|調味用|裝飾")
_WEIGHT = {"公斤": 1000, "kg": 1000, "公克": 1, "克": 1, "g": 1, "gram": 1, "grams": 1, "台斤": 600,
           "斤": 600, "兩": 37.5, "磅": 454, "lb": 454, "盎司": 28.35, "oz": 28.35, "mg": 0.001}
_VOLUME = {"毫升": 1, "ml": 1, "cc": 1, "c.c.": 1, "c.c": 1, "公升": 1000, "l": 1000, "升": 1000,
           "大匙": 15, "大湯匙": 15, "湯匙": 15, "tbsp": 15, "匙": 15, "大勺": 15, "勺": 15, "瓢": 15,
           "小匙": 5, "茶匙": 5, "tsp": 5, "小湯匙": 5, "小勺": 5,
           "米杯": 180, "量米杯": 180, "鍋鏟": 30, "斗": 8000, "杯": 240, "cup": 240, "碗": 250, "飯碗": 250, "小碗": 200, "大碗": 400}
_UNITS = sorted(set(_WEIGHT) | set(_VOLUME) | set(UNIT_DEFAULT) |
                {"小塊", "大塊", "小把", "大把", "小條", "半隻", "整顆", "頭", "小顆", "大顆", "小片", "大片",
                 "小包", "大包", "小撮", "小段", "小根", "大根", "小朵", "大朵", "小盒", "小罐", "小瓶"},
                key=len, reverse=True)
_NUM = r"(?:\d+(?:\.\d+)?)"


def _cn_number(s: str):
    """一～九十九、半、一又二分之一 之類。"""
    if not s:
        return None
    if s == "半":
        return 0.5
    if all(c in _CN for c in s):
        if s == "十":
            return 10.0
        if len(s) == 1:
            return float(_CN[s])
        if s[0] == "十":
            return 10.0 + _CN[s[1]]
        if len(s) == 2 and s[1] == "十":
            return _CN[s[0]] * 10.0
        if len(s) == 2 and s[1] == "半":
            return _CN[s[0]] + 0.5
        if len(s) == 3 and s[1] == "十":
            return _CN[s[0]] * 10.0 + _CN[s[2]]
    return None


def parse_amount(text: str) -> tuple[float | None, str | None, bool]:
    """「8~10顆」→ (9.0, '顆', False)；「適量」→ (None, None, True)；「1又1/2大匙」→ (1.5, '大匙', False)。"""
    s = unicodedata.normalize("NFKC", text or "").strip().lower()
    s = _EMOJI.sub("", s)
    for k, v in _FRAC.items():
        s = s.replace(k, f" {v} ")
    s = re.sub(r"[\(（].*?[\)）]", "", s)
    s = s.replace("約", "").replace("大約", "").replace("左右", "").replace(" ", "")
    if not s:
        return None, None, True
    qty = None
    rest = s
    m = re.match(rf"({_NUM})又({_NUM})/({_NUM})", s)
    if m:
        qty = float(m.group(1)) + float(m.group(2)) / float(m.group(3)); rest = s[m.end():]
    if qty is None:
        m = re.match(rf"({_NUM})/({_NUM})", s)
        if m and float(m.group(2)) != 0:
            qty = float(m.group(1)) / float(m.group(2)); rest = s[m.end():]
    if qty is None:
        m = re.match(rf"({_NUM})(?:~|-|–|—|～|至|到)({_NUM})", s)
        if m:
            qty = (float(m.group(1)) + float(m.group(2))) / 2; rest = s[m.end():]
    if qty is None:
        m = re.match(rf"({_NUM})", s)
        if m:
            qty = float(m.group(1)); rest = s[m.end():]
            m2 = re.match(r"又?半", rest)                 # 1個半、2杯半 另外處理於下
            if m2 and rest.startswith("又"):
                qty += 0.5; rest = rest[m2.end():]
    if qty is None:
        m = re.match(r"([零一ㄧ壹二兩两三四五六七八九十半]+)", s)
        if m:
            v = _cn_number(m.group(1))
            if v is not None:
                qty = v; rest = s[m.end():]
    if qty is None:
        # 單位在前（「g 300」極少見）或純描述
        m = re.search(rf"({_NUM})", s)
        if m and not _VAGUE.search(s):
            qty = float(m.group(1)); rest = s[m.end():] or s[:m.start()]
        else:
            return None, None, True
    unit = None
    for u in _UNITS:
        if rest.startswith(u):
            unit = u
            if rest[len(u):].startswith("半"):          # 「1碗半」
                qty += 0.5
            break
    if unit is None:
        for u in _UNITS:                                 # 單位前有修飾字：「大顆 2」「平匙」
            if u in rest:
                unit = u
                break
    return qty, unit, False


_SIZE = {"小": 0.6, "大": 1.5}
_DRY = {"seafood_dry", "mushroom_dry", "fruit_dry", "spice", "aromatic_fried", "nut", "starch", "sugar"}


def to_grams(info: dict | None, qty, unit, vague: bool) -> tuple[float | None, str]:
    """回傳 (克數, basis)；basis ∈ weight / volume / piece / default / vague / unknown。"""
    kind = info["kind"] if info else "other"
    canon = info["canon"] if info else ""
    if vague or qty is None:
        return float(VAGUE_GRAMS.get(kind, 10)), "vague"
    dry = 0.15 if kind in _DRY else 1.0                  # 乾貨／香料「1 包、1 把」遠比生鮮輕
    if unit in _WEIGHT:
        return qty * _WEIGHT[unit], "weight"
    table = PIECE.get(canon, {})
    if unit and unit in table:
        return qty * table[unit], "piece"
    if unit in _VOLUME:
        dens = DENSITY_OVERRIDE.get(canon, DENSITY.get(kind, 0.9))
        return qty * _VOLUME[unit] * dens, "volume"
    if unit is None:
        if "*" in table:
            return qty * table["*"], "piece"
        if qty >= 20:                                    # 「300」沒寫單位：多半是克
            return qty, "weight"
        return qty * UNIT_DEFAULT["個"] * dry, "default"
    scale = 1.0
    base_unit = unit
    if len(unit) > 1 and unit[0] in _SIZE and unit[1:] in (set(UNIT_DEFAULT) | set(table)):
        scale, base_unit = _SIZE[unit[0]], unit[1:]
    if base_unit in table:
        return qty * table[base_unit] * scale, "piece"
    if "*" in table and base_unit not in ("包", "盒", "罐", "瓶", "袋", "碗", "鍋", "盤", "把", "份", "人份"):
        return qty * table["*"] * scale, "piece"
    uw = info.get("unit_weight") if info else None
    if uw and base_unit in ("顆", "個", "條", "根", "支", "隻", "尾") and 1 < uw < 800:
        return qty * uw * scale, "piece"
    if base_unit in UNIT_DEFAULT:
        return qty * UNIT_DEFAULT[base_unit] * scale * dry, "default"
    return None, "unknown"


# ───────────────────────── 整道食譜 ─────────────────────────

_EQUIP = re.compile(r"鍋|烤箱|電鍋|氣炸|模具|竹籤|牙籤|烘焙紙|保鮮膜|棉繩|粽葉|粽繩|紗布|濾網|刮刀|擀麵棍|蒸籠|"
                    r"鋁箔|塑膠袋|袋子|噴槍|容器|碗公|盤子|攪拌機|調理機|果汁機|電烤盤|鐵板|烤盤|紙模|荷葉|月桃葉")
_FRY = re.compile(r"炸|油鍋|酥炸|油溫")


def estimate(recipe: dict) -> dict:
    """輸入爬蟲的 recipe dict，回傳 {items, total, per_serving, servings, coverage, …}。"""
    text = recipe.get("title", "") + " ".join(recipe.get("steps", []))
    deep_fry = bool(_FRY.search(text))
    items = []
    total = {k: 0.0 for k in NUTRIENTS}
    n_real = n_matched = n_measured = 0
    for g in recipe.get("ingredient_groups", []):
        gname = g.get("group", "")
        if re.search(r"器材|工具|器具|設備|用具", gname):
            continue
        for it in g["items"]:
            name, amount = it["name"], it.get("amount", "")
            if _EQUIP.search(name) and not re.search(r"火鍋料|鍋巴|鍋貼|鍋燒", name):
                continue
            info = match_ingredient(name)
            qty, unit, vague = parse_amount(amount)
            grams, basis = to_grams(info, qty, unit, vague)
            row = {"name": name, "amount": amount, "group": gname,
                   "canon": info["canon"] if info else None,
                   "kind": info["kind"] if info else None,
                   "tfda": info.get("tfda_name") if info else None,
                   "match": info["match"] if info else None,
                   "grams": None, "basis": basis, "note": ""}
            n_real += 1
            if info and info["nutr"] is not None and grams is not None:
                eff = grams
                if info["kind"] == "oil" and grams >= 100 and info["canon"] in ("食用油", "豬油") and deep_fry:
                    eff = grams * 0.12                    # 炸油不會全部吃下肚：以吸油率約 12% 估
                    row["note"] = "油炸用油，以吸油約 12% 計"
                elif info["kind"] == "water":
                    eff = grams
                row["grams"] = round(grams, 1)
                row["grams_counted"] = round(eff, 1)
                for k in NUTRIENTS:
                    v = info["nutr"].get(k) or 0.0
                    row[k] = round(v * eff / 100.0, 1)
                    total[k] += v * eff / 100.0
                n_matched += 1
                if basis in ("weight", "volume", "piece"):
                    n_measured += 1
            items.append(row)
    servings = recipe.get("servings")
    servings_estimated = False
    if not servings or servings <= 0:
        servings = int(min(10, max(1, round(total["kcal"] / 500.0)))) if total["kcal"] else 1
        servings_estimated = True
    elif total["kcal"] / servings > 1800:                # 作者填的份數明顯對不上總量（例：14 斤糯米寫 10 人份）
        servings = int(max(1, round(total["kcal"] / 600.0)))
        servings_estimated = True
    per = {k: round(v / servings, 1) for k, v in total.items()}
    total = {k: round(v, 1) for k, v in total.items()}
    matched_ratio = n_matched / n_real if n_real else 0.0
    measured_ratio = n_measured / n_real if n_real else 0.0
    score = 0.6 * matched_ratio + 0.4 * measured_ratio
    confidence = "高" if score >= 0.8 else "中" if score >= 0.55 else "低"
    return {"items": items, "total": total, "per_serving": per, "servings": servings,
            "servings_estimated": servings_estimated,
            "coverage": {"ingredients": n_real, "matched": n_matched, "measured": n_measured,
                         "matched_ratio": round(matched_ratio, 2), "measured_ratio": round(measured_ratio, 2),
                         "confidence": confidence}}


def main():
    d = db()
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        print(f"知識表 {len(d.canon)} 種標準食材、{len(d.keys)} 種寫法；TFDA {len(d.foods)} 筆")
        for u in d.unresolved:
            print("  無法解析：", u)
        for c, v in d.canon.items():
            if v["nutr"] is None:
                print("  沒有營養資料：", c)
        return
    name = sys.argv[1]
    amount = sys.argv[2] if len(sys.argv) > 2 else ""
    info = match_ingredient(name)
    q, u, v = parse_amount(amount)
    print(json.dumps({"info": info, "qty": q, "unit": u, "vague": v, "grams": to_grams(info, q, u, v)},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
