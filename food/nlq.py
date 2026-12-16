"""加分項 1 — Natural Language Question Answering：把自然語言需求拆成「結構化條件」。

    「我想找一道適合兩個人吃、含有海鮮，而且製作時間不超過 30 分鐘的台灣料理」
      → {servings: 2, seafood: True, max_time: 30}

CLIP 的向量無法可靠地表達數字與否定（30 分鐘、不要辣、熱量低），所以這些條件
改由規則解析後到結構化資料庫做篩選；剩下的語意仍交給 CLIP。純規則、無外部 API。
"""
from __future__ import annotations

import re
import unicodedata

from . import nutrition
from .dishes import CATEGORIES, DISH_ALIASES
from .ingredients import family

_CN = {"一": 1, "二": 2, "兩": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
       "半": 0.5}


def _num(s: str) -> float | None:
    s = s.strip()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    v = nutrition._cn_number(s)
    return float(v) if v is not None else None


_NUMPAT = r"(\d+(?:\.\d+)?|[一二兩两三四五六七八九十半]+)"
_NEG = r"(?:不要有|不要加|不要放|不要|不含|不加|不放|沒有|不吃|不能吃|不想吃|別加|避免|無|免|去掉|排除|過敏)"
_NEG_SCOPE = _NEG + r"[^,，。；;\s的且但而]{1,8}(?:[、和及跟或][^,，。；;\s的且但而]{1,6})*"
_END = r"(?=$|[\s,，。、;；!！?？的或和跟及類])"
_WANT = r"(?:想吃|想喝|想要|想來|來點|來個|來碗|來杯|吃點|吃個|喝點|喝個|要吃|要喝|想找|推薦)(?:一?[點些個道碗份杯盤])?"
# 「想吃的類型」：明確的類別詞直接算；「麵」「飯」「湯」這種單字要接在「想吃」之後才算，避免把料理名拆開
_CATEGORY_WORDS = {
    "飯類": r"飯類|飯食|" + _WANT + r"(?:飯|粥)" + _END,
    "麵類": r"麵類|麵食|" + _WANT + r"麵" + _END,
    "湯羹": r"湯品|羹湯|湯類|想喝湯|湯湯水水|" + _WANT + r"(?:湯|羹)" + _END,
    "煎餅": r"餅類|煎餅類|" + _WANT + r"餅" + _END,
    "炸物": r"炸物類|" + _WANT + r"炸物",
    "包點": r"包點|包子類|麵點|" + _WANT + r"(?:包子|餃子)" + _END,
    "滷味小菜": r"小菜|下酒菜|配菜|涼拌菜|" + _WANT + r"滷味",
    "熱炒": r"熱炒|快炒|家常菜|下飯菜|配飯的菜",
    "鍋物": r"鍋物|火鍋類|" + _WANT + r"(?:火)?鍋" + _END,
    "甜品": r"甜點|甜品|冰品|甜食|甜湯|" + _WANT + r"甜的",
    "飲料": r"飲料|飲品|手搖|" + _WANT + r"喝的|解渴",
}
# 否定用（「不要炸的」「不要湯」）：寬鬆比對
_METHOD_WORDS = {"炸": r"炸", "煎": r"煎的|用煎|香煎", "炒": r"炒的|快炒|熱炒", "蒸": r"蒸的|清蒸",
                 "滷": r"滷的|紅燒|燉", "烤": r"烤的|燒烤|烘烤", "湯": r"湯|羹", "涼拌／冰": r"涼拌|冰涼|消暑|冰的"}
# 指定用：要有「想吃／想用／用…的」這種意圖，或整句就只有這個詞。描述料理外觀的句子
# （「裹粉油炸」「一起燉的湯」）不算——那是在形容料理，交給語意比對，不拿來做硬篩選。
_METHOD_WANT = {"炸": r"炸|油炸|酥炸", "煎": r"煎|香煎|乾煎", "炒": r"炒|快炒|熱炒", "蒸": r"蒸|清蒸",
                "滷": r"滷|燉|紅燒|燉煮", "烤": r"烤|燒烤|烘烤|炭烤", "湯": r"煮湯|湯湯水水",
                "涼拌／冰": r"涼拌|冰|涼|冰涼|消暑"}
_INTENT = r"(?:想吃|想喝|想要|想用|想來|要吃|要用|喜歡吃?|偏好|來點|改?用)\s*(?:點|些)?"
_BARE_TAIL = r"的?(?:東西|料理|食物|小吃|菜|點心)?"


def _wanted(pat: str, q: str, bare_only_with_de: bool = True) -> bool:
    """q 是否在「指定」pat：有意圖詞帶著（想吃炸的、用蒸的），或整句就是它（炸的、清蒸）。"""
    if re.search(_INTENT + r"(?:" + pat + r")(?:的|類|$|[\s,，。、;；!！?？])", q):
        return True
    return bool(re.fullmatch(r"(?:" + pat + r")" + _BARE_TAIL, q.strip(" 。.!！?？")))


_EQUIP_WORDS = {"平底鍋／炒鍋": r"平底鍋|炒鍋|不沾鍋|炒菜鍋", "湯鍋": r"湯鍋|燉鍋|鑄鐵鍋|砂鍋", "電鍋": r"電鍋|電子鍋",
                "蒸籠／蒸鍋": r"蒸籠|蒸鍋|蒸爐", "烤箱": r"小?烤箱", "氣炸鍋": r"氣炸鍋|氣炸", "微波爐": r"微波爐|微波",
                "果汁機／調理機": r"果汁機|調理機|料理機", "壓力鍋": r"壓力鍋|快鍋|萬用鍋",
                "攪拌機／打蛋器": r"攪拌機|打蛋器", "專用機器／模具": r"鬆餅機|章魚燒機|雞蛋糕機"}
_EQUIP_NEG = r"(?:沒有|沒|不用|不想用|不要用|不使用|不需要用?|不必用?|免用?|無)\s*(?:到|開)?"
# 「我有／冰箱裡有…」之後、到這個子句結束為止提到的食材，視為「手邊有的食材」
_HAVE = r"(?:我家?裡?有|家裡有|冰箱[裡里內]?(?:面)?(?:只有|還有|有|剩下?)|手邊有|只剩下?|剩下|還有|現有)"
_HAVE_SCOPE = _HAVE + r"[^,，。；;!！?？想]*"
_MEAT_WORDS = {"豬肉": r"豬肉|豬", "雞肉": r"雞肉|雞", "牛肉": r"牛肉|牛", "鴨肉": r"鴨肉|鴨", "羊肉": r"羊肉|羊",
               "鵝肉": r"鵝肉|鵝"}
# 查詢裡出現也不當成「指定食材」的字（太泛或是料理名的一部分）
_IGNORE_ING = {"水", "油", "食用油", "鹽", "糖", "味精", "高湯", "白飯", "麵條", "紅茶", "小白菜", "素肉", "米酒", "醬油"}


def parse(query: str) -> dict:
    """回傳 {filters: {...}, notes: [人類可讀的條件說明], ingredients: [...], exclude: [...]}"""
    q = unicodedata.normalize("NFKC", query or "")
    f: dict = {}
    notes: list[str] = []

    # ── 時間 ──
    m = re.search(_NUMPAT + r"\s*(?:個)?(小時|鐘頭|hr)(?:半)?\s*(?:以內|之內|內|以下|就能|可以|完成|搞定)", q) or \
        re.search(r"(?:不超過|不要超過|少於|小於|低於|最多|頂多)\s*" + _NUMPAT + r"\s*(?:個)?(小時|鐘頭)", q)
    if m and _num(m.group(1)) is not None:
        f["max_time"] = int(_num(m.group(1)) * 60)
    m = re.search(_NUMPAT + r"\s*(?:分鐘|分)\s*(?:以內|之內|內|以下|就能|就可以|可以|完成|搞定|上桌|出餐)", q) or \
        re.search(r"(?:不超過|不要超過|少於|小於|低於|最多|頂多|不用)\s*" + _NUMPAT + r"\s*(?:分鐘|分)", q)
    if m and _num(m.group(1)) is not None:
        f["max_time"] = int(_num(m.group(1)))
    if "max_time" not in f:
        if re.search(r"半小時(?:以內|內|就|可)|不超過半小時", q):
            f["max_time"] = 30
        elif re.search(r"快速|快手|很快|省時|懶人|趕時間|簡單快", q):
            f["max_time"] = 30
    if "max_time" in f:
        notes.append(f"製作時間 ≤ {f['max_time']} 分鐘")

    # ── 人數 ──
    m = re.search(_NUMPAT + r"\s*(?:個人|人份|人吃|人食用|位|人)", q)
    if m and _num(m.group(1)) and 1 <= _num(m.group(1)) <= 20:
        f["servings"] = int(_num(m.group(1)))
    elif re.search(r"一個人|單人|獨享|自己吃", q):
        f["servings"] = 1
    elif re.search(r"情侶|夫妻|兩人|雙人", q):
        f["servings"] = 2
    elif re.search(r"全家|一家人|家庭|聚餐", q):
        f["servings_min"] = 4
        notes.append("份量 ≥ 4 人份")
    if "servings" in f:
        notes.append(f"適合 {f['servings']} 人（{f['servings']}–{f['servings'] + 1} 人份）")

    # ── 熱量／營養 ──
    m = re.search(_NUMPAT + r"\s*(?:大卡|卡路里|kcal|卡)\s*(?:以內|以下|之內|內)", q, re.I) or \
        re.search(r"(?:不超過|低於|少於|小於)\s*" + _NUMPAT + r"\s*(?:大卡|卡路里|kcal|卡)", q, re.I)
    if m and _num(m.group(1)):
        f["max_kcal"] = int(_num(m.group(1)))
    elif re.search(r"熱量(?:不要|不能|別|不)(?:太|過|很)?高|低卡|低熱量|熱量低|熱量較低|減肥|減脂|瘦身|清爽|清淡|無負擔|少油", q):
        f["max_kcal"] = 400
    if "max_kcal" in f:
        notes.append(f"每人份熱量 ≤ {f['max_kcal']} kcal")
    if re.search(r"高蛋白|增肌|蛋白質(?:高|多|豐富)", q):
        f["min_protein"] = 20
        notes.append("每人份蛋白質 ≥ 20 g")
    if re.search(r"低脂|少脂|脂肪(?:低|少)", q):
        f["max_fat"] = 15
        notes.append("每人份脂肪 ≤ 15 g")
    if re.search(r"低醣|低碳|少澱粉|減醣", q):
        f["max_carb"] = 30
        notes.append("每人份碳水 ≤ 30 g")

    # ── 葷素／海鮮／辣 ──
    if re.search(r"素食|吃素|全素|蛋奶素|蔬食|純素|不吃肉|無肉|不含肉", q):
        f["vegetarian"] = True
        notes.append("素食（可含蛋奶）")
    if re.search(_NEG + r"\s*(?:任何)?海鮮", q):
        f["seafood"] = False
        notes.append("不含海鮮")
    elif re.search(r"海鮮|海產|魚蝦", q):
        f["seafood"] = True
        notes.append("含海鮮")
    if re.search(r"不辣|不要辣|不吃辣|不能吃辣|怕辣|小孩|兒童|幼兒", q):
        f["spicy"] = False
        notes.append("不辣")
    elif re.search(r"要辣|辣的|辣味|麻辣|香辣|重辣|吃辣|夠辣", q):
        f["spicy"] = True
        notes.append("辣味")

    # ── 類別／烹調法 ──
    for cat, pat in _CATEGORY_WORDS.items():
        if cat in CATEGORIES and re.search(pat, q) and not re.search(_NEG + r"[^,，。的]{0,3}(?:" + pat + ")", q):
            f.setdefault("categories", []).append(cat)
    if f.get("categories"):
        notes.append("類別：" + "、".join(f["categories"]))
    for meth, pat in _METHOD_WORDS.items():
        if re.search(_NEG + r"[^,，。的]{0,2}(?:" + pat + ")", q) or (meth == "炸" and re.search(r"非油炸|免油炸|不油炸|不用油炸", q)):
            f.setdefault("exclude_methods", []).append(meth)
    if f.get("exclude_methods"):
        notes.append("不要：" + "、".join(f["exclude_methods"]))
    for meth, pat in _METHOD_WANT.items():
        if meth in f.get("exclude_methods", []):
            continue
        if _wanted(pat, q) or (meth == "涼拌／冰" and re.search(r"消暑|涼拌菜", q)):
            f.setdefault("methods", []).append(meth)
    if f.get("methods"):
        notes.append("料理方式：" + "、".join(f["methods"]))

    # ── 廚具：「用氣炸鍋」→ 要用到；「只有電鍋」→ 只用這些做得出來；「沒有烤箱」→ 不能用到 ──
    only = re.search(r"只有([^,，。；;!！?？]*)", q)
    for eq, pat in _EQUIP_WORDS.items():
        if re.search(_EQUIP_NEG + r"(?:" + pat + ")", q):
            f.setdefault("exclude_equipment", []).append(eq)
        elif only and re.search(pat, only.group(1)):
            f.setdefault("owned_equipment", []).append(eq)
        elif re.search(r"(?:用|有|拿|靠)[^,，。；;]{0,8}?(?:" + pat + ")", q) or \
                re.fullmatch(r"(?:" + pat + r")(?:料理|食譜|做的)?", q.strip(" 。.!！?？")):
            f.setdefault("equipment", []).append(eq)
    if f.get("equipment"):
        notes.append("用到廚具：" + "、".join(f["equipment"]))
    if f.get("owned_equipment"):
        notes.append("只用這些廚具就能做：" + "、".join(f["owned_equipment"]))
    if f.get("exclude_equipment"):
        notes.append("不用：" + "、".join(f["exclude_equipment"]))

    # ── 食材：指定／排除 ──
    d = nutrition.db()
    include, exclude, have = [], [], []
    have_spans = [(m.start(), m.end()) for m in re.finditer(_HAVE_SCOPE, q)]
    neg_spans = [(m.start(), m.end()) for m in re.finditer(_NEG_SCOPE, q)]     # 否定只管到「的」或標點為止
    found: dict[str, tuple[int, int]] = {}
    for names in DISH_ALIASES.values():             # 料理名裡的字不是「指定食材」（牛肉麵 ≠ 要牛肉）
        for nme in names:
            for m in re.finditer(re.escape(nme), q):
                found[f"#dish{m.start()}"] = (m.start(), m.end())
    for key in d._key_list:                         # 由長到短
        if len(key) < 2 and key not in ("蛋", "蝦", "蚵", "魚", "米", "雞", "鴨", "蔥", "薑", "蒜"):
            continue
        for m in re.finditer(re.escape(key), q):
            # 已被更長的關鍵字涵蓋就略過
            if any(s <= m.start() and m.end() <= e for (s, e) in found.values()):
                continue
            found[key + f"@{m.start()}"] = (m.start(), m.end())
    for k, (s, e) in sorted(found.items(), key=lambda kv: kv[1][0]):
        if k.startswith("#dish"):
            continue
        canon = d.keys[k.split("@")[0]]
        kind = d.canon[canon]["kind"]
        if canon in _IGNORE_ING or kind in ("water",):
            continue
        negated = any(ns <= s < ne for ns, ne in neg_spans)
        (exclude if negated else include).append(canon)
        if not negated and any(hs <= s < he for hs, he in have_spans):
            have.append(canon)
    # 肉種泛稱（「有雞肉」）已由食材表涵蓋；「海鮮」「肉」這類泛稱交給標籤
    include = list(dict.fromkeys(include))
    exclude = list(dict.fromkeys(exclude))
    include = [c for c in include if c not in exclude]
    have = [c for c in dict.fromkeys(have) if c not in exclude]
    if have:
        notes.append("手邊有：" + "、".join(have))
    if exclude:
        f["exclude_ingredients"] = exclude
        notes.append("不含：" + "、".join(dict.fromkeys(family(c) for c in exclude)))
    return {"filters": f, "notes": notes, "ingredients": include, "exclude": exclude, "have": have,
            "residual": residual(q)}


# 已經變成結構化條件的字眼，以及沒有檢索價值的口語填充字 → 不再拿去做語意／關鍵字比對
_CONSUMED = [
    r"(?:製作|料理|烹調|烹煮|準備)?時間?(?:不超過|不要超過|少於|小於|低於|最多|頂多|不用)\s*" + _NUMPAT + r"\s*(?:個)?(?:分鐘|分|小時|鐘頭)",
    _NUMPAT + r"\s*(?:個)?(?:分鐘|分|小時|鐘頭)(?:半)?\s*(?:以內|之內|內|以下|就能|就可以|可以)?(?:完成|搞定|上桌|出餐)?",
    r"半小時(?:以內|內)?", r"(?:適合|給)?" + _NUMPAT + r"\s*(?:個人|人份|人吃|人食用|位)(?:吃|享用|食用)?",
    r"(?:不超過|低於|少於|小於)?\s*" + _NUMPAT + r"\s*(?:大卡|卡路里|kcal|卡)(?:以內|以下|之內|內)?",
    r"熱量(?:不要|不能|別|不)?(?:太|過|很|較)?(?:高|低)(?:一點|一些)?", r"低卡|低熱量|減肥|減脂|瘦身|無負擔|高蛋白|低脂|低醣|低碳|減醣|增肌",
    _NEG_SCOPE, r"不辣|怕辣", _EQUIP_NEG + r"\S{0,4}?(?:鍋|箱|爐|機|籠)", _HAVE, r"只有|我有|家裡|冰箱|廚具",
    r"我想要?找?|想找|想吃|想要|希望|請問|有沒有|有什麼|推薦|幫我找?|找|一道|一種|一些|的?料理|的?食譜|的?小吃|台灣|臺灣|台式|"
    r"適合|而且|並且|且|以及|或是|可以|能夠|含有|使用|製作|時間|做法|作法|的東西|什麼|哪些|怎麼做|好吃的?",
]


def residual(q: str) -> str:
    """去掉條件與填充字之後還剩什麼內容詞；空字串代表整句都是條件（例：「熱量低一點、兩人份」）。"""
    s = unicodedata.normalize("NFKC", q or "")
    for pat in _CONSUMED:
        s = re.sub(pat, " ", s, flags=re.I)
    s = re.sub(r"[\s,，。、；;:：!！?？.的有是要在和與及]+", " ", s).strip()
    return s


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(parse(" ".join(sys.argv[1:])), ensure_ascii=False, indent=1))
