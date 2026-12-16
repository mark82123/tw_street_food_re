"""Part 4 — Multimodal Information Retrieval（含加分項 2/3/4：相似料理、食材推薦、可解釋檢索）。

每一筆查詢最多有五個「通道」的分數，全部是 N 篇食譜各一個分數：

    t2i  文字查詢 ↔ 食譜照片      （CLIP 跨模態；Scenario 3）
    t2t  文字查詢 ↔ 食譜文字      （CLIP 文字塔內的語意比對；Scenario 1）
    lex  文字查詢 ↔ 食譜全文      （BM25，字元 uni/bi-gram；補 CLIP 對專有名詞的不足）
    i2i  查詢照片 ↔ 食譜照片      （CLIP 影像塔內；Scenario 2）
    i2t  查詢照片 ↔ 食譜文字      （CLIP 跨模態）

不同通道的 cosine 分布差很多（文字↔圖片約 0.25–0.45、圖片↔圖片約 0.5–0.95），不能直接相加，
所以先對「這次查詢在全資料庫上的分數分布」做 z-score，再加權融合（另提供 RRF 作對照）。
數字／否定／營養等條件走結構化篩選（nlq.py + recipes.json），不交給向量。
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter

import numpy as np

from . import config, nlq, nutrition
from .dishes import DISH_CATEGORY
from .embed import ClipEncoder, emb_dir
from .ingredients import family
from .preprocess import EQUIPMENT

CHANNEL_LABEL = {
    "t2i": "文字↔照片（CLIP 跨模態）", "t2t": "文字↔食譜文字（CLIP）", "lex": "關鍵字（BM25）",
    "i2i": "照片↔照片（CLIP）", "i2t": "照片↔食譜文字（CLIP 跨模態）", "ing": "指定食材相符",
    "have": "手邊食材用得上",
}
# 文字三通道的權重來自 evaluate.py 的 dev/test 格點搜尋（表 I）；照片兩通道等權重（表 C）
DEFAULT_WEIGHTS = {"t2i": 1.5, "t2t": 2.0, "lex": 0.75, "i2i": 1.0, "i2t": 1.0, "ing": 0.6, "have": 2.0}
STAPLE_KINDS = {"spice", "sauce", "oil", "sugar", "water", "aromatic", "aromatic_fried", "starch"}
METHODS = ["炸", "煎", "炒", "蒸", "滷", "烤", "湯", "涼拌／冰"]
# 「我的廚具做得出來嗎」：左邊的廚具可以用右邊的代替
EQUIP_SUBSTITUTE = {"蒸籠／蒸鍋": {"電鍋"}, "湯鍋": {"壓力鍋"}}

# ───────────────────────── BM25（字元 n-gram） ─────────────────────────

def _grams(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text or "").lower()
    out = []
    for seg in re.findall(r"[一-鿿]+|[a-z0-9]+", text):
        if re.match(r"[a-z0-9]", seg):
            out.append(seg)
        else:
            out.extend(seg)                                         # unigram
            out.extend(seg[i:i + 2] for i in range(len(seg) - 1))   # bigram
    return out


_STOP = set("的了和與及或是在有也都就很要想找一道個種我你他她它們這那可以用把被讓給跟會能請嗎呢吧啊，。、 ")
_STOP_BIGRAMS = {"台灣", "小吃", "料理", "一道", "想找", "希望", "我想", "使用", "製作", "傳統", "食譜", "做法", "作法",
                 "可以", "不要", "而且", "裡面", "適合", "含有", "超過", "時間", "熱量", "太高", "一個", "什麼", "怎麼",
                 "的料", "的台", "灣小", "找一", "望找", "道有", "要太", "不超", "作時", "合兩", "兩個", "個人", "人吃"}


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.6):
        self.k1, self.b = k1, b
        self.tf = [Counter(_grams(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 1.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.post: dict[str, list[tuple[int, int]]] = {}
        for i, c in enumerate(self.tf):
            for t, f in c.items():
                self.post.setdefault(t, []).append((i, f))

    def query_terms(self, q: str) -> list[str]:
        terms = []
        for t in dict.fromkeys(_grams(q)):
            if t in _STOP or t in _STOP_BIGRAMS or t not in self.idf:
                continue
            if len(t) == 1 and not re.match(r"[a-z0-9]", t):
                continue                                             # 中文只用 bigram 計分，unigram 太吵
            terms.append(t)
        return terms

    def scores(self, q: str) -> tuple[np.ndarray, dict[int, list[str]]]:
        s = np.zeros(len(self.tf), dtype=np.float32)
        hits: dict[int, list[str]] = {}
        for t in self.query_terms(q):
            idf = self.idf[t]
            for i, f in self.post[t]:
                s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                hits.setdefault(i, []).append(t)
        return s, hits


def _merge_terms(terms: list[str]) -> list[str]:
    """把重疊的 bigram 接回較長的詞（蚵仔+仔煎 → 蚵仔煎），給使用者看。"""
    out: list[str] = []
    for t in terms:
        if out and len(out[-1]) >= 2 and out[-1][-1] == t[0] and len(t) == 2:
            out[-1] += t[1]
        else:
            out.append(t)
    return list(dict.fromkeys(out))


# ───────────────────────── 引擎 ─────────────────────────

class Engine:
    def __init__(self, model: str | None = None, load_encoder: bool = True, encoder: ClipEncoder | None = None):
        """encoder：沿用已經載入的模型（資料庫更新後重建引擎時，不必再載一次模型）。"""
        self.model_name = model or config.CLIP_MODEL
        self.recipes: list[dict] = json.loads(config.RECIPES.read_text(encoding="utf-8"))
        d = emb_dir(self.model_name)
        meta = json.loads((d / "meta.json").read_text())
        ids = [r["id"] for r in self.recipes]
        if meta["ids"] != ids:
            raise RuntimeError("向量與 recipes.json 不一致，請重新執行 python -m food.embed")
        self.img = np.load(d / "image.npy")
        self.txt = np.load(d / "text.npy")
        self.by_id = {r["id"]: i for i, r in enumerate(self.recipes)}
        self.n = len(self.recipes)
        fdb = nutrition.db()
        for r in self.recipes:
            kinds = {it["canon"]: it["kind"] for it in r["nutrition"]["items"] if it["canon"]}
            r["_families"] = {family(c): c for c in r["ingredients"]}
            r["_core_families"] = {family(c) for c in r["ingredients"] if kinds.get(c) not in STAPLE_KINDS}
            r["_kinds"] = kinds
        self.bm25 = BM25([self._doc_text(r) for r in self.recipes])
        self._encoder: ClipEncoder | None = encoder
        self._dish_emb = None
        self._dish_names: list[str] = []
        # 只有篩選條件、沒有可排序的分數時用的順序：打散，讓前幾筆不會全是同一種料理
        self._shuffle = np.array([int.from_bytes(r["id"].encode()[-4:].rjust(4, b"0"), "big") * 2654435761 % 4294967296
                                  for r in self.recipes], dtype=np.float64)
        self.fdb = fdb
        if load_encoder:
            _ = self.encoder

    @staticmethod
    def _doc_text(r: dict) -> str:
        ings = " ".join(it["name"] for g in r["ingredient_groups"] for it in g["items"])
        # 標題重複三次 = 欄位加權。刻意不放爬蟲的料理名／類別標籤（評估用的標準答案）
        return " ".join([r["title"]] * 3 + [ings, " ".join(r["ingredients"]), " ".join(r["keywords"]),
                                            r["description"], " ".join(r["steps"])])

    @property
    def encoder(self) -> ClipEncoder:
        if self._encoder is None:
            self._encoder = ClipEncoder(self.model_name)
        return self._encoder

    # ── 結構化篩選 ──
    def _passes(self, r: dict, f: dict) -> tuple[bool, list[str]]:
        ok: list[str] = []
        per = r["nutrition"]["per_serving"]
        t = r.get("time_min")
        if "max_time" in f:
            if t is None or t > f["max_time"]:
                return False, ok
            ok.append(f"製作時間 {t} 分鐘 ≤ {f['max_time']}" + ("（由步驟推估）" if r.get("time_estimated") else ""))
        if "servings" in f:
            if not (f["servings"] <= r["servings"] <= f["servings"] + 1):
                return False, ok
            ok.append(f"{r['servings']} 人份")
        if "servings_min" in f:
            if r["servings"] < f["servings_min"]:
                return False, ok
            ok.append(f"{r['servings']} 人份")
        for key, field, label, unit in (("max_kcal", "kcal", "熱量", "kcal"), ("max_fat", "fat", "脂肪", "g"),
                                        ("max_carb", "carb", "碳水", "g")):
            if key in f:
                if per[field] > f[key] or per["kcal"] <= 0:
                    return False, ok
                ok.append(f"每人份{label} {per[field]:.0f} {unit} ≤ {f[key]}")
        if "min_protein" in f:
            if per["protein"] < f["min_protein"]:
                return False, ok
            ok.append(f"每人份蛋白質 {per['protein']:.0f} g ≥ {f['min_protein']}")
        tags = r["tags"]
        if f.get("vegetarian"):
            if not tags["vegetarian"]:
                return False, ok
            ok.append("素食")
        if "seafood" in f:
            if tags["seafood"] != f["seafood"]:
                return False, ok
            ok.append("含海鮮" if f["seafood"] else "不含海鮮")
        if "spicy" in f:
            if f["spicy"] is False and tags["spicy"]:
                return False, ok
            if f["spicy"] is False:
                ok.append("不辣")
        if f.get("categories"):
            if r["category"] not in f["categories"]:
                return False, ok
            ok.append(f"類別：{r['category']}")
        if f.get("dishes") and r["dish"] not in f["dishes"]:
            return False, ok
        if f.get("methods"):
            if not set(f["methods"]) & set(tags["methods"]):
                return False, ok
            ok.append("烹調法：" + "、".join(sorted(set(f["methods"]) & set(tags["methods"]))))
        if f.get("exclude_methods") and set(f["exclude_methods"]) & set(tags["methods"]):
            return False, ok
        eq = set(tags.get("equipment", []))
        if f.get("equipment"):
            if not set(f["equipment"]) & eq:
                return False, ok
            ok.append("用到：" + "、".join(e for e in f["equipment"] if e in eq))
        if f.get("exclude_equipment") and set(f["exclude_equipment"]) & eq:
            return False, ok
        if f.get("owned_equipment"):
            own = set(f["owned_equipment"])
            if any(e not in own and not (EQUIP_SUBSTITUTE.get(e, set()) & own) for e in eq):
                return False, ok
            ok.append("你的廚具就能做（" + ("、".join(sorted(eq)) if eq else "不需要特別的廚具") + "）")
        if f.get("meats"):
            if not set(f["meats"]) & set(tags["meats"]):
                return False, ok
        fams = r["_families"]
        for c in f.get("exclude_ingredients", []):
            if family(c) in fams:
                return False, ok
        if f.get("exclude_ingredients"):
            ok.append("不含" + "、".join(f["exclude_ingredients"]))
        for c in f.get("include_ingredients", []):
            if family(c) not in fams:
                return False, ok
        return True, ok

    @staticmethod
    def _z(s: np.ndarray) -> np.ndarray:
        sd = float(s.std())
        return (s - float(s.mean())) / sd if sd > 1e-8 else np.zeros_like(s)

    # ── 主要搜尋 ──
    def search(self, text: str = "", image=None, k: int = 12, alpha: float = 0.5, filters: dict | None = None,
               auto_parse: bool = True, weights: dict | None = None, fusion: str = "zscore",
               channels: list[str] | None = None, exclude_id: str | None = None,
               q_text_emb: np.ndarray | None = None, q_img_emb: np.ndarray | None = None) -> dict:
        """text、image 可擇一或同時提供。alpha：混合搜尋時文字所占比重（0–1）。"""
        text = (text or "").strip()
        w = dict(DEFAULT_WEIGHTS, **(weights or {}))
        parsed = nlq.parse(text) if (text and auto_parse) else {"filters": {}, "notes": [], "ingredients": [],
                                                              "exclude": [], "residual": text}
        content = parsed["residual"]            # 去掉條件字之後的內容詞；空的話整句只是條件，不做語意比對
        f = dict(parsed["filters"])
        f.update({k_: v for k_, v in (filters or {}).items() if v not in (None, "", [], {})})
        want = [family(c) for c in parsed["ingredients"]]
        for name in (filters or {}).get("prefer_ingredients", []):
            m = nutrition.match_ingredient(name)
            if m:
                want.append(family(m["canon"]))
        want = list(dict.fromkeys(want))
        for key in ("include_ingredients", "exclude_ingredients"):       # 介面輸入的是任意寫法 → 轉成標準食材
            if key in (filters or {}):
                f[key] = [m["canon"] for m in (nutrition.match_ingredient(x) for x in filters[key]) if m]
        f.pop("prefer_ingredients", None)
        for key in ("methods", "equipment", "owned_equipment", "exclude_equipment", "categories"):
            # 文字解析出來的和介面勾選的同一個維度：取聯集（都是「其中之一」的語意）
            both = list(dict.fromkeys(list(parsed["filters"].get(key, [])) + list((filters or {}).get(key) or [])))
            if both:
                f[key] = both
        have = list(parsed.get("have", []))
        unknown_have = []
        for name in f.pop("have_ingredients", None) or []:
            m = nutrition.match_ingredient(str(name))
            (have.append(m["canon"]) if m else unknown_have.append(str(name)))
        have = list(dict.fromkeys(have))
        have_fam = {family(c) for c in have}
        want = [c for c in want if c not in have_fam]

        raw: dict[str, np.ndarray] = {}
        lex_hits: dict[int, list[str]] = {}
        if text and content:
            qt = q_text_emb if q_text_emb is not None else self.encoder.encode_texts([text])[0]
            raw["t2i"] = self.img @ qt
            raw["t2t"] = self.txt @ qt
            raw["lex"], lex_hits = self.bm25.scores(content)
            if want:
                wf = [family(c) for c in want]
                raw["ing"] = np.array([sum(1 for x in wf if x in r["_families"]) / len(wf) for r in self.recipes],
                                      dtype=np.float32)
        have_info: dict[int, tuple[list[str], list[str], float]] = {}
        if have_fam:
            hs = np.zeros(self.n, dtype=np.float32)
            for i, r in enumerate(self.recipes):
                got = self._have_score(r, have_fam)
                if got:
                    hs[i] = got[0]
                    have_info[i] = got[1:]
            raw["have"] = hs
        if image is not None or q_img_emb is not None:
            qi = q_img_emb if q_img_emb is not None else self.encoder.encode_images([image])[0]
            raw["i2i"] = self.img @ qi
            raw["i2t"] = self.txt @ qi
        if channels:
            raw = {c: v for c, v in raw.items() if c in channels}

        text_ch = [c for c in ("t2i", "t2t", "lex", "ing", "have") if c in raw]
        img_ch = [c for c in ("i2i", "i2t") if c in raw]
        if text_ch and img_ch:
            side = {**{c: alpha for c in text_ch}, **{c: 1 - alpha for c in img_ch}}
        else:
            side = {c: 1.0 for c in raw}

        contrib: dict[str, np.ndarray] = {}
        ranks: dict[str, np.ndarray] = {}
        for c, s in raw.items():
            order = np.argsort(-s, kind="stable")
            rk = np.empty(self.n, dtype=np.int32)
            rk[order] = np.arange(1, self.n + 1)
            ranks[c] = rk
            if c in ("lex", "ing", "have") and float(s.max()) <= 0:
                contrib[c] = np.zeros(self.n, dtype=np.float32)
                continue
            if fusion == "rrf":
                contrib[c] = side[c] * w[c] * (1.0 / (60 + rk)) * 60
            else:
                contrib[c] = side[c] * w[c] * self._z(s)
        if contrib:
            wsum = sum(side[c] * w[c] for c in contrib) or 1.0
            total = sum(contrib.values()) / wsum
        else:
            total = (-self._shuffle / 4294967296).astype(np.float32)   # 只有篩選條件：打散順序

        mask = np.ones(self.n, dtype=bool)
        cond: dict[int, list[str]] = {}
        if f:
            for i, r in enumerate(self.recipes):
                ok, why = self._passes(r, f)
                mask[i] = ok
                if ok and why:
                    cond[i] = why
        if have_fam:                                                   # 至少要用得上一樣手邊的主要食材
            mask &= np.isin(np.arange(self.n), list(have_info))
        relaxed = False
        if (f or have_fam) and not mask.any():                                       # 條件太嚴：放寬並告知
            mask[:] = True
            cond = {}
            relaxed = True
        if exclude_id and exclude_id in self.by_id:
            mask[self.by_id[exclude_id]] = False

        cand = np.where(mask)[0]
        order = cand[np.argsort(-total[cand], kind="stable")][:k]
        wsum = sum(side[c] * w[c] for c in contrib) or 1.0
        results = []
        for i in order:
            r = self.recipes[i]
            channels_out = []
            for c in raw:
                channels_out.append({
                    "channel": c, "label": CHANNEL_LABEL[c], "raw": round(float(raw[c][i]), 4),
                    "rank": int(ranks[c][i]), "contribution": round(float(contrib[c][i] / wsum), 3),
                })
            matched = []
            if want:
                matched = [c for c in want if family(c) in r["_families"]]
            results.append({
                "recipe": self.card(r), "score": round(float(total[i]), 3), "channels": channels_out,
                "matched_ingredients": matched, "missing_ingredients": [c for c in want if c not in matched],
                "matched_terms": _merge_terms(lex_hits.get(int(i), [])),
                "conditions": cond.get(int(i), []),
                "have": have_info.get(int(i), ([], [], 0.0))[0], "missing": have_info.get(int(i), ([], [], 0.0))[1],
                "reasons": ([f"主要食材 {len(have_info[int(i)][0]) + len(have_info[int(i)][1])} 種中你已有 "
                             f"{len(have_info[int(i)][0])} 種（{have_info[int(i)][2]:.0%}）"] if int(i) in have_info else []) + self._reasons(r, raw, ranks, i, matched, lex_hits.get(int(i), []), cond.get(int(i), [])),
            })
        return {
            "query": {"text": text, "has_image": "i2i" in raw or "i2t" in raw, "alpha": alpha, "fusion": fusion},
            "parsed": {"filters": f, "notes": parsed["notes"], "ingredients": want, "content": content,
                       "have": have, "unknown_have": unknown_have},
            "scored": bool(contrib),
            "relaxed": relaxed, "n_candidates": int(mask.sum()), "n_total": self.n, "results": results,
        }

    def _reasons(self, r, raw, ranks, i, matched, terms, cond) -> list[str]:
        out = []
        top = max(3, int(self.n * 0.03))

        def pct(c):
            return f"第 {int(ranks[c][i])} 名／{self.n}"
        if "i2i" in raw and ranks["i2i"][i] <= top:
            out.append(f"照片與你上傳的圖片外觀相似（cosine {raw['i2i'][i]:.2f}，{pct('i2i')}）")
        if "t2i" in raw and ranks["t2i"][i] <= top:
            out.append(f"照片內容符合文字描述（跨模態 cosine {raw['t2i'][i]:.2f}，{pct('t2i')}）")
        if "t2t" in raw and ranks["t2t"][i] <= top:
            out.append(f"食譜文字與查詢語意相近（cosine {raw['t2t'][i]:.2f}，{pct('t2t')}）")
        if "i2t" in raw and ranks["i2t"][i] <= top:
            out.append(f"食譜文字描述與上傳圖片相符（跨模態 cosine {raw['i2t'][i]:.2f}，{pct('i2t')}）")
        if terms and "lex" in raw and raw["lex"][i] > 0:
            out.append("字面相符：" + "、".join(_merge_terms(terms)[:6]))
        if matched:
            out.append("含有指定食材：" + "、".join(matched))
        out.extend("符合條件：" + c for c in cond)
        if not out:
            out.append("綜合各通道分數後排名靠前（單一通道皆非頂尖）")
        return out

    # ── 輸出格式 ──
    @staticmethod
    def card(r: dict) -> dict:
        per = r["nutrition"]["per_serving"]
        return {"id": r["id"], "title": r["title"], "dish": r["dish"], "category": r["category"],
                "image": f"/images/{r['image']}", "servings": r["servings"], "time_min": r.get("time_min"),
                "time_estimated": r.get("time_estimated", False),
                "kcal": per["kcal"], "protein": per["protein"], "fat": per["fat"], "carb": per["carb"],
                "confidence": r["nutrition"]["coverage"]["confidence"],
                "main_ingredients": r["main_ingredients"], "tags": r["tags"], "author": r["author"]}

    def detail(self, rid: str) -> dict | None:
        i = self.by_id.get(rid)
        if i is None:
            return None
        r = self.recipes[i]
        return {k: v for k, v in r.items() if not k.startswith("_") and k != "clip_texts"} | \
               {"image": f"/images/{r['image']}"}

    # ── 加分項 2：外觀相似的料理 ──
    def similar(self, rid: str, k: int = 8, other_dish_only: bool = False) -> list[dict]:
        i = self.by_id.get(rid)
        if i is None:
            return []
        s = self.img @ self.img[i]
        order = np.argsort(-s)
        out = []
        for j in order:
            if j == i or (other_dish_only and self.recipes[j]["dish"] == self.recipes[i]["dish"]):
                continue
            out.append({"recipe": self.card(self.recipes[j]), "similarity": round(float(s[j]), 3)})
            if len(out) >= k:
                break
        return out

    # ── 這道菜是什麼：kNN 投票 vs. zero-shot 分類 ──
    def identify(self, image=None, q_img_emb: np.ndarray | None = None, k: int = 10) -> dict:
        qi = q_img_emb if q_img_emb is not None else self.encoder.encode_images([image])[0]
        s = self.img @ qi
        top = np.argsort(-s)[:k]
        votes: Counter = Counter()
        for j in top:
            votes[self.recipes[j]["dish"]] += float(s[j])
        tot = sum(votes.values()) or 1.0
        knn = [{"dish": d, "share": round(v / tot, 3)} for d, v in votes.most_common(5)]
        if self._dish_emb is None:
            self._dish_names = sorted({r["dish"] for r in self.recipes})      # 只比資料庫裡真的有食譜的料理
            self._dish_emb = self.encoder.encode_texts([f"一道台灣料理：{d}" for d in self._dish_names])
        z = self._dish_emb @ qi
        p = np.exp(100 * (z - z.max()))
        p /= p.sum()
        zs = [{"dish": self._dish_names[j], "prob": round(float(p[j]), 3), "cosine": round(float(z[j]), 3)}
              for j in np.argsort(-z)[:5]]
        return {"knn": knn, "zero_shot": zs}

    @staticmethod
    def _have_score(r: dict, hf: set[str]) -> tuple[float, list[str], list[str], float] | None:
        """手邊食材 hf 對這篇食譜的適合度：(分數, 已有, 還缺, 涵蓋率)；一樣主要食材都用不上則回傳 None。"""
        core = r["_core_families"]
        hit = core & hf
        if not hit:
            return None
        miss = core - hf
        coverage = len(hit) / len(core)
        # 用掉越多手邊的食材、缺的越少越好
        score = coverage * 0.6 + (len(hit) / max(1, len(hf))) * 0.4 - 0.03 * len(miss)
        return score, sorted(hit), sorted(miss), coverage

    # ── 加分項 3：冰箱食材推薦 ──
    def fridge(self, items: list[str], k: int = 12, filters: dict | None = None) -> dict:
        have, unknown = [], []
        for it in items:
            m = nutrition.match_ingredient(it)
            (have.append(m["canon"]) if m else unknown.append(it))
        have = list(dict.fromkeys(have))
        hf = {family(c) for c in have}
        rows = []
        for i, r in enumerate(self.recipes):
            if filters:
                ok, _ = self._passes(r, filters)
                if not ok:
                    continue
            got = self._have_score(r, hf)
            if got:
                rows.append((got[0], i, got[1], got[2], got[3]))
        rows.sort(key=lambda x: -x[0])
        out = []
        for score, i, hit, miss, cov in rows[:k]:
            r = self.recipes[i]
            out.append({"recipe": self.card(r), "score": round(score, 3), "coverage": round(cov, 2),
                        "have": hit, "missing": miss,
                        "reasons": [f"主要食材 {len(hit) + len(miss)} 種中你已有 {len(hit)} 種（{cov:.0%}）",
                                    "已有：" + "、".join(hit)] + (["還缺：" + "、".join(miss)] if miss else ["不需另外採買主要食材"])})
        return {"have": have, "unknown": unknown, "results": out,
                "note": "調味料、油、糖、蔥薑蒜與粉類視為常備品，不列入比對。"}

    def meta(self) -> dict:
        cats = Counter(r["category"] for r in self.recipes)
        dishes = Counter(r["dish"] for r in self.recipes)
        ing = Counter(f for r in self.recipes for f in r["_core_families"])
        meth = Counter(m for r in self.recipes for m in r["tags"]["methods"])
        equip = Counter(e for r in self.recipes for e in r["tags"].get("equipment", []))
        return {"n_recipes": self.n, "model": self.model_name, "dim": int(self.img.shape[1]),
                "categories": [{"name": c, "count": n} for c, n in cats.most_common()],
                "dishes": [{"name": d, "category": DISH_CATEGORY.get(d, ""), "count": n}
                           for d, n in sorted(dishes.items(), key=lambda x: -x[1])],
                "top_ingredients": [i for i, _ in ing.most_common(60)],
                "methods": [{"name": m, "count": meth[m]} for m in METHODS],
                "equipment": [{"name": e, "count": equip[e]} for e in EQUIPMENT],
                "samples": self._samples()}

    def _samples(self) -> dict:
        """每種小吃挑一張代表照片（介面的範例查詢用）。"""
        out: dict[str, str] = {}
        for r in self.recipes:
            out.setdefault(r["dish"], f"/images/{r['image']}")
        return out
