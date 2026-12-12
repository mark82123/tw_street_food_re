"""離線評估：Multimodal IR 的搜尋品質（對應學習成果第 8 題）。

    python -m food.evaluate                     # 評估 config.CLIP_MODEL 並與已建好向量的其他模型比較
    python -m food.evaluate --models A B C      # 指定要比較的模型（需先各自 python -m food.embed --model X）

相關性標註：爬蟲時每篇食譜都帶有「料理名」標籤（標題必須含該名稱才收錄），
因此「同一種小吃」視為相關（dish-level relevance）。另有 instance-level：標題 ↔ 自己的照片。

測試集
  A. 料理名查詢      「滷肉飯」→ 該小吃的所有食譜                    （Scenario 1）
  B. 描述式查詢      不含料理名的外觀／食材描述 → 目標小吃             （Scenario 3，跨模態）
  C. 以圖搜尋        每張照片輪流當查詢（leave-one-out）→ 同種小吃     （Scenario 2）
  D. 混合查詢        描述式文字 + 一張同種小吃的照片                   （Scenario 4）
  E. Instance 檢索   標題 → 自己的照片；照片 → 自己的文字  Recall@K
指標：P@5、P@10、MRR、nDCG@10、MAP；Recall@1/5/10；分類 Top-1/Top-5。
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from . import config
from .dishes import DISH_NAMES
from .embed import emb_dir
from .search import Engine

DESCRIPTIVE = [  # (不含料理名的描述, 目標小吃)
    ("外皮酥脆、裡面有蚵仔和雞蛋的台灣小吃", "蚵仔煎"),
    ("白飯上淋滿用醬油滷到入味的碎豬肉", "滷肉飯"),
    ("紅燒湯頭、大塊牛腱配麵條的湯麵", "牛肉麵"),
    ("加了黑色粉圓的冰奶茶飲料", "珍珠奶茶"),
    ("切成小塊裹粉油炸、撒胡椒鹽和九層塔的炸雞", "鹽酥雞"),
    ("比臉還大的整片裹粉炸雞胸肉", "雞排"),
    ("炸得金黃的發酵豆腐配台式泡菜", "臭豆腐"),
    ("白色蒸麵皮夾滷五花肉、酸菜和花生粉", "刈包"),
    ("加了很多青蔥、煎到金黃酥脆的麵餅", "蔥油餅"),
    ("早餐店的薄餅皮包雞蛋捲起來切段", "蛋餅"),
    ("薄皮包著肉餡和湯汁、放在蒸籠裡的小包子", "小籠包"),
    ("紅色細麵勾芡的濃稠湯，加了大腸或牡蠣", "蚵仔麵線"),
    ("米漿蒸成的白色軟糕裝在碗裡，淋醬油膏", "碗粿"),
    ("用竹葉包糯米和豬肉、香菇綁成三角形", "肉粽"),
    ("薄麵皮捲蔬菜和花生糖粉的台式捲餅", "潤餅"),
    ("貼在炭烤爐壁上烤的圓麵餅，裡面是黑胡椒豬肉和蔥", "胡椒餅"),
    ("圓形銅模烤的厚餅，包紅豆或奶油餡", "車輪餅"),
    ("白嫩的黃豆甜品加糖水、花生", "豆花"),
    ("刨冰上面鋪滿黃色水果塊和煉乳", "芒果冰"),
    ("炸成圓球、外酥內空心有嚼勁的番薯點心", "地瓜球"),
    ("半透明粉皮包豬肉餡，淋甜辣醬", "肉圓"),
    ("豬血和糯米蒸成的黑色糕，沾花生粉和香菜", "米血糕"),
    ("用麻油、醬油、米酒和九層塔燒的雞肉", "三杯雞"),
    ("中藥材和豬肚、豬腸一起燉的湯", "四神湯"),
    ("清湯裡有白色的豬肉丸子和芹菜", "貢丸湯"),
    ("細細的米製麵條和高麗菜、肉絲一起炒", "炒米粉"),
    ("底部煎得焦脆的包子，裡面是高麗菜或韭菜", "水煎包"),
    ("半月形的煎餅，內餡是韭菜、冬粉和蛋", "韭菜盒子"),
    ("白蘿蔔絲和米漿蒸成塊，再煎到表面金黃", "蘿蔔糕"),
    ("黑色的熱甜湯，冷了會結凍，加花生和粉圓", "燒仙草"),
    ("用芋頭和地瓜粉搓成的Q彈小圓球甜點", "芋圓"),
    ("糯米做的軟Q白色糰子，裹花生粉或芝麻粉", "麻糬"),
    ("方形酥皮糕點，內餡是鳳梨果醬", "鳳梨酥"),
    ("冰涼的黃色麵條拌芝麻醬和小黃瓜絲", "涼麵"),
    ("用茶葉和醬油滷到殼裂開有花紋的雞蛋", "茶葉蛋"),
    ("長條形、底部煎脆的煎餃", "鍋貼"),
    ("薄皮包少許肉餡，煮在清湯裡", "餛飩"),
    ("魚漿做的炸物切片，淋甜辣醬", "甜不辣"),
    ("冬天進補，麻油爆老薑再加米酒煮雞肉", "麻油雞"),
    ("用老薑、麻油和米酒燉煮鴨肉的火鍋", "薑母鴨"),
    ("加了豆腐、木耳、蛋花，又酸又辣的勾芡濃湯", "酸辣湯"),
    ("冰涼的嫩豆腐上放黑色的蛋，淋醬油膏和柴魚", "皮蛋豆腐"),
    ("竹籤串水果外面裹一層透明硬糖", "糖葫蘆"),
    ("小小的動物造型烤鬆餅點心", "雞蛋糕"),
    ("橘色水果加鮮奶打成的果汁", "木瓜牛奶"),
    ("糯米飯包油條、肉鬆和菜脯捏成一團", "飯糰"),
    ("糯米和肉裝在小圓筒裡蒸，倒扣出來淋醬", "筒仔米糕"),
    ("炸過的豬排骨和白蘿蔔一起燉的湯", "排骨酥湯"),
    ("糯米搓的小圓球，煮在甜湯裡", "湯圓"),
    ("黃豆磨成的白色早餐飲品", "豆漿"),
]


# ───────────────────────── 指標 ─────────────────────────

def rank_metrics(order: np.ndarray, rel: np.ndarray) -> dict:
    """order：由高到低排好的文件索引；rel：bool 陣列（哪些文件相關）。"""
    hits = rel[order]
    n_rel = int(rel.sum())
    if n_rel == 0:
        return {}
    first = int(np.argmax(hits)) + 1 if hits.any() else None
    cum = np.cumsum(hits)
    prec_at_hit = cum[hits] / (np.nonzero(hits)[0] + 1)
    dcg = float((hits[:10] / np.log2(np.arange(2, 12))[:len(hits[:10])]).sum())
    idcg = float((1 / np.log2(np.arange(2, 2 + min(10, n_rel)))).sum())
    return {"P@1": float(hits[0]), "P@5": float(hits[:5].mean()), "P@10": float(hits[:10].mean()),
            "R@10": float(hits[:10].sum() / n_rel),
            "MRR": 1.0 / first if first else 0.0, "nDCG@10": dcg / idcg, "MAP": float(prec_at_hit.sum() / n_rel)}


def mean_metrics(rows: list[dict]) -> dict:
    rows = [r for r in rows if r]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """相關 vs. 不相關的 cosine 能否分開（Mann–Whitney U）。"""
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(np.float64) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ───────────────────────── 各項實驗 ─────────────────────────

class Evaluator:
    def __init__(self, model: str):
        self.eng = Engine(model)
        self.model = model
        e = self.eng
        self.dish = np.array([r["dish"] for r in e.recipes])
        self.present = [d for d in DISH_NAMES if (self.dish == d).sum() >= 3]
        self.name_q = [(d, d) for d in self.present]
        self.desc_q = [(q, d) for q, d in DESCRIPTIVE if d in self.present]
        self.name_emb = e.encoder.encode_texts([q for q, _ in self.name_q])
        self.desc_emb = e.encoder.encode_texts([q for q, _ in self.desc_q])

    def text_eval(self, queries, embs, channels=None, auto_parse=False, fusion="zscore") -> dict:
        rows = []
        for (q, d), emb in zip(queries, embs):
            res = self.eng.search(q, k=self.eng.n, channels=channels, auto_parse=auto_parse, fusion=fusion,
                                  q_text_emb=emb)
            order = np.array([self.eng.by_id[x["recipe"]["id"]] for x in res["results"]])
            rows.append(rank_metrics(order, self.dish == d))
        return mean_metrics(rows)

    def image_eval(self, channels=("i2i",)) -> dict:
        e = self.eng
        rows = []
        for i in range(e.n):
            if (self.dish == self.dish[i]).sum() < 2:
                continue
            s = np.zeros(e.n, dtype=np.float32)
            for c in channels:
                raw = (e.img if c == "i2i" else e.txt) @ e.img[i]
                s += (raw - raw.mean()) / (raw.std() + 1e-9)
            s[i] = -1e9                                           # leave-one-out：不能找到自己
            order = np.argsort(-s)[:-1]
            rel = self.dish == self.dish[i]
            rel[i] = False
            rows.append(rank_metrics(order, rel))
        return mean_metrics(rows)

    def classify_eval(self) -> dict:
        """同一批照片：zero-shot 分類 vs. kNN 檢索投票（leave-one-out）。"""
        e = self.eng
        names = self.present
        temb = e.encoder.encode_texts([f"一道台灣小吃：{d}" for d in names])
        z = e.img @ temb.T
        idx = np.array([names.index(d) if d in names else -1 for d in self.dish])
        keep = idx >= 0
        top5 = np.argsort(-z, axis=1)[:, :5]
        zs1 = float((top5[keep, 0] == idx[keep]).mean())
        zs5 = float((top5[keep] == idx[keep, None]).any(axis=1).mean())
        sim = e.img @ e.img.T
        np.fill_diagonal(sim, -1)
        knn_ok = []
        for i in np.where(keep)[0]:
            top = np.argsort(-sim[i])[:10]
            votes: dict[str, float] = {}
            for j in top:
                votes[self.dish[j]] = votes.get(self.dish[j], 0.0) + float(sim[i, j])
            knn_ok.append(max(votes, key=votes.get) == self.dish[i])
        return {"zero_shot_top1": zs1, "zero_shot_top5": zs5, "knn_top1": float(np.mean(knn_ok)),
                "n_classes": len(names), "chance": 1 / len(names)}

    def instance_eval(self) -> dict:
        e = self.eng
        title = np.load(emb_dir(self.model) / "title.npy")
        out = {}
        for name, sim in (("標題→照片", title @ e.img.T), ("照片→食譜文字", e.img @ e.txt.T)):
            rank = (sim > np.diag(sim)[:, None]).sum(axis=1) + 1
            out[name] = {"R@1": float((rank <= 1).mean()), "R@5": float((rank <= 5).mean()),
                         "R@10": float((rank <= 10).mean()), "MedR": float(np.median(rank))}
        return out

    def hybrid_eval(self, alphas=(0.0, 0.3, 0.5, 0.7, 1.0)) -> dict:
        """描述式文字 + 一張同種小吃的照片（該照片的食譜從候選中排除）。"""
        e = self.eng
        rng = np.random.default_rng(0)
        out = {}
        picks = []
        for (q, d), emb in zip(self.desc_q, self.desc_emb):
            members = np.where(self.dish == d)[0]
            picks.append(int(rng.choice(members)))
        for a in alphas:
            rows = []
            for (q, d), emb, i in zip(self.desc_q, self.desc_emb, picks):
                ch = None if 0 < a < 1 else (["i2i", "i2t"] if a == 0 else ["t2i", "t2t", "lex"])
                res = e.search(q, k=e.n, alpha=a, auto_parse=False, q_text_emb=emb, q_img_emb=e.img[i],
                               exclude_id=e.recipes[i]["id"], channels=ch)
                order = np.array([e.by_id[x["recipe"]["id"]] for x in res["results"]])
                rel = self.dish == d
                rel[i] = False
                rows.append(rank_metrics(order, rel))
            out[a] = mean_metrics(rows)
        return out

    def cosine_vs_relevance(self) -> list[list]:
        """Q5：cosine 的絕對值能不能當成相關性？各通道相關／不相關配對的分布。"""
        e = self.eng
        rel = np.array([[self.dish[j] == d for j in range(e.n)] for _, d in self.name_q])
        rows = []
        for label, sim in (("文字↔照片（料理名查詢）", self.name_emb @ e.img.T),
                           ("文字↔食譜文字（料理名查詢）", self.name_emb @ e.txt.T)):
            pos, neg = sim[rel], sim[~rel]
            rows.append([label, float(pos.mean()), float(pos.std()), float(neg.mean()), float(neg.std()),
                         auc(pos, neg), float((neg > np.percentile(pos, 50)).mean())])
        relq = np.array([[self.dish[j] == d for j in range(e.n)] for _, d in self.desc_q])
        sim = self.desc_emb @ e.img.T
        pos, neg = sim[relq], sim[~relq]
        rows.append(["文字↔照片（描述式查詢）", float(pos.mean()), float(pos.std()), float(neg.mean()),
                     float(neg.std()), auc(pos, neg), float((neg > np.percentile(pos, 50)).mean())])
        same = self.dish[:, None] == self.dish[None, :]
        off = ~np.eye(e.n, dtype=bool)
        sim = e.img @ e.img.T
        pos, neg = sim[same & off], sim[~same]
        rows.append(["照片↔照片", float(pos.mean()), float(pos.std()), float(neg.mean()), float(neg.std()),
                     auc(pos, neg), float((neg > np.percentile(pos, 50)).mean())])
        return rows

    def per_dish_t2i(self) -> list[tuple[str, float]]:
        out = []
        for (q, d), emb in zip(self.name_q, self.name_emb):
            order = np.argsort(-(self.eng.img @ emb))
            m = rank_metrics(order, self.dish == d)
            out.append((d, m["MAP"]))
        return sorted(out, key=lambda x: x[1])


def tune_weights(ev: "Evaluator") -> dict:
    """在一半的查詢（dev）上格點搜尋三個文字通道的權重，另一半（test）驗證，避免對著測試集調參。"""
    e = ev.eng
    qs = [(q, d, emb, "name") for (q, d), emb in zip(ev.name_q, ev.name_emb)] + \
         [(q, d, emb, "desc") for (q, d), emb in zip(ev.desc_q, ev.desc_emb)]
    feats = []
    for q, d, emb, kind in qs:
        z = {}
        for c, raw in (("t2i", e.img @ emb), ("t2t", e.txt @ emb), ("lex", e.bm25.scores(q)[0])):
            sd = raw.std()
            z[c] = (raw - raw.mean()) / sd if sd > 1e-8 else np.zeros_like(raw)
        feats.append((z, ev.dish == d, kind))

    def score(w, subset):
        out = {"name": [], "desc": []}
        for i in subset:
            z, rel, kind = feats[i]
            s = w[0] * z["t2i"] + w[1] * z["t2t"] + w[2] * z["lex"]
            out[kind].append(rank_metrics(np.argsort(-s, kind="stable"), rel)["MAP"])
        a, b = np.mean(out["name"]), np.mean(out["desc"])
        return float((a + b) / 2), float(a), float(b)          # 兩種查詢各占一半，不讓數量多的那種主導

    dev = [i for i in range(len(feats)) if i % 2 == 0]
    test = [i for i in range(len(feats)) if i % 2 == 1]
    grid = [(a, b, c) for a in (0.5, 1.0, 1.5, 2.0) for b in (0.5, 1.0, 1.5, 2.0) for c in (0.25, 0.5, 0.75, 1.0)]
    best = max(grid, key=lambda w: score(w, dev)[0])
    return {"best": dict(zip(("t2i", "t2t", "lex"), best)), "dev": score(best, dev), "test": score(best, test),
            "equal_dev": score((1, 1, 1), dev), "equal_test": score((1, 1, 1), test)}


M = ["P@1", "P@5", "P@10", "R@10", "MRR", "nDCG@10", "MAP"]


def row(label: str, m: dict) -> list:
    return [label] + [round(m.get(k, 0.0), 3) for k in M]


def run(models: list[str]):
    main = models[0]
    ev = Evaluator(main)
    tables = []

    def text_table(title, queries, embs, note):
        rows = [
            row("僅 文字↔照片（純 CLIP 跨模態）", ev.text_eval(queries, embs, ["t2i"])),
            row("僅 文字↔食譜文字（CLIP）", ev.text_eval(queries, embs, ["t2t"])),
            row("僅 BM25 關鍵字", ev.text_eval(queries, embs, ["lex"])),
            row("CLIP 兩通道（t2i + t2t）", ev.text_eval(queries, embs, ["t2i", "t2t"])),
            row("三通道 z-score 融合", ev.text_eval(queries, embs, ["t2i", "t2t", "lex"])),
            row("三通道 RRF 融合", ev.text_eval(queries, embs, ["t2i", "t2t", "lex"], fusion="rrf")),
            row("完整系統（+ 食材解析）", ev.text_eval(queries, embs, None, auto_parse=True)),
        ]
        tables.append({"title": title, "note": note, "columns": ["設定"] + M, "rows": rows})
    text_table(f"A. 料理名查詢（{len(ev.name_q)} 個查詢）", ev.name_q, ev.name_emb,
               "查詢就是料理名（例：「滷肉飯」）；同種小吃的食譜視為相關。")
    text_table(f"B. 描述式查詢（{len(ev.desc_q)} 個查詢，不含料理名）", ev.desc_q, ev.desc_emb,
               "例：「外皮酥脆、裡面有蚵仔和雞蛋的台灣小吃」→ 蚵仔煎。關鍵字比對在這裡吃虧，考驗跨模態語意。")

    tables.append({"title": f"C. 以圖搜尋（leave-one-out，{ev.eng.n} 張照片輪流當查詢）",
                   "note": "找回「同一種小吃的其他食譜」。照片↔照片是同模態；照片↔食譜文字是跨模態。",
                   "columns": ["設定"] + M,
                   "rows": [row("僅 照片↔照片", ev.image_eval(("i2i",))),
                            row("僅 照片↔食譜文字", ev.image_eval(("i2t",))),
                            row("兩通道融合", ev.image_eval(("i2i", "i2t")))]})
    c = ev.classify_eval()
    tables.append({"title": "C′. 這道菜是什麼：分類 vs. 檢索", "highlight": False,
                   "note": f"{c['n_classes']} 類，隨機猜中機率 {c['chance']:.3f}。zero-shot 只用料理名的文字向量；kNN 用資料庫中最相似的 10 張照片投票。",
                   "columns": ["方法", "Top-1", "Top-5"],
                   "rows": [["CLIP zero-shot 分類", round(c["zero_shot_top1"], 3), round(c["zero_shot_top5"], 3)],
                            ["kNN 檢索投票（k=10）", round(c["knn_top1"], 3), "—"]]})
    h = ev.hybrid_eval()
    tables.append({"title": f"D. 混合查詢（描述文字 + 一張同種小吃的照片，{len(ev.desc_q)} 個查詢）",
                   "note": "alpha = 文字端比重；0 = 只用照片，1 = 只用文字。查詢照片所屬的食譜已從候選排除。",
                   "columns": ["alpha"] + M,
                   "rows": [row(f"{a:.1f}" + ("（只用照片）" if a == 0 else "（只用文字）" if a == 1 else ""), m)
                            for a, m in h.items()]})
    inst = ev.instance_eval()
    tables.append({"title": "E. Instance-level 檢索（找回「同一篇」食譜）", "highlight": False,
                   "note": "比 dish-level 嚴格得多：同一種小吃有很多長得很像的照片。MedR = 正解排名的中位數。",
                   "columns": ["方向", "R@1", "R@5", "R@10", "MedR"],
                   "rows": [[k, round(v["R@1"], 3), round(v["R@5"], 3), round(v["R@10"], 3), str(int(v["MedR"]))]
                            for k, v in inst.items()]})
    tables.append({"title": "F. Cosine similarity 與相關性", "highlight": False,
                   "note": "相關＝同種小吃。AUC 是相關配對的 cosine 高於不相關配對的機率；最後一欄是「不相關配對中，cosine 還高於相關配對中位數」的比例。各通道的數值範圍完全不同，所以不能設單一門檻，也不能直接相加。",
                   "columns": ["通道", "相關 平均", "相關 標準差", "不相關 平均", "不相關 標準差", "AUC", "不相關卻高於相關中位數"],
                   "rows": [[r[0]] + [round(x, 3) for x in r[1:]] for r in ev.cosine_vs_relevance()]})
    pd = ev.per_dish_t2i()
    tables.append({"title": "G. 文字↔照片：最難與最容易的小吃（各 8 種，依 AP）", "highlight": False,
                   "note": "CLIP 對在地小吃的限制：外觀相近（各種湯、羹、麵）或名稱不直觀的料理，純跨模態檢索明顯較差。",
                   "columns": ["最難", "AP", "最容易", "AP "],
                   "rows": [[pd[i][0], round(pd[i][1], 3), pd[-1 - i][0], round(pd[-1 - i][1], 3)] for i in range(min(8, len(pd) // 2))]})

    tw = tune_weights(ev)
    tables.append({"title": "I. 融合權重調整（dev／test 各半）", "highlight": False,
                   "note": "在偶數編號的查詢上格點搜尋 (t2i, t2t, lex) 權重，奇數編號的查詢上驗證。分數 = 料理名查詢 MAP 與描述式查詢 MAP 的平均。"
                           f" 搜尋到的最佳權重：{tw['best']}。",
                   "columns": ["權重", "dev 平均", "dev 料理名", "dev 描述式", "test 平均", "test 料理名", "test 描述式"],
                   "rows": [["等權重 (1, 1, 1)"] + [round(x, 3) for x in tw["equal_dev"] + tw["equal_test"]],
                            [f"最佳 {tuple(tw['best'].values())}"] + [round(x, 3) for x in tw["dev"] + tw["test"]]]})

    # ── 模型比較 ──
    if len(models) > 1:
        rows = []
        for m in models:
            e2 = ev if m == main else Evaluator(m)
            a = e2.text_eval(e2.name_q, e2.name_emb, ["t2i"])
            b = e2.text_eval(e2.desc_q, e2.desc_emb, ["t2i"])
            ci = e2.image_eval(("i2i",))
            cl = e2.classify_eval()
            ins = e2.instance_eval()["標題→照片"]
            rows.append([m, round(a["MAP"], 3), round(a["P@10"], 3), round(b["MRR"], 3), round(b["MAP"], 3),
                         round(ci["P@5"], 3), round(cl["zero_shot_top1"], 3), round(ins["R@10"], 3)])
            if m != main:
                del e2
        tables.append({"title": "H. 不同 CLIP 模型的比較（皆為純 CLIP 通道）",
                       "note": "OpenAI 原版 CLIP 的文字塔幾乎沒看過中文，中文查詢的跨模態檢索接近失效，但影像塔仍可做以圖搜圖；中文／多語 CLIP 才能支援中文查詢。",
                       "columns": ["模型", "料理名 t2i MAP", "料理名 t2i P@10", "描述式 t2i MRR", "描述式 t2i MAP",
                                   "以圖搜圖 P@5", "zero-shot Top-1", "標題→照片 R@10"], "rows": rows})

    summary = (f"資料庫 {ev.eng.n} 篇食譜、{len(ev.present)} 種小吃（每種 ≥ 3 篇）；主要模型 {main}。"
               f"相關性採 dish-level 標註（同一種小吃視為相關）。")
    out = {"summary": summary, "model": main, "n_recipes": ev.eng.n, "tables": tables, "tuned_weights": tw["best"]}
    d = config.DATA / "eval"
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# 離線評估結果\n\n{summary}\n"]
    for t in tables:
        md.append(f"## {t['title']}\n\n{t.get('note', '')}\n")
        md.append("| " + " | ".join(t["columns"]) + " |")
        md.append("|" + "|".join(["---"] + ["---:"] * (len(t["columns"]) - 1)) + "|")
        for r in t["rows"]:
            md.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
        md.append("")
    (d / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    models = args.models
    if not models:
        models = [config.CLIP_MODEL]
        ids = [r["id"] for r in json.loads(config.RECIPES.read_text(encoding="utf-8"))]
        for d in sorted(config.EMB_DIR.glob("*/meta.json")):
            meta = json.loads(d.read_text())
            if meta["model"] in models:
                continue
            if meta["ids"] != ids:
                print(f"略過 {meta['model']}：向量不是用目前的 recipes.json 建的（請重跑 food.embed --model）")
                continue
            models.append(meta["model"])
    run(models)
