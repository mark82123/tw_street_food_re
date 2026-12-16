"""伺服器背景的自動更新：定期蒐集新食譜 → 增量前處理 → 增量向量 → 換上新的搜尋引擎。

    python -m food.scheduler --once [--max-new 300]     # 不開伺服器，手動跑一輪

伺服器（app.py）啟動時會開一個背景執行緒，每隔 config.AUTO_INTERVAL_H 小時跑一輪。每一輪：

  1. 自動探索：從已收錄食譜的關鍵字裡，找出「看起來是料理名、而且種子清單沒有」的詞，加入料理清單
     （例：很多食譜的關鍵字都有「地瓜圓」→ 之後也會去搜尋地瓜圓）。存到 data/dishes_extra.json。
  2. 蒐集：依「目前收錄最少的料理優先」的順序搜尋，每輪最多新增 AUTO_MAX_NEW 篇，
     每種料理最多 AUTO_PER_DISH 篇。搜尋結果頁的快取 7 天後才重抓；食譜頁抓過就不再請求。
     仍然遵守 robots.txt、單執行緒、每次請求間隔 config.CRAWL_DELAY 秒。
  3. 只對新增的食譜做前處理、營養估算與 CLIP 編碼（沿用伺服器已載入的模型），再換上新的引擎；
     過程中搜尋服務不中斷。
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from collections import Counter, deque

from . import config, crawl, dishes, embed, nutrition, preprocess

# 關鍵字的結尾 → 類別。只有結尾在這張表裡的詞才會被當成料理名
_SUFFIX_CATEGORY = [
    ("炒飯", "飯類"), ("飯", "飯類"), ("粥", "飯類"), ("炒麵", "麵類"), ("麵線", "麵類"), ("米粉", "麵類"), ("冬粉", "麵類"),
    ("麵", "麵類"), ("火鍋", "鍋物"), ("鍋", "鍋物"), ("湯", "湯羹"), ("羹", "湯羹"), ("煎餅", "煎餅"), ("餅", "煎餅"),
    ("包", "包點"), ("餃", "包點"), ("粿", "包點"), ("饅頭", "包點"), ("捲", "炸物"), ("酥", "甜品"), ("糕", "甜品"),
    ("凍", "甜品"), ("冰", "甜品"), ("圓", "甜品"), ("奶茶", "飲料"), ("茶", "飲料"), ("汁", "飲料"), ("牛奶", "飲料"),
    ("炒蛋", "熱炒"), ("豆腐", "熱炒"),
]
_GENERIC = {"便當", "晚餐", "午餐", "早餐", "宵夜", "點心", "小吃", "家常", "下飯", "配飯", "白飯", "米飯", "熱湯", "高湯",
            "清湯", "煮湯", "麵包", "吐司", "餐包", "蛋糕", "火鍋", "一鍋", "電鍋", "氣炸鍋", "平底鍋", "炒鍋", "湯鍋",
            "不沾鍋", "壓力鍋", "鑄鐵鍋", "砂鍋", "湯圓", "肉圓", "雞湯", "排骨湯", "年糕", "紅茶", "綠茶", "果汁", "牛奶",
            "餅乾", "煎餅", "蛋餅皮", "水餃皮", "春捲皮", "餛飩皮", "油條", "麵條", "米粉", "冬粉", "麵線", "泡麵"}

# 含有這些字樣的關鍵字是廚具、場合或泛稱，不是料理（例：「大同電鍋」「電子鍋」「下午茶」）
_NOT_DISH = re.compile(r"電鍋|電子鍋|氣炸|壓力鍋|鑄鐵鍋|平底鍋|不沾鍋|烤箱|微波|萬用鍋|快鍋|[燜悶]燒|[韓日泰義美法越印]式|鍋具|鍋寶|下午茶|早午餐"
                       r"|早餐|午餐|晚餐|宵夜|便當|料理|食譜|年菜|家常|副食品|寶寶|減醣|低醣|低卡|健身|懶人|快速|簡單|一鍋到底")


def discover(raw: dict[str, dict], limit: int, min_count: int = 4) -> list[dict]:
    """從食譜關鍵字找新料理。保守：要在 ≥ min_count 篇食譜出現、結尾像料理、不是食材也不是泛稱。"""
    if limit <= 0:
        return []
    known = {n for names in dishes.DISH_ALIASES.values() for n in names}
    fdb = nutrition.db()
    counts: Counter = Counter()
    for r in raw.values():
        for k in set(r.get("keywords") or []):
            k = k.strip()
            if re.fullmatch(r"[一-鿿]{3,6}", k):
                counts[k] += 1
    out = []
    for name, n in counts.most_common():
        if n < min_count or len(out) >= limit:
            break
        if name in known or name in _GENERIC or _NOT_DISH.search(name) or name in fdb.keys or any(name in k or k in name for k in known):
            continue
        cat = next((c for suf, c in _SUFFIX_CATEGORY if name.endswith(suf)), None)
        if cat and cat in dishes.CATEGORIES and dishes.register(name, cat):
            out.append({"name": name, "category": cat, "seen_in": n})
            known.add(name)
    return out


class AutoCrawler:
    """背景自動更新。on_update(recipes) 會在資料庫有新增時被呼叫（伺服器用它換引擎）。"""

    def __init__(self, get_encoder=None, on_update=None, model: str | None = None):
        self.get_encoder, self.on_update, self.model = get_encoder, on_update, model
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop_flag = threading.Event()
        self.log_lines: deque[str] = deque(maxlen=60)
        self.state = {"running": False, "last_run": None, "last_added": 0, "last_discovered": [], "last_error": None,
                      "total_added": 0, "runs": 0}
        try:
            self.state.update(json.loads(config.CRAWLER_STATE.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
        self.state["running"] = False
        self.thread: threading.Thread | None = None

    # ── 狀態 ──
    def _log(self, msg: str) -> None:
        self.log_lines.append(f"{time.strftime('%H:%M:%S')} {msg}")

    def _save(self) -> None:
        config.CRAWLER_STATE.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")

    def status(self) -> dict:
        nxt = None
        if self.thread and self.thread.is_alive():
            nxt = (self.state["last_run"] or time.time()) + config.AUTO_INTERVAL_H * 3600
        return dict(self.state, enabled=bool(self.thread and self.thread.is_alive()), next_run=nxt,
                    interval_hours=config.AUTO_INTERVAL_H, max_new=config.AUTO_MAX_NEW,
                    per_dish=config.AUTO_PER_DISH, n_dishes=len(dishes.DISHES), log=list(self.log_lines)[-12:])

    # ── 一輪 ──
    def run_once(self, max_new: int | None = None) -> dict:
        if not self.lock.acquire(blocking=False):
            return {"started": False, "reason": "已經有一輪在執行"}
        self.state.update(running=True, last_error=None)
        added, found = [], []
        try:
            raw = crawl.load_raw()
            found = discover(raw, config.AUTO_DISCOVER)
            if found:
                old = []
                try:
                    old = json.loads(config.DISHES_EXTRA.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                config.DISHES_EXTRA.write_text(json.dumps(old + found, ensure_ascii=False, indent=1), encoding="utf-8")
                self._log("自動加入新料理：" + "、".join(d["name"] for d in found))
            have = Counter(r["dish"] for r in raw.values())
            order = sorted(dishes.DISHES, key=lambda d: have.get(d[0], 0))      # 收錄最少的優先 → 先求廣再求深
            budget = max_new if max_new is not None else config.AUTO_MAX_NEW
            # 分層補齊：先讓每種料理都有 5 篇，再 10、20…，這樣一輪的額度會先花在「廣度」上
            for tier in sorted({min(t, config.AUTO_PER_DISH) for t in (5, 10, 20, config.AUTO_PER_DISH)}):
                if len(added) >= budget or self.stop_flag.is_set():
                    break
                added += crawl.crawl(order, tier, max_pages=2 if tier <= 10 else 5, max_new=budget - len(added),
                                     search_ttl_days=config.SEARCH_TTL_DAYS, log=self._log,
                                     stop=self.stop_flag.is_set)
            if added or not config.RECIPES.exists():
                recipes = preprocess.run(incremental=True, write=False, log=self._log)
                enc = self.get_encoder() if self.get_encoder else None
                embed.build(self.model, recipes, encoder=enc, incremental=True, log=self._log)
                preprocess.save(recipes)
                if self.on_update:
                    self.on_update(recipes)
                self._log(f"資料庫已更新：{len(recipes)} 篇")
        except Exception as e:                                   # 背景工作不能讓伺服器掛掉
            self.state["last_error"] = f"{type(e).__name__}: {e}"
            self._log(f"失敗：{self.state['last_error']}")
        finally:
            self.state.update(running=False, last_run=time.time(), last_added=len(added),
                              last_discovered=[d["name"] for d in found], runs=self.state["runs"] + 1,
                              total_added=self.state["total_added"] + len(added))
            self._save()
            self.lock.release()
        return {"started": True, "added": len(added), "discovered": [d["name"] for d in found],
                "error": self.state["last_error"]}

    # ── 背景執行緒 ──
    def _loop(self) -> None:
        while not self.stop_flag.is_set():
            due = (self.state["last_run"] or 0) + config.AUTO_INTERVAL_H * 3600
            wait = due - time.time()
            if wait > 0 and not self.wake.is_set():
                self.wake.wait(min(wait, 300))
                continue
            self.wake.clear()
            self.run_once()

    def start(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._loop, name="auto-crawler", daemon=True)
            self.thread.start()

    def trigger(self) -> bool:
        """立刻跑一輪（不等排程）。已經在跑就回傳 False。"""
        if self.state["running"]:
            return False
        if self.thread and self.thread.is_alive():
            self.state["last_run"] = 0
            self.wake.set()
        else:
            threading.Thread(target=self.run_once, daemon=True).start()
        return True

    def stop(self) -> None:
        self.stop_flag.set()
        self.wake.set()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="跑一輪後結束")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    ac = AutoCrawler(model=a.model)
    ac._log = lambda m: print(m, flush=True)
    print(ac.run_once(a.max_new))
