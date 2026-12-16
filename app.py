#!/usr/bin/env python3
"""Part 6 — Interactive Search Interface：台灣小吃多模態搜尋系統的 Web 伺服器。

    python app.py [--host 127.0.0.1] [--port 8000] [--model …] [--no-auto-crawl]

啟動後背景會定期自動蒐集新食譜並更新資料庫（food/scheduler.py；FOOD_AUTO_CRAWL=0 或 --no-auto-crawl 可關閉）。

Endpoints
    GET  /                         單頁介面（static/index.html）
    GET  /api/meta                 資料庫統計、類別、料理清單、常見食材
    POST /api/search               multipart：q（文字）、image（檔案）、alpha、k、filters（JSON）、
                                   auto_parse、fusion（zscore|rrf）、weights（JSON）
                                   → 文字搜尋／以圖搜尋／混合搜尋，附每筆結果的解釋
                                   filters 的四個維度：methods（料理方式）、equipment／owned_equipment／
                                   exclude_equipment（廚具）、have_ingredients（手邊食材）、categories（類型）
    GET  /api/recipe/{id}          食譜完整資料（食材、步驟、營養估算明細）
    GET  /api/similar/{id}         外觀相似的料理（?other=1 只看不同種類）
    POST /api/fridge               JSON {ingredients: [...], filters: {...}} → 冰箱食材推薦
    GET  /api/parse?q=             只做自然語言條件解析
    GET  /api/crawler              背景自動更新的狀態
    POST /api/crawler/run          立刻跑一輪自動更新
    GET  /images/{id}.jpg          食譜照片
"""
from __future__ import annotations

import argparse
import io
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from food import config, nlq
from food.scheduler import AutoCrawler
from food.search import DEFAULT_WEIGHTS, Engine

STATE: dict = {}
MAX_UPLOAD = 12 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["engine"] = Engine(STATE.get("model"))

    def swap(_recipes):
        # 資料庫更新後：用同一個已載入的模型建新引擎，再一次換上（進行中的查詢繼續用舊的）
        STATE["engine"] = Engine(STATE.get("model"), encoder=STATE["engine"].encoder)

    STATE["crawler"] = AutoCrawler(get_encoder=lambda: STATE["engine"].encoder, on_update=swap,
                                   model=STATE.get("model"))
    if STATE.get("auto_crawl", config.AUTO_CRAWL):
        STATE["crawler"].start()
    yield
    STATE["crawler"].stop()


app = FastAPI(title="Taiwanese Street Food Explorer", lifespan=lifespan)
app.mount("/images", StaticFiles(directory=config.IMG_DIR), name="images")
app.mount("/static", StaticFiles(directory=config.ROOT / "static"), name="static")


def engine() -> Engine:
    return STATE["engine"]


@app.get("/")
def index():
    return FileResponse(config.ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/meta")
def meta():
    return engine().meta() | {"default_weights": DEFAULT_WEIGHTS}


def _json_field(raw: str | None, name: str) -> dict:
    if not raw:
        return {}
    try:
        v = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(400, f"{name} 不是合法的 JSON")
    if not isinstance(v, dict):
        raise HTTPException(400, f"{name} 必須是物件")
    return v


@app.post("/api/search")
async def search(q: str = Form(""), image: UploadFile | None = File(None), alpha: float = Form(0.5),
                 k: int = Form(12), filters: str = Form(""), auto_parse: bool = Form(True),
                 fusion: str = Form("zscore"), weights: str = Form("")):
    img = None
    if image is not None and image.filename:
        data = await image.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "圖片太大（上限 12 MB）")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception:
            raise HTTPException(400, "無法解讀這個圖片檔")
    f = _json_field(filters, "filters")
    w = {k_: float(v) for k_, v in _json_field(weights, "weights").items() if k_ in DEFAULT_WEIGHTS}
    if not q.strip() and img is None and not f:
        raise HTTPException(400, "請輸入文字、上傳圖片，或至少設定一個篩選條件")
    eng = engine()
    q_img = eng.encoder.encode_images([img])[0] if img is not None else None
    out = eng.search(text=q, q_img_emb=q_img, k=max(1, min(k, 60)), alpha=min(1.0, max(0.0, alpha)),
                     filters=f, auto_parse=auto_parse, weights=w,
                     fusion=fusion if fusion in ("zscore", "rrf") else "zscore")
    if q_img is not None:
        out["identify"] = eng.identify(q_img_emb=q_img)
    return out


@app.get("/api/recipe/{rid}")
def recipe(rid: str):
    r = engine().detail(rid)
    if not r:
        raise HTTPException(404, "找不到這篇食譜")
    return r


@app.get("/api/similar/{rid}")
def similar(rid: str, k: int = 8, other: int = 0):
    return {"results": engine().similar(rid, k=max(1, min(k, 30)), other_dish_only=bool(other))}


@app.post("/api/fridge")
def fridge(body: dict):
    items = [str(x).strip() for x in body.get("ingredients", []) if str(x).strip()]
    if not items:
        raise HTTPException(400, "請至少輸入一種食材")
    return engine().fridge(items[:40], k=int(body.get("k", 12)), filters=body.get("filters") or None)


@app.get("/api/parse")
def parse(q: str = ""):
    return nlq.parse(q)


@app.get("/api/crawler")
def crawler_status():
    return STATE["crawler"].status() | {"n_recipes": engine().n}


@app.post("/api/crawler/run")
def crawler_run():
    return {"started": STATE["crawler"].trigger()}


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=None, help="CLIP 模型（預設 config.CLIP_MODEL）")
    ap.add_argument("--no-auto-crawl", action="store_true", help="不要在背景定期蒐集新食譜")
    args = ap.parse_args()
    STATE["model"] = args.model
    if args.no_auto_crawl:
        STATE["auto_crawl"] = False
    uvicorn.run(app, host=args.host, port=args.port)
