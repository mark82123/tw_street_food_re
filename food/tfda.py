"""下載衛福部食藥署（TFDA）「食品營養成分資料庫」開放資料，整理成精簡 JSON。

    python -m food.tfda

來源：政府資料開放平臺 https://data.gov.tw/dataset/8543 （政府資料開放授權條款第 1 版）
原始檔每個「食品 × 分析項」一列（約 23 萬列），這裡轉成每個食品一筆、只保留本專案用到的欄位。
"""
from __future__ import annotations

import csv
import io
import json
import zipfile

import requests

from . import config

URL = "https://data.fda.gov.tw/opendata/exportDataList.do?method=ExportData&InfoId=20&logType=2"
FIELDS = {          # TFDA 分析項 → 本專案欄位（皆為每 100 g 可食部分）
    "熱量": "kcal",
    "粗蛋白": "protein",
    "粗脂肪": "fat",
    "總碳水化合物": "carb",
    "膳食纖維": "fiber",
    "糖質總量": "sugar",
    "鈉": "sodium_mg",
    "水分": "water",
}


def _f(s: str):
    s = (s or "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def build(force: bool = False) -> list[dict]:
    config.TFDA_JSON.parent.mkdir(parents=True, exist_ok=True)
    if config.TFDA_JSON.exists() and not force:
        return json.loads(config.TFDA_JSON.read_text(encoding="utf-8"))
    if not config.TFDA_CSV.exists():
        print("下載 TFDA 食品營養成分資料庫 …")
        r = requests.get(URL, timeout=300, headers={"User-Agent": config.USER_AGENT})
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            config.TFDA_CSV.write_bytes(z.read(name))
    foods: dict[str, dict] = {}
    with config.TFDA_CSV.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            fid = row["整合編號"]
            food = foods.get(fid)
            if food is None:
                food = foods[fid] = {
                    "id": fid,
                    "name": row["樣品名稱"].strip(),
                    "aliases": [a.strip() for a in row["俗名"].split(",") if a.strip()],
                    "english": row["樣品英文名稱"].strip(),
                    "category": row["食品分類"].strip(),
                    "description": row["內容物描述"].strip(),
                    "is_average": row["資料類別"] == "樣品平均值",
                    "unit_weight": _f(row["每單位重"].replace("克", "")) or None,
                }
            key = FIELDS.get(row["分析項"])
            if key:
                food[key] = _f(row["每100克含量"])
    out = [f for f in foods.values() if f.get("kcal") is not None]
    config.TFDA_JSON.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"TFDA：{len(out)} 種食品 → {config.TFDA_JSON}")
    return out


if __name__ == "__main__":
    build(force=True)
