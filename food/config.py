"""共用路徑與設定。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("FOOD_DATA", ROOT / "data"))
RAW_HTML = DATA / "raw" / "html"          # 爬下來的原始頁面（快取，可重跑解析）
RAW_IMG = DATA / "raw" / "images"         # 原始封面圖
IMG_DIR = DATA / "images"                 # 前處理後的圖片（RGB、最長邊 512）
RAW_RECIPES = DATA / "recipes_raw.jsonl"  # 爬蟲輸出
RECIPES = DATA / "recipes.json"           # 前處理 + 營養估算後的結構化資料庫
TFDA_CSV = DATA / "tfda" / "tfda_nutrition.csv"
TFDA_JSON = DATA / "tfda" / "tfda_foods.json"
EMB_DIR = DATA / "embeddings"

# CLIP 模型：預設使用 Chinese-CLIP（中文文字編碼器 + ViT 影像編碼器）
CLIP_MODEL = os.environ.get("FOOD_CLIP_MODEL", "OFA-Sys/chinese-clip-vit-large-patch14")

USER_AGENT = "TWStreetFoodExplorer/1.0 (university course project; polite crawler)"
CRAWL_DELAY = 1.2          # 每次請求間隔（秒）
PER_DISH = 10              # 每種小吃最多收錄幾篇食譜
