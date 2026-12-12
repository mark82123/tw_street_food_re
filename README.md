# 台灣小吃探索 Taiwanese Street Food Explorer

結合文字、食譜、食材、料理照片與營養資訊的台灣小吃多模態搜尋系統
（Biomedical Information Retrieval 2026 期末專案）。

- 文字找料理、上傳照片找食譜、文字＋照片混合搜尋
- 自然語言條件（「兩人份、有海鮮、30 分鐘內」「熱量不要太高、不要香菜」）自動轉成結構化篩選
- 每筆結果都說明「為什麼被找出來」：各通道的 cosine／排名／貢獻、相符的食材與條件
- 食譜頁顯示食材份量、步驟、每人份熱量與三大營養素（依 TFDA 食品營養成分資料庫估算）
- 冰箱食材推薦、外觀相似的料理、這張照片是什麼（kNN 投票 vs. zero-shot）
- 離線評估：P@K、MRR、nDCG、MAP、Recall@K，通道消融與模型比較

完整的設計說明、實驗數字與八個學習成果問題的回答在 [`docs/REPORT.md`](docs/REPORT.md)。

## 快速開始

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # 依你的 CUDA 版本
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m food.crawl          # 1. 蒐集食譜（約 1 小時，可中斷續跑）
.venv/bin/python -m food.build --eval   # 2–5. TFDA → 前處理＋營養估算 → CLIP 向量 → 評估
.venv/bin/python app.py --port 8000     # 6. 開啟 http://127.0.0.1:8000
.venv/bin/python -m pytest -q           # 單元測試
```

沒有 GPU 也能跑（向量化與查詢會改用 CPU，較慢）。想換模型：
`FOOD_CLIP_MODEL=OFA-Sys/chinese-clip-vit-base-patch16 .venv/bin/python -m food.build`，
啟動時加 `--model` 同一個名稱。

## 六個部分對應的程式

| 作業部分 | 程式 | 說明 |
|---|---|---|
| 1. Recipe Dataset Construction | `food/dishes.py`、`food/crawl.py` | 105 種台灣小吃 × 每種最多 10 篇愛料理公開食譜；遵守 robots.txt、單執行緒限速、原始頁面落地快取 |
| 2. Text and Image Preprocessing | `food/preprocess.py` | NFKC、去 emoji／網址／hashtag；圖片轉 RGB、縮到 512、剔除壞圖與重複圖；產生結構化標籤 |
| 3. CLIP-based Multimodal Representation | `food/embed.py` | Chinese-CLIP ViT-L/14（可換 open_clip 模型）；照片向量＋食譜文字向量，皆 L2 正規化 |
| 4. Multimodal Information Retrieval | `food/search.py`、`food/nlq.py` | 五個檢索通道、z-score／RRF 融合、結構化篩選、解釋、相似料理、冰箱推薦 |
| 5. Nutrition and Calorie Estimation | `food/tfda.py`、`food/ingredients.py`、`food/nutrition.py` | 食材正規化 → TFDA 對應 → 份量換算成克 → 加總／每人份，附逐項明細與信心度 |
| 6. Interactive Search Interface | `app.py`、`static/` | FastAPI + 原生 HTML/CSS/JS 單頁介面 |
| 評估 | `food/evaluate.py` | 產生 `data/eval/results.json`、`results.md`，介面的「系統說明與評估」分頁會顯示 |

## 介面與 API

介面四個分頁：**搜尋**（文字／照片／混合，含進階篩選與各通道權重）、**冰箱食材推薦**、**瀏覽小吃**、**系統說明與評估**。
網址可帶參數直接重現查詢：`/?q=外皮酥脆有蚵仔和雞蛋`、`/?img=/images/<id>.jpg&q=熱量低一點`、`/?have=雞蛋,高麗菜`、`/?recipe=<id>`。

| Endpoint | 用途 |
|---|---|
| `POST /api/search` | multipart：`q`、`image`、`alpha`（文字比重）、`k`、`filters`（JSON）、`auto_parse`、`fusion`、`weights` |
| `GET /api/recipe/{id}` | 食譜全文＋營養估算明細 |
| `GET /api/similar/{id}?other=1` | 外觀相似的料理（`other=1` 只看不同種類） |
| `POST /api/fridge` | `{"ingredients": ["雞蛋", "蝦"]}` → 可以做的料理與還缺的食材 |
| `GET /api/parse?q=` | 只看自然語言條件解析結果 |
| `GET /api/meta`、`GET /api/eval` | 資料庫統計、離線評估結果 |

## 資料來源與使用限制

- 食譜：[愛料理 iCook](https://icook.tw) 的公開食譜頁。爬蟲只抓 robots.txt 允許的路徑、每次請求間隔 1.2 秒，
  每筆資料保留原始網址與作者，介面上都會連回原文。食譜文字與照片的著作權屬於原作者與愛料理，
  本專案僅作課程的檢索實驗，**請勿再散布 `data/` 內的食譜內容與照片**（`.gitignore` 已排除）。
- 營養：衛生福利部食品藥物管理署「食品營養成分資料庫」開放資料
  （[data.gov.tw/dataset/8543](https://data.gov.tw/dataset/8543)，政府資料開放授權條款第 1 版）。
  TFDA 沒有收錄的少數項目（鹽、白砂糖、米酒等 7 項）使用 USDA FoodData Central 的常見值，介面上標示為「手動值」。
- 熱量與營養是依食材份量**自動估算**的近似值（「適量」用預設克數、炸油用吸油率估），不可作為醫療或飲食控制依據。
