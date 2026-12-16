# 台灣小吃探索 Taiwanese Street Food Explorer

結合文字、食譜、食材、料理照片與營養資訊的台灣小吃多模態搜尋系統
（Biomedical Information Retrieval 2026 期末專案）。

- **從四個維度找料理**：料理方式（炸、煎、蒸…）、廚具（電鍋、氣炸鍋…）、手邊食材、想吃的類型；可以單獨用一個維度，也可以複選
- **一句模糊的話就能搜尋**：「冰箱剩下豆腐跟絞肉，想吃辣的熱炒」「只有電鍋，想吃飯」「我有氣炸鍋和雞腿」——系統會拆出料理方式、廚具、食材、類型與其他條件
- **我的廚房**：把慣用的廚具與常備食材存在瀏覽器裡，搜尋時勾一下就套用
- **資料庫自動更新**：伺服器背景定期蒐集新食譜、自動探索新料理，只對新增的部分做前處理與 CLIP 編碼，服務不中斷
- 文字找料理、上傳照片找食譜、文字＋照片混合搜尋；每筆結果都說明「為什麼被找出來」
- 食譜頁顯示食材份量、步驟、每人份熱量與三大營養素（依 TFDA 食品營養成分資料庫估算）、外觀相似的料理
- 離線評估（`python -m food.evaluate`）：P@K、MRR、nDCG、MAP、Recall@K，通道消融與模型比較

文件：[`docs/REPORT.md`](docs/REPORT.md)（設計說明與實驗數字）、[`docs/QUESTIONS.md`](docs/QUESTIONS.md)（規格書八個學習成果問題的回答）。

## 快速開始

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # 依你的 CUDA 版本
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m food.tfda                        # 下載 TFDA 營養資料
.venv/bin/python -m food.scheduler --once --max-new 1500   # 蒐集食譜＋前處理＋向量（可重複執行，會接續）
.venv/bin/python app.py --port 8000                  # 開啟 http://127.0.0.1:8000（背景會定期自動更新）
.venv/bin/python -m food.evaluate                    # 離線評估（選用）
.venv/bin/python -m pytest -q           # 單元測試
```

沒有 GPU 也能跑（向量化與查詢會改用 CPU，較慢）。想換模型：
`FOOD_CLIP_MODEL=OFA-Sys/chinese-clip-vit-base-patch16 .venv/bin/python -m food.build`，
啟動時加 `--model` 同一個名稱。

## 資料庫自動更新

`app.py` 啟動後會開一個背景執行緒（`food/scheduler.py`），每 24 小時跑一輪：

1. **自動探索**：從已收錄食譜的關鍵字找出種子清單沒有的料理名（要在多篇食譜出現、結尾像料理、不是食材），加入料理清單。
2. **蒐集**：收錄最少的料理優先、分層補齊（每種先 5 篇，再 10、20、30），每輪最多新增 200 篇。
   搜尋結果頁的快取 7 天後重抓，所以新發表的食譜之後也會進來；食譜頁抓過就不再請求。
3. **增量更新**：只對新增的食譜做前處理、營養估算與 CLIP 編碼，然後換上新的搜尋引擎。

頁面最下方會顯示上次／下次更新時間，也可以按「立即更新」。設定用環境變數：

| 變數 | 預設 | 說明 |
|---|---|---|
| `FOOD_AUTO_CRAWL` | `1` | `0` 關閉背景更新（或啟動時加 `--no-auto-crawl`） |
| `FOOD_CRAWL_INTERVAL_H` | `24` | 每隔幾小時跑一輪 |
| `FOOD_CRAWL_MAX_NEW` | `200` | 每輪最多新增幾篇 |
| `FOOD_CRAWL_PER_DISH` | `30` | 每種料理的收錄上限 |
| `FOOD_CRAWL_DISCOVER` | `5` | 每輪最多自動加入幾種新料理（`0` 關閉探索） |

爬蟲一律遵守 robots.txt（每天重讀）、單執行緒、每次請求間隔 1.2 秒。

## 程式對應

| 作業部分 | 程式 | 說明 |
|---|---|---|
| 1. Recipe Dataset Construction | `food/dishes.py`、`food/crawl.py`、`food/scheduler.py` | 約 440 種台灣料理的種子清單（11 類）＋自動探索；愛料理公開食譜；定期自動蒐集 |
| 2. Text and Image Preprocessing | `food/preprocess.py` | NFKC、去 emoji／網址／hashtag；圖片轉 RGB、縮到 512、剔除壞圖與重複圖；葷素、烹調法、廚具等結構化標籤 |
| 3. CLIP-based Multimodal Representation | `food/embed.py` | Chinese-CLIP ViT-L/14（可換 open_clip 模型）；照片向量＋食譜文字向量，皆 L2 正規化；支援增量編碼 |
| 4. Multimodal Information Retrieval | `food/search.py`、`food/nlq.py` | 五個檢索通道＋兩個食材計分、z-score／RRF 融合、四個維度與其他條件的結構化篩選、解釋、相似料理 |
| 5. Nutrition and Calorie Estimation | `food/tfda.py`、`food/ingredients.py`、`food/nutrition.py` | 食材正規化 → TFDA 對應 → 份量換算成克 → 加總／每人份，附逐項明細與信心度 |
| 6. Interactive Search Interface | `app.py`、`static/` | FastAPI + 原生 HTML/CSS/JS 單頁介面 |
| 評估 | `food/evaluate.py` | 產生 `data/eval/results.json`、`results.md` |

## 介面與 API

三個分頁：**搜尋**（一句話描述、照片、四個維度、進階篩選與通道權重）、**瀏覽料理**、**我的廚房**（慣用廚具與常備食材，存在瀏覽器的 localStorage）。

四個維度的語意：

| 維度 | 介面 | `filters` 欄位 | 語意 |
|---|---|---|---|
| 料理方式 | 複選標籤 | `methods` | 用到其中任一種 |
| 廚具 | 複選標籤 | `equipment` | 用到其中任一種 |
| | 「只顯示我的廚具做得出來的」 | `owned_equipment` | 食譜需要的廚具都在清單內（電鍋可代替蒸籠） |
| | （文字：「沒有烤箱」） | `exclude_equipment` | 不能用到 |
| 手邊食材 | 輸入食材 | `have_ingredients` | 至少用得上一樣；依「主要食材涵蓋率」排序，列出已有與還缺的 |
| 想吃的類型 | 複選標籤 | `categories` | 屬於其中任一類 |

廚具與料理方式的標籤是從食譜步驟的文字推斷的（步驟沒寫明的由烹調動作推），步驟寫得很簡略的食譜可能漏標。

每次搜尋後介面會把狀態寫回網址，重新整理或把網址傳給別人都能還原；也可以手寫：
`/?q=只有電鍋，想吃飯`、`/?m=蒸&cat=甜品`、`/?have=雞蛋,高麗菜&m=煎`、`/?img=/images/<id>.jpg&q=熱量低一點`、`/?recipe=<id>`。
參數：`q`、`img`、`alpha`；維度 `m`、`eq`、`cat`、`have`、`own=1`、`pan=1`；進階篩選 `kcal`、`time`、`serv`、`inc`、`exc`、`seafood=1`、`veg=1`、`mild=1`、`auto=0`、`fusion=rrf`、`w=lex:1.5,t2i:1`；
`view`（`browse`／`kitchen`）、`bcat`、`bdish`、`recipe`。自己上傳的照片放不進網址。

| Endpoint | 用途 |
|---|---|
| `POST /api/search` | multipart：`q`、`image`、`alpha`（文字比重）、`k`、`filters`（JSON，含上表的維度）、`auto_parse`、`fusion`、`weights` |
| `GET /api/recipe/{id}` | 食譜全文＋營養估算明細 |
| `GET /api/similar/{id}?other=1` | 外觀相似的料理（`other=1` 只看不同種類） |
| `POST /api/fridge` | `{"ingredients": ["雞蛋", "蝦"]}` → 可以做的料理與還缺的食材（和 `have_ingredients` 同一套計分） |
| `GET /api/parse?q=` | 只看自然語言解析結果 |
| `GET /api/meta` | 資料庫統計、各維度的選項 |
| `GET /api/crawler`、`POST /api/crawler/run` | 自動更新的狀態／立刻跑一輪 |

## 資料來源與使用限制

- 食譜：[愛料理 iCook](https://icook.tw) 的公開食譜頁。爬蟲只抓 robots.txt 允許的路徑、每次請求間隔 1.2 秒，
  每筆資料保留原始網址與作者，介面上都會連回原文。食譜文字與照片的著作權屬於原作者與愛料理，
  本專案僅作課程的檢索實驗，**請勿再散布食譜內容與照片**。照片、原始頁面與向量不在版本庫內；
  處理後的資料庫 `data/recipes.json` 有收錄（內含食譜全文），公開這個 repo 前請先考慮移除。
- 營養：衛生福利部食品藥物管理署「食品營養成分資料庫」開放資料
  （[data.gov.tw/dataset/8543](https://data.gov.tw/dataset/8543)，政府資料開放授權條款第 1 版）。
  TFDA 沒有收錄的少數項目（鹽、白砂糖、米酒等 7 項）使用 USDA FoodData Central 的常見值，介面上標示為「手動值」。
- 熱量與營養是依食材份量**自動估算**的近似值（「適量」用預設克數、炸油用吸油率估），不可作為醫療或飲食控制依據。
