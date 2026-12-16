"""單元測試：不需要 GPU 與 CLIP 模型即可執行。

    .venv/bin/python -m pytest -q
"""
import numpy as np
import pytest

from food import config, crawl, nlq, nutrition, preprocess
from food.evaluate import auc, rank_metrics
from food.ingredients import family
from food.search import BM25, _merge_terms


# ───────── 份量解析 ─────────
@pytest.mark.parametrize("text,qty,unit,vague", [
    ("8~10顆", 9.0, "顆", False), ("1/2大匙", 0.5, "大匙", False), ("1又1/2杯", 1.5, "杯", False),
    ("半碗", 0.5, "碗", False), ("ㄧ大匙", 1.0, "大匙", False), ("兩大匙", 2.0, "大匙", False),
    ("約300g", 300.0, "g", False), ("1碗半", 1.5, "碗", False), ("十五克", 15.0, "克", False),
    ("適量", None, None, True), ("少許", None, None, True), ("", None, None, True),
])
def test_parse_amount(text, qty, unit, vague):
    q, u, v = nutrition.parse_amount(text)
    assert (q, u, v) == (qty, unit, vague)


# ───────── 食材對應 ─────────
@pytest.mark.parametrize("name,canon", [
    ("雞蛋", "雞蛋"), ("蒜頭切末", "大蒜"), ("洋蔥絲", "洋蔥"), ("蔥花", "蔥"), ("塩", "鹽"),
    ("香菇水", "水"), ("排骨雞麵醬", "甜辣醬"), ("帶皮五花豬肉絲", "豬五花肉"), ("鹽巴或烹大師", "鹽"),
    ("鮮蚵", "蚵仔"), ("米 rice", "白米"), ("素肉絲", "素肉"), ("大排（帶骨里肌）", "豬里肌"),
])
def test_match_ingredient(name, canon):
    m = nutrition.match_ingredient(name)
    assert m and m["canon"] == canon


def test_knowledge_table_resolves_to_tfda():
    d = nutrition.db()
    assert d.unresolved == []
    assert all(v["nutr"] is not None for v in d.canon.values())


def test_family():
    assert family("雞腿肉") == family("雞胸肉") == "雞肉"
    assert family("蝦仁") == "蝦" and family("牛奶") == "牛奶" and family("豬油") == "豬油"


def test_estimate_simple_recipe():
    rec = {"title": "蛋炒飯", "servings": 2, "steps": ["炒一炒"], "ingredient_groups": [{"group": "", "items": [
        {"name": "白飯", "amount": "2碗"}, {"name": "雞蛋", "amount": "2顆"},
        {"name": "沙拉油", "amount": "1大匙"}, {"name": "鹽", "amount": "少許"}, {"name": "炒鍋", "amount": "1個"}]}]}
    est = nutrition.estimate(rec)
    assert [it["canon"] for it in est["items"]] == ["白飯", "雞蛋", "食用油", "鹽"]      # 器材被略過
    # 白飯 400 g ≈ 732 kcal、蛋 110 g ≈ 149、油 13.8 g ≈ 122 → 約 1000 kcal，每人份約 500
    assert 900 < est["total"]["kcal"] < 1100
    assert est["per_serving"]["kcal"] == pytest.approx(est["total"]["kcal"] / 2, abs=0.1)
    assert est["coverage"]["confidence"] == "高"


def test_deep_fry_oil_is_discounted():
    base = {"servings": 1, "ingredient_groups": [{"group": "", "items": [{"name": "炸油", "amount": "500ml"}]}]}
    fried = nutrition.estimate(dict(base, title="鹽酥雞", steps=["油溫 170 度下鍋炸至金黃"]))
    plain = nutrition.estimate(dict(base, title="油", steps=["倒入"]))
    assert fried["total"]["kcal"] < plain["total"]["kcal"] * 0.2
    assert "吸油" in fried["items"][0]["note"]


def test_implausible_servings_are_corrected():
    rec = {"title": "油飯", "servings": 1, "steps": ["蒸"], "ingredient_groups": [{"group": "", "items": [
        {"name": "糯米", "amount": "3斤"}]}]}
    est = nutrition.estimate(rec)
    assert est["servings_estimated"] and est["servings"] > 5


# ───────── 自然語言條件 ─────────
def test_nlq_scenario():
    r = nlq.parse("我想找一道適合兩個人吃、含有海鮮，而且製作時間不超過 30 分鐘的台灣料理")
    assert r["filters"] == {"max_time": 30, "servings": 2, "seafood": True}
    assert r["residual"] == "海鮮"


def test_nlq_negation_and_nutrition():
    r = nlq.parse("希望找一道有雞肉、蔬菜，且熱量不要太高的料理，不要加香菜也不要辣")
    assert r["filters"]["max_kcal"] == 400 and r["filters"]["spicy"] is False
    assert r["filters"]["exclude_ingredients"] == ["香菜"]
    assert [family(c) for c in r["ingredients"]] == ["雞肉"]


def test_nlq_negation_scope_stops_at_de():
    r = nlq.parse("不要花生的涼麵")
    assert r["filters"]["exclude_ingredients"] == ["花生"]
    assert r["ingredients"] == [] and r["residual"] == "涼麵"      # 涼麵是料理名，不是指定食材


def test_nlq_pure_condition_has_no_content():
    assert nlq.parse("熱量低一點")["residual"] == ""
    assert nlq.parse("滷肉飯")["filters"] == {}


@pytest.mark.parametrize("q,key,val", [
    ("一小時內可以完成的湯", "max_time", 60), ("300大卡以下的甜點", "max_kcal", 300),
    ("素食的小吃", "vegetarian", True), ("不含海鮮的麵", "seafood", False), ("高蛋白的料理", "min_protein", 20),
])
def test_nlq_conditions(q, key, val):
    assert nlq.parse(q)["filters"][key] == val


# ───────── 檢索元件 ─────────
def test_bm25_ranks_matching_doc_first():
    bm = BM25(["蚵仔煎 蚵仔 雞蛋 地瓜粉", "滷肉飯 豬絞肉 醬油", "珍珠奶茶 紅茶 牛奶 粉圓"])
    s, hits = bm.scores("有蚵仔和雞蛋的小吃")
    assert int(np.argmax(s)) == 0 and s[1] == 0
    assert _merge_terms(hits[0]) == ["蚵仔", "雞蛋"]


def test_rank_metrics():
    rel = np.array([True, False, True, False, False])
    m = rank_metrics(np.array([1, 0, 3, 2, 4]), rel)            # 相關文件排在第 2、4 名
    assert m["MRR"] == 0.5 and m["P@1"] == 0.0
    assert m["MAP"] == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert rank_metrics(np.array([0, 2, 1, 3, 4]), rel)["MAP"] == 1.0
    assert rank_metrics(np.arange(5), np.zeros(5, dtype=bool)) == {}


def test_auc():
    assert auc(np.array([0.9, 0.8]), np.array([0.1, 0.2, 0.3])) == 1.0
    assert auc(np.array([0.1]), np.array([0.5, 0.9])) == 0.0


# ───────── 爬蟲解析與前處理 ─────────
RECIPE_HTML = """<html><head>
<script type="application/ld+json">{"@graph":[{"@type":"Recipe","name":"蚵仔煎 by A","author":{"name":"A"},
 "keywords":["蚵仔"],"image":["https://img/x.jpg"],
 "recipeInstructions":[{"@type":"HowToStep","text":"煎一煎"},{"@type":"HowToStep","text":"淋醬"}]}]}</script>
<meta property="og:image" content="https://img/w:1200/x.jpg"></head><body>
<h1 id="recipe-name"> 蚵仔煎 </h1>
<div class="servings-info"><span class="num">2</span></div><div class="time-info"><span class="num">30</span></div>
<div class="ingredients-groups"><div class="group"><ul>
 <li class="ingredient"><div class="ingredient-name"><a>鮮蚵</a></div><div class="ingredient-unit">8~10顆</div></li></ul></div>
 <div class="group"><div class="group-name">粉漿</div><ul>
 <li class="ingredient"><div class="ingredient-name">地瓜粉</div><div class="ingredient-unit">24克</div></li></ul></div></div>
</body></html>"""


def test_parse_recipe():
    r = crawl.parse_recipe(RECIPE_HTML, "1")
    assert r["title"] == "蚵仔煎" and r["servings"] == 2 and r["time_min"] == 30 and r["author"] == "A"
    assert r["steps"] == ["煎一煎", "淋醬"]
    assert [g["group"] for g in r["ingredient_groups"]] == ["", "粉漿"]
    assert r["ingredient_groups"][0]["items"] == [{"name": "鮮蚵", "amount": "8~10顆"}]


def test_parse_search():
    html = ('<script type=\'application/ld+json\'>{"@type":"ItemList","itemListElement":['
            '{"@type":"ListItem","url":"https://icook.tw/recipes/12","name":"蚵仔煎 by A"},'
            '{"@type":"ListItem","url":"https://icook.tw/recipes/34","name":"滷肉飯 by B"}]}</script>')
    assert [(c["id"], c["name"]) for c in crawl.parse_search(html)] == [("12", "蚵仔煎"), ("34", "滷肉飯")]


def test_clean_text():
    assert preprocess.clean_text("超好吃🤤 ＡＢＣ　#夜市 https://x.y/z\n\n  第二行") == "超好吃 ABC\n第二行"
    assert preprocess.clean_description("描述\n很好吃\n【關鍵字】：蚵仔、蛋") == "很好吃"
    assert preprocess.estimate_time(["煮 10 分鐘", "燜半小時"]) == 10 + 30 + 6


# ───────── 整合（需要已建好的資料與向量） ─────────
@pytest.fixture(scope="module")
def engine():
    from food.embed import emb_dir
    from food.search import Engine
    if not config.RECIPES.exists() or not (emb_dir() / "meta.json").exists():
        pytest.skip("尚未建立 recipes.json／向量")
    return Engine(load_encoder=False)


def test_engine_filters_and_explanations(engine):
    q = engine.txt[0]                                                # 拿資料庫裡的向量當查詢，免載入模型
    res = engine.search("海鮮 30分鐘內", k=10, q_text_emb=q)
    assert res["parsed"]["filters"]["max_time"] == 30 and res["parsed"]["filters"]["seafood"] is True
    for x in res["results"]:
        assert x["recipe"]["time_min"] <= 30 and x["recipe"]["tags"]["seafood"]
        assert any(r.startswith("符合條件") for r in x["reasons"])
        assert {c["channel"] for c in x["channels"]} == {"t2i", "t2t", "lex"}


def test_engine_image_query_finds_itself_first(engine):
    res = engine.search(q_img_emb=engine.img[3], k=3)
    assert res["results"][0]["recipe"]["id"] == engine.recipes[3]["id"]
    assert res["results"][0]["channels"][0]["raw"] == pytest.approx(1.0, abs=1e-3)
    assert engine.similar(engine.recipes[3]["id"], k=5, other_dish_only=True)[0]["recipe"]["dish"] != engine.recipes[3]["dish"]


def test_engine_impossible_filters_are_relaxed(engine):
    res = engine.search("", k=5, filters={"max_kcal": 1, "min_protein": 500})
    assert res["relaxed"] and len(res["results"]) == 5


def test_engine_fridge(engine):
    out = engine.fridge(["雞蛋", "蚵仔", "小白菜", "不存在的東西xyz"])
    assert out["have"] == ["雞蛋", "蚵仔", "小白菜"] and out["unknown"] == ["不存在的東西xyz"]
    assert out["results"] and all(set(r["have"]) <= {"雞蛋", "蚵仔", "小白菜"} for r in out["results"])
    assert out["results"][0]["coverage"] >= out["results"][-1]["coverage"] - 0.5


# ───────── 四個搜尋維度：料理方式／廚具／手邊食材／類型 ─────────
@pytest.mark.parametrize("q,key,value", [
    ("想吃炸的", "methods", ["炸"]), ("用蒸的比較健康", "methods", ["蒸"]),
    ("用氣炸鍋做的點心", "equipment", ["氣炸鍋"]), ("只有電鍋，想吃飯", "owned_equipment", ["電鍋"]),
    ("沒有烤箱，想吃甜點", "exclude_equipment", ["烤箱"]), ("只有電鍋，想吃飯", "categories", ["飯類"]),
    ("想喝湯", "categories", ["湯羹"]), ("來點甜的", "categories", ["甜品"]),
])
def test_nlq_dimensions(q, key, value):
    assert nlq.parse(q)["filters"].get(key) == value


def test_nlq_dimensions_do_not_split_dish_names():
    assert nlq.parse("牛肉麵")["filters"] == {}                      # 「麵」不是「想吃麵類」
    assert "categories" not in nlq.parse("想吃麵線")["filters"]
    assert "methods" not in nlq.parse("我有氣炸鍋和雞腿")["filters"]  # 氣炸鍋是廚具，不等於要油炸
    assert "methods" not in nlq.parse("炸雞排怎麼做")["filters"]      # 料理名裡的「炸」不算指定料理方式
    # 形容料理的句子不是在指定條件：不拿來做硬篩選
    assert "methods" not in nlq.parse("切成小塊裹粉油炸、撒胡椒鹽的炸雞")["filters"]
    assert "methods" not in nlq.parse("中藥材和豬肚一起燉的湯")["filters"]
    assert "equipment" not in nlq.parse("放在蒸籠裡的小包子")["filters"]


def test_nlq_have_ingredients():
    p = nlq.parse("冰箱剩下豆腐跟絞肉，想吃辣的")
    assert p["have"] == ["豆腐", "豬絞肉"] and p["filters"]["spicy"] is True
    assert nlq.parse("外皮酥脆、裡面有蚵仔和雞蛋")["have"] == []        # 「裡面有」是描述料理，不是手邊食材
    assert nlq.parse("我有雞蛋，不要香菜")["have"] == ["雞蛋"]


def test_derive_equipment():
    eq = preprocess.derive_equipment
    assert eq("放入電鍋，外鍋一杯水蒸熟", ["蒸"]) == ["電鍋"]
    assert eq("熱鍋後下蒜末爆香，放入高麗菜拌炒", ["炒"]) == ["平底鍋／炒鍋"]
    assert eq("雞腿放進氣炸鍋 180 度氣炸 15 分鐘", ["炸"]) == ["氣炸鍋"]
    assert eq("水滾後放入麵條煮熟", []) == ["湯鍋"]
    assert eq("所有材料倒入杯中攪拌均勻", []) == []


def test_owner_of_prefers_the_most_specific_dish():
    assert crawl.owner_of("氣炸鍋炸雞翅") == "炸雞翅"                  # 不歸給「炸雞」
    assert crawl.owner_of("古早味蚵仔煎") == "蚵仔煎"
    assert crawl.owner_of("番茄義大利麵") is None


def test_discover_only_accepts_dish_like_keywords():
    from food import dishes, scheduler
    raw = {str(i): {"keywords": ["青木瓜排骨湯", "金瓜炒米粉", "高麗菜", "簡單", "晚餐",
                                 "大同電鍋", "悶燒鍋", "下午茶", "韓式煎餅"]} for i in range(5)}
    n = len(dishes.DISHES)
    try:
        found = scheduler.discover(raw, limit=5)
        # 金瓜炒米粉含有已知的「炒米粉」→ 本來就搜得到，不另外加；高麗菜是食材；簡單、晚餐不像料理名；
        # 大同電鍋、悶燒鍋是廚具，下午茶是場合，韓式煎餅不是台灣料理
        assert [d["name"] for d in found] == ["青木瓜排骨湯"] and found[0]["category"] == "湯羹"
        assert dishes.DISH_CATEGORY["青木瓜排骨湯"] == "湯羹"
    finally:                                                          # 不要讓測試污染料理清單
        for d in dishes.DISHES[n:]:
            dishes.DISH_NAMES.remove(d[0]); dishes.DISH_CATEGORY.pop(d[0]); dishes.DISH_ALIASES.pop(d[0])
        del dishes.DISHES[n:]


def test_engine_dimension_filters(engine):
    res = engine.search("", k=30, filters={"methods": ["蒸"], "equipment": ["電鍋"]})
    assert res["results"] and not res["relaxed"] and not res["scored"]
    assert all("蒸" in x["recipe"]["tags"]["methods"] and "電鍋" in x["recipe"]["tags"]["equipment"] for x in res["results"])
    res = engine.search("", k=30, filters={"owned_equipment": ["電鍋"], "exclude_equipment": ["電鍋"]})
    assert all(set(x["recipe"]["tags"]["equipment"]) <= {"蒸籠／蒸鍋"} for x in res["results"])
    res = engine.search("", k=60, filters={"owned_equipment": ["電鍋"]})       # 電鍋可以代替蒸籠
    assert all(set(x["recipe"]["tags"]["equipment"]) <= {"電鍋", "蒸籠／蒸鍋"} for x in res["results"])


def test_engine_have_ingredients_rank_by_coverage(engine):
    res = engine.search("", k=10, filters={"have_ingredients": ["豆腐", "皮蛋", "不存在的東西xyz"]})
    assert res["parsed"]["have"] == ["豆腐", "皮蛋"] and res["parsed"]["unknown_have"] == ["不存在的東西xyz"]
    assert res["scored"] and all(x["have"] for x in res["results"])
    assert set(res["results"][0]["have"]) == {"豆腐", "皮蛋"} and res["results"][0]["missing"] == []
    assert any(c["channel"] == "have" for c in res["results"][0]["channels"])
