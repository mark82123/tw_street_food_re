"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toFixed(d));

const CH = {
  t2i: { label: "文字↔照片", color: "var(--c-t2i)" }, t2t: { label: "文字↔食譜文字", color: "var(--c-t2t)" },
  lex: { label: "關鍵字 BM25", color: "var(--c-lex)" }, ing: { label: "指定食材", color: "var(--c-ing)" },
  i2i: { label: "照片↔照片", color: "var(--c-i2i)" }, i2t: { label: "照片↔食譜文字", color: "var(--c-i2t)" },
};
const state = { meta: null, file: null, weights: {}, fridge: [], browse: { category: "", dish: "" } };

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `伺服器回應 ${r.status}`;
    try { const j = await r.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) { /* 非 JSON */ }
    throw new Error(msg);
  }
  return r.json();
}

/* ───────── 分頁 ───────── */
$$(".tabs button").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
function showView(name) {
  $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.view === name));
  $$(".view").forEach((v) => (v.hidden = v.id !== `view-${name}`));
  if (name === "browse" && !$("#browse-results").children.length) browse();
  if (name === "about") loadAbout();
}

/* ───────── 卡片 ───────── */
function metaline(c) {
  const t = c.time_min != null ? `${c.time_min} 分鐘${c.time_estimated ? "（估）" : ""}` : "時間未提供";
  return `<div class="metaline"><span><b>${fmt(c.kcal)}</b> kcal／人份</span><span>${esc(t)}</span><span>${c.servings} 人份</span></div>`;
}
function cardHTML(item, i, extra = "") {
  const c = item.recipe;
  return `<article class="card">
    <button class="pic" data-open="${esc(c.id)}" aria-label="查看 ${esc(c.title)}">
      <img loading="lazy" src="${esc(c.image)}" alt="${esc(c.title)}">
      <span class="badge">${esc(c.dish)}・${esc(c.category)}</span>
      ${i != null ? `<span class="rank">${i + 1}</span>` : ""}
    </button>
    <div class="body">
      <h3><button data-open="${esc(c.id)}">${esc(c.title)}</button></h3>
      ${metaline(c)}
      ${c.main_ingredients.length ? `<div class="ings">${c.main_ingredients.slice(0, 5).map((x) => `<span class="chip">${esc(x)}</span>`).join("")}</div>` : ""}
      ${extra}
    </div></article>`;
}
function explainHTML(item) {
  const reasons = (item.reasons || []).map((r) => `<li class="${r.startsWith("符合條件") ? "cond" : ""}">${esc(r)}</li>`).join("");
  const pos = (item.channels || []).filter((c) => c.contribution > 0);
  const tot = pos.reduce((a, c) => a + c.contribution, 0) || 1;
  const bar = pos.map((c) => `<span class="seg" style="width:${(c.contribution / tot * 100).toFixed(1)}%;background:${CH[c.channel].color}" title="${esc(CH[c.channel].label)} 貢獻 ${c.contribution.toFixed(2)}"></span>`).join("");
  const rows = (item.channels || []).map((c) => `<tr><td><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${CH[c.channel].color}"></i> ${esc(CH[c.channel].label)}</td><td>${c.raw.toFixed(3)}</td><td>#${c.rank}</td><td>${c.contribution >= 0 ? "+" : ""}${c.contribution.toFixed(2)}</td></tr>`).join("");
  return `<ul class="reasons">${reasons}</ul>
    ${bar ? `<div class="contrib" role="img" aria-label="各通道對總分的貢獻比例">${bar}</div>` : ""}
    ${rows ? `<details><summary>分數明細（總分 ${item.score.toFixed(2)}）</summary>
      <table class="score-table"><tr><th>通道</th><th>原始分數</th><th>排名</th><th>貢獻</th></tr>${rows}</table></details>` : ""}`;
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-open]");
  if (b) openRecipe(b.dataset.open);
});

/* ───────── 搜尋 ───────── */
const fileInput = $("#file"), drop = $("#drop"), preview = $("#preview");
function setFile(f) {
  state.file = f || null;
  if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  if (f) { preview.src = URL.createObjectURL(f); preview.hidden = false; $("#clear-img").hidden = false; $("#drop-hint").hidden = true; }
  else { preview.removeAttribute("src"); preview.hidden = true; $("#clear-img").hidden = true; $("#drop-hint").hidden = false; fileInput.value = ""; }
  updateMode();
}
drop.addEventListener("click", (e) => { if (e.target.id !== "clear-img") fileInput.click(); });
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
$("#clear-img").addEventListener("click", (e) => { e.stopPropagation(); setFile(null); });
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { const f = [...e.dataTransfer.files].find((x) => x.type.startsWith("image/")); if (f) setFile(f); });
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f && !$("#view-search").hidden) setFile(f);
});
$("#q").addEventListener("input", updateMode);
$("#q").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("#search-form").requestSubmit(); });
$("#alpha").addEventListener("input", updateMode);
function updateMode() {
  const hasT = $("#q").value.trim().length > 0, hasI = !!state.file;
  $("#alpha-row").hidden = !(hasT && hasI);
  const a = Number($("#alpha").value);
  $("#alpha-out").textContent = `文字 ${Math.round(a * 100)}%・照片 ${Math.round((1 - a) * 100)}%`;
  $("#mode").textContent = hasT && hasI ? "模式：文字＋照片 混合搜尋" : hasI ? "模式：以圖搜尋" : hasT ? "模式：文字搜尋" : "";
}
$("#reset").addEventListener("click", () => {
  $("#search-form").reset(); setFile(null); buildWeights();
  ["#results", "#parsed", "#identify", "#legend"].forEach((s) => ($(s).innerHTML = ""));
  $("#search-status").textContent = "";
});

function collectFilters() {
  const f = {};
  const num = (id) => { const v = $(id).value.trim(); return v === "" ? null : Number(v); };
  const list = (id) => $(id).value.split(/[,，、\s]+/).map((s) => s.trim()).filter(Boolean);
  if ($("#f-category").value) f.categories = [$("#f-category").value];
  if (num("#f-kcal") != null) f.max_kcal = num("#f-kcal");
  if (num("#f-time") != null) f.max_time = num("#f-time");
  if (num("#f-serv") != null) f.servings = num("#f-serv");
  if (list("#f-inc").length) f.include_ingredients = list("#f-inc");
  if (list("#f-exc").length) f.exclude_ingredients = list("#f-exc");
  if ($("#f-seafood").checked) f.seafood = true;
  if ($("#f-veg").checked) f.vegetarian = true;
  if ($("#f-mild").checked) f.spicy = false;
  return f;
}

$("#search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#q").value.trim(), filters = collectFilters();
  const status = $("#search-status");
  status.className = "status";
  if (!q && !state.file && !Object.keys(filters).length) {
    status.className = "status err"; status.textContent = "請輸入文字描述、上傳料理照片，或至少設定一個篩選條件。"; return;
  }
  const fd = new FormData();
  fd.append("q", q);
  if (state.file) fd.append("image", state.file);
  fd.append("alpha", $("#alpha").value);
  fd.append("k", "24");
  fd.append("filters", JSON.stringify(filters));
  fd.append("auto_parse", $("#f-auto").checked ? "true" : "false");
  fd.append("fusion", $("#f-fusion").value);
  fd.append("weights", JSON.stringify(state.weights));
  $("#go").disabled = true; status.textContent = "搜尋中…";
  try {
    const t0 = performance.now();
    const res = await api("/api/search", { method: "POST", body: fd });
    renderSearch(res, performance.now() - t0);
  } catch (err) {
    status.className = "status err"; status.textContent = `搜尋失敗：${err.message}`;
  } finally { $("#go").disabled = false; }
});

function renderSearch(res, ms) {
  const status = $("#search-status");
  let msg = `資料庫 ${res.n_total} 篇中有 ${res.n_candidates} 篇符合條件，顯示前 ${res.results.length} 筆（${ms.toFixed(0)} ms）`;
  if (res.relaxed) msg = `沒有食譜同時符合所有條件，已改為不套用條件篩選、只依相似度排序。` + msg.replace(/中有.*?條件，/, "，");
  status.textContent = msg;
  const p = res.parsed, chips = [];
  (p.notes || []).forEach((n) => chips.push(`<span class="chip cond">${esc(n)}</span>`));
  (p.ingredients || []).forEach((n) => chips.push(`<span class="chip ok">偏好食材：${esc(n)}</span>`));
  $("#parsed").innerHTML = chips.length ? `<span class="ex-label">系統理解的條件：</span>${chips.join("")}` : "";
  const idn = res.identify;
  $("#identify").innerHTML = idn ? `
    <div><h4>這張照片可能是（依最相似的 10 張照片投票）</h4>${idn.knn.map((v) => voteHTML(v.dish, v.share)).join("")}</div>
    <div><h4>CLIP zero-shot 分類（與 ${state.meta.dishes.length}+ 個料理名稱的文字向量比對）</h4>${idn.zero_shot.map((v) => voteHTML(v.dish, v.prob)).join("")}</div>` : "";
  const used = [...new Set(res.results.flatMap((r) => r.channels.map((c) => c.channel)))];
  $("#legend").innerHTML = used.length ? `<span>分數來源：</span>` + used.map((c) => `<span><i style="background:${CH[c].color}"></i>${esc(CH[c].label)}</span>`).join("") : "";
  $("#results").innerHTML = res.results.length
    ? res.results.map((r, i) => cardHTML(r, i, explainHTML(r))).join("")
    : `<div class="empty">找不到符合的食譜，試著放寬條件或換個描述。</div>`;
}
const voteHTML = (name, v) => `<div class="vote"><span>${esc(name)}</span><span class="bar"><i style="width:${(v * 100).toFixed(0)}%"></i></span><span>${(v * 100).toFixed(0)}%</span></div>`;

function buildWeights() {
  state.weights = { ...state.meta.default_weights };
  $("#weights").innerHTML = Object.keys(CH).map((c) => `<label><span><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${CH[c].color}"></i> ${esc(CH[c].label)} 權重</span>
    <input type="range" min="0" max="2" step="0.1" value="${state.weights[c]}" data-w="${c}"><output>${state.weights[c].toFixed(1)}</output></label>`).join("");
  $$("#weights input").forEach((inp) => inp.addEventListener("input", () => {
    state.weights[inp.dataset.w] = Number(inp.value); inp.nextElementSibling.textContent = Number(inp.value).toFixed(1);
  }));
}

function buildExamples() {
  const pick = (dish) => state.meta.samples?.[dish];
  const ex = [
    { label: "文字：雞肉、米、醬油的傳統小吃", q: "台灣傳統小吃，使用雞肉、米及醬油製作的料理。" },
    { label: "跨模態：外皮酥脆、有蚵仔和雞蛋", q: "外皮酥脆、裡面有蚵仔和雞蛋的台灣小吃。" },
    { label: "條件：兩人、海鮮、30 分鐘內", q: "我想找一道適合兩個人吃、含有海鮮，而且製作時間不超過 30 分鐘的台灣料理。" },
    { label: "以圖搜尋", img: pick("牛肉麵") },
    { label: "混合：這張照片＋熱量低、有雞肉和蔬菜", q: "希望找一道有雞肉、蔬菜，且熱量不要太高的料理。", img: pick("涼麵") || pick("雞肉飯") },
    { label: "只記得外觀：白色半透明、淋醬的圓形點心", q: "白色半透明、圓圓的、淋上甜辣醬的蒸點心" },
  ].filter((x) => x.q || x.img);
  $("#examples").innerHTML = ex.map((x, i) => `<button type="button" class="chip" data-ex="${i}">${esc(x.label)}${x.img ? `<img src="${esc(x.img)}" alt="">` : ""}</button>`).join("");
  $$("#examples [data-ex]").forEach((b) => b.addEventListener("click", async () => {
    const x = ex[Number(b.dataset.ex)];
    $("#q").value = x.q || "";
    if (x.img) {
      const blob = await (await fetch(x.img)).blob();
      setFile(new File([blob], "example.jpg", { type: blob.type || "image/jpeg" }));
    } else setFile(null);
    updateMode();
    $("#search-form").requestSubmit();
  }));
}

/* ───────── 食譜詳情 ───────── */
const modal = $("#modal");
$("#modal-close").addEventListener("click", () => modal.close());
modal.addEventListener("click", (e) => { if (e.target === modal) modal.close(); });

const BASIS = { weight: "重量", volume: "體積換算", piece: "單位換算", default: "預設單位重", vague: "適量→預設值", unknown: "無法換算" };
async function openRecipe(id) {
  const body = $("#modal-body");
  body.innerHTML = `<p class="status">載入中…</p>`;
  if (!modal.open) modal.showModal();
  let r;
  try { r = await api(`/api/recipe/${encodeURIComponent(id)}`); }
  catch (err) { body.innerHTML = `<p class="status err">載入失敗：${esc(err.message)}</p>`; return; }
  const n = r.nutrition, per = n.per_serving, cov = n.coverage;
  const e = { p: per.protein * 4, f: per.fat * 9, c: per.carb * 4 };
  const et = e.p + e.f + e.c || 1;
  const macro = (label, g, kcal, color) => `<div class="macro"><span>${label}</span><span class="bar"><i style="width:${(kcal / et * 100).toFixed(0)}%;background:${color}"></i></span><span><b style="color:var(--ink)">${fmt(g, 1)} g</b>・${(kcal / et * 100).toFixed(0)}% 熱量</span></div>`;
  const tags = [];
  const t = r.tags;
  if (t.vegetarian) tags.push("素食");
  if (t.seafood) tags.push("含海鮮");
  t.meats.forEach((m) => tags.push(m));
  if (t.egg) tags.push("蛋");
  if (t.dairy) tags.push("乳製品");
  if (t.spicy) tags.push("辣");
  t.methods.forEach((m) => tags.push(m));
  let rows = "", last = null;
  n.items.forEach((it) => {
    if (it.group !== last && it.group) rows += `<tr class="grp"><td colspan="4">${esc(it.group)}</td></tr>`;
    last = it.group;
    const src = it.canon ? `${esc(it.canon)}${it.tfda ? `（TFDA：${esc(it.tfda)}）` : "（手動值）"}` : "未對應到營養資料";
    rows += `<tr><td>${esc(it.name)}<small>${src}</small></td><td>${esc(it.amount || "—")}</td>
      <td class="n">${it.grams != null ? fmt(it.grams) + " g" : "—"}<small>${esc(BASIS[it.basis] || "")}</small></td>
      <td class="n">${it.kcal != null ? fmt(it.kcal) : "—"}${it.note ? `<small>${esc(it.note)}</small>` : ""}</td></tr>`;
  });
  body.innerHTML = `
    <div class="d-head">
      <img src="${esc(r.image)}" alt="${esc(r.title)}">
      <div>
        <h2 id="m-title">${esc(r.title)}</h2>
        <div class="d-src">${esc(r.dish)}・${esc(r.category)}　｜　作者 ${esc(r.author || "—")}　｜　<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">在${esc(r.source)}看原文</a></div>
        <div class="metaline"><span><b>${r.servings}</b> 人份${r.servings_estimated ? "（系統推估）" : ""}</span>
          <span>${r.time_min != null ? `<b>${r.time_min}</b> 分鐘${r.time_estimated ? "（由步驟推估）" : ""}` : "製作時間未提供"}</span></div>
        <div class="tagrow">${tags.map((x) => `<span class="chip">${esc(x)}</span>`).join("")}</div>
        <div class="d-desc">${esc(r.description)}</div>
      </div>
    </div>
    <div class="nut">
      <div class="kcal"><b>${fmt(per.kcal)}</b><span>kcal／每人份</span><span>整道約 ${fmt(n.total.kcal)} kcal</span></div>
      <div>
        ${macro("蛋白質", per.protein, e.p, "var(--c-ing)")}
        ${macro("脂肪", per.fat, e.f, "var(--c-t2t)")}
        ${macro("碳水化合物", per.carb, e.c, "var(--c-lex)")}
        <div class="metaline" style="margin-top:8px"><span>膳食纖維 <b>${fmt(per.fiber, 1)}</b> g</span><span>鈉 <b>${fmt(per.sodium_mg)}</b> mg</span></div>
      </div>
      <div class="nut-note">估算信心 <span class="conf ${esc(cov.confidence)}">${esc(cov.confidence)}</span>
        ：${cov.ingredients} 項食材中 ${cov.matched} 項對應到營養資料、${cov.measured} 項有明確份量。
        依衛福部食藥署食品營養成分資料庫（每 100 g）× 推估克數加總後除以份數；「適量」以預設值計，油炸用油以吸油率估算，僅供參考。</div>
    </div>
    <div class="d-cols">
      <div><h3>食材與份量</h3><div class="tbl-wrap"><table class="ing-table">
        <tr><th>食材</th><th>份量</th><th class="n">推估克數</th><th class="n">kcal</th></tr>${rows}</table></div></div>
      <div><h3>製作步驟</h3><ol class="steps">${r.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol></div>
    </div>
    <div class="sim">
      <div class="sim-head"><h3>外觀相似的料理</h3>
        <label style="color:var(--ink)"><input type="checkbox" id="sim-other"> 只看其他種類的小吃</label></div>
      <div class="sim-row" id="sim-row"></div>
    </div>`;
  modal.scrollTop = 0;
  const loadSim = async () => {
    try {
      const s = await api(`/api/similar/${encodeURIComponent(id)}?k=7&other=${$("#sim-other").checked ? 1 : 0}`);
      $("#sim-row").innerHTML = s.results.map((x) => `<button class="sim-item" data-open="${esc(x.recipe.id)}">
        <img loading="lazy" src="${esc(x.recipe.image)}" alt=""><span>${esc(x.recipe.title)}</span>
        <small>${esc(x.recipe.dish)}・相似度 ${x.similarity.toFixed(2)}</small></button>`).join("");
    } catch (err) { $("#sim-row").innerHTML = `<p class="status err">${esc(err.message)}</p>`; }
  };
  $("#sim-other").addEventListener("change", loadSim);
  loadSim();
}

/* ───────── 冰箱 ───────── */
function renderFridgeChips() {
  $("#fridge-chips").innerHTML = state.fridge.map((x, i) => `<span class="chip on">${esc(x)} <button type="button" class="x" style="width:18px;height:18px;font-size:13px" data-rm="${i}" aria-label="移除 ${esc(x)}">×</button></span>`).join("");
  $$("#fridge-chips [data-rm]").forEach((b) => b.addEventListener("click", () => { state.fridge.splice(Number(b.dataset.rm), 1); renderFridgeChips(); }));
}
function addFridge(text) {
  text.split(/[,，、\n]+/).map((s) => s.trim()).filter(Boolean).forEach((s) => { if (!state.fridge.includes(s)) state.fridge.push(s); });
  renderFridgeChips();
}
$("#fridge-input").addEventListener("keydown", (e) => {
  if ((e.key === "Enter" || e.key === "," || e.key === "，" || e.key === "、") && !e.isComposing) {
    if (e.target.value.trim()) { e.preventDefault(); addFridge(e.target.value); e.target.value = ""; }
    else if (e.key !== "Enter") e.preventDefault();
  } else if (e.key === "Backspace" && !e.target.value && state.fridge.length) { state.fridge.pop(); renderFridgeChips(); }
});
$("#fridge-reset").addEventListener("click", () => { state.fridge = []; renderFridgeChips(); $("#fridge-results").innerHTML = ""; $("#fridge-status").textContent = ""; });
$("#fridge-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = $("#fridge-input");
  if (inp.value.trim()) { addFridge(inp.value); inp.value = ""; }
  const status = $("#fridge-status"); status.className = "status";
  if (!state.fridge.length) { status.className = "status err"; status.textContent = "請先輸入至少一種食材。"; return; }
  status.textContent = "計算中…";
  try {
    const res = await api("/api/fridge", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ingredients: state.fridge, k: 24 }) });
    status.textContent = `辨識出的食材：${res.have.join("、") || "（無）"}` + (res.unknown.length ? `；無法辨識：${res.unknown.join("、")}` : "") + `。找到 ${res.results.length} 道可以做的料理。`;
    $("#fridge-results").innerHTML = res.results.length ? res.results.map((r, i) => cardHTML(r, i, `
      <div class="ings">${r.have.map((x) => `<span class="chip ok">✓ ${esc(x)}</span>`).join("")}${r.missing.map((x) => `<span class="chip miss">缺 ${esc(x)}</span>`).join("")}</div>
      <ul class="reasons"><li>${esc(r.reasons[0])}</li></ul>`)).join("") : `<div class="empty">目前的食材組合找不到合適的料理，試著多加幾樣。</div>`;
  } catch (err) { status.className = "status err"; status.textContent = `推薦失敗：${err.message}`; }
});

/* ───────── 瀏覽 ───────── */
function buildBrowse() {
  const cats = [{ name: "", count: state.meta.n_recipes }, ...state.meta.categories];
  $("#browse-cats").innerHTML = cats.map((c) => `<button class="chip ${state.browse.category === c.name ? "on" : ""}" data-cat="${esc(c.name)}">${esc(c.name || "全部")} <small>${c.count}</small></button>`).join("");
  const dishes = state.meta.dishes.filter((d) => !state.browse.category || d.category === state.browse.category);
  $("#browse-dishes").innerHTML = dishes.map((d) => `<button class="chip ${state.browse.dish === d.name ? "on" : ""}" data-dish="${esc(d.name)}">${esc(d.name)} <small>${d.count}</small></button>`).join("");
  $$("#browse-cats [data-cat]").forEach((b) => b.addEventListener("click", () => { state.browse = { category: b.dataset.cat, dish: "" }; buildBrowse(); browse(); }));
  $$("#browse-dishes [data-dish]").forEach((b) => b.addEventListener("click", () => { state.browse.dish = state.browse.dish === b.dataset.dish ? "" : b.dataset.dish; buildBrowse(); browse(); }));
}
async function browse() {
  const f = {};
  if (state.browse.dish) f.dishes = [state.browse.dish];
  else if (state.browse.category) f.categories = [state.browse.category];
  else f.dishes = state.meta.dishes.slice(0, 200).map((d) => d.name);
  const fd = new FormData();
  fd.append("q", ""); fd.append("k", "60"); fd.append("filters", JSON.stringify(f));
  try {
    const res = await api("/api/search", { method: "POST", body: fd });
    $("#browse-status").textContent = `共 ${res.n_candidates} 篇，顯示 ${res.results.length} 篇`;
    $("#browse-results").innerHTML = res.results.map((r) => cardHTML(r, null)).join("");
  } catch (err) { $("#browse-status").textContent = `載入失敗：${err.message}`; }
}

/* ───────── 說明與評估 ───────── */
let aboutLoaded = false;
async function loadAbout() {
  if (aboutLoaded) return; aboutLoaded = true;
  const m = state.meta;
  $("#about").innerHTML = `<h2>這個系統怎麼運作</h2>
    <p>資料庫目前有 <b>${m.n_recipes}</b> 篇食譜、${m.dishes.length} 種台灣小吃。每篇食譜的照片與文字都用
    <code>${esc(m.model)}</code>（${m.dim} 維）編碼到同一個向量空間，向量皆正規化，因此內積就是 cosine similarity。</p>
    <h3>五個檢索通道</h3>
    <ul>
      <li><b>文字↔照片</b>：查詢文字向量 × 食譜照片向量。這是 CLIP 的跨模態能力，食譜文字沒寫到的外觀也找得到。</li>
      <li><b>文字↔食譜文字</b>：查詢文字向量 × 食譜標題／主食材／描述的文字向量。</li>
      <li><b>關鍵字 BM25</b>：字元 bigram 的傳統全文檢索，補足 CLIP 對料理專有名詞與少見食材的弱點。</li>
      <li><b>照片↔照片</b>：上傳照片向量 × 食譜照片向量，找外觀相似的料理。</li>
      <li><b>照片↔食譜文字</b>：上傳照片向量 × 食譜文字向量。</li>
    </ul>
    <p>各通道的 cosine 分布不同（文字↔照片多落在 0.3–0.5，照片↔照片常在 0.6–0.9），不能直接相加；系統先把每個通道
    在整個資料庫上的分數轉成 z-score 再加權融合。混合搜尋時，滑桿決定文字端與照片端的比重。</p>
    <h3>結構化條件</h3>
    <p>「兩人份」「30 分鐘內」「不要辣」「熱量低」這類數字、否定與營養條件，向量相似度無法可靠表達，
    因此由規則從查詢中解析出來，到結構化資料（份數、時間、食材、營養估算、葷素標籤）做篩選，其餘語意才交給 CLIP 排序。</p>
    <h3>營養估算</h3>
    <p>食材名稱先正規化並對應到衛福部食藥署食品營養成分資料庫的樣品，份量（克、匙、杯、顆、適量…）換算成克數後加總，
    再除以份數。每篇食譜都會標示估算信心與逐項明細。</p>`;
  const box = $("#eval");
  try {
    const ev = await api("/api/eval");
    if (!ev.available) { box.innerHTML = `<h2>離線評估</h2><p>尚未產生評估結果。執行 <code>python -m food.evaluate</code> 後重新整理。</p>`; return; }
    box.innerHTML = `<h2>離線評估結果</h2><p>${esc(ev.summary || "")}</p>` + (ev.tables || []).map(tableHTML).join("");
  } catch (err) { box.innerHTML = `<p class="status err">${esc(err.message)}</p>`; }
}
function tableHTML(t) {
  const best = t.columns.map((_, j) => j === 0 ? null : Math.max(...t.rows.map((r) => typeof r[j] === "number" ? r[j] : -Infinity)));
  return `<h3>${esc(t.title)}</h3>${t.note ? `<p>${esc(t.note)}</p>` : ""}<div class="tbl-wrap"><table>
    <tr>${t.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>
    ${t.rows.map((r) => `<tr>${r.map((v, j) => `<td class="${j > 0 && typeof v === "number" && v === best[j] && t.highlight !== false ? "best" : ""}">${typeof v === "number" ? (Number.isInteger(v) && v > 1 ? v : v.toFixed(3)) : esc(v)}</td>`).join("")}</tr>`).join("")}
  </table></div>`;
}

/* ───────── 啟動 ───────── */
(async function init() {
  try {
    state.meta = await api("/api/meta");
  } catch (err) {
    $("#search-status").className = "status err";
    $("#search-status").textContent = `無法連上伺服器：${err.message}`;
    return;
  }
  const m = state.meta;
  $("#stats").innerHTML = `<span><b>${m.n_recipes}</b>篇食譜</span><span><b>${m.dishes.length}</b>種小吃</span><span><b>${m.categories.length}</b>個類別</span>`;
  $("#f-category").insertAdjacentHTML("beforeend", m.categories.map((c) => `<option value="${esc(c.name)}">${esc(c.name)}（${c.count}）</option>`).join(""));
  $("#fridge-suggest").innerHTML = m.top_ingredients.slice(0, 28).map((x) => `<button type="button" class="chip" data-add="${esc(x)}">${esc(x)}</button>`).join("");
  $$("#fridge-suggest [data-add]").forEach((b) => b.addEventListener("click", () => addFridge(b.dataset.add)));
  buildWeights(); buildExamples(); buildBrowse(); updateMode();
  // 網址參數：?q=文字 直接搜尋、?view=fridge&have=蛋,蝦、?recipe=ID 開啟食譜（方便分享與展示）
  const p = new URLSearchParams(location.search);
  if (p.get("view")) showView(p.get("view"));
  if (p.get("have")) { showView("fridge"); addFridge(p.get("have")); $("#fridge-form").requestSubmit(); }
  if (p.get("q") || p.get("img")) {
    $("#q").value = p.get("q") || "";
    if (p.get("img")) {
      try { const blob = await (await fetch(p.get("img"))).blob(); setFile(new File([blob], "query.jpg", { type: blob.type || "image/jpeg" })); } catch (_) { /* 忽略壞連結 */ }
    }
    updateMode(); $("#search-form").requestSubmit();
  }
  if (p.get("recipe")) openRecipe(p.get("recipe"));
})();
