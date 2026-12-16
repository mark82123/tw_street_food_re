"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toFixed(d));

const CH = {
  t2i: { label: "文字↔照片", color: "var(--c-t2i)" }, t2t: { label: "文字↔食譜文字", color: "var(--c-t2t)" },
  lex: { label: "關鍵字 BM25", color: "var(--c-lex)" }, ing: { label: "指定食材", color: "var(--c-ing)" },
  i2i: { label: "照片↔照片", color: "var(--c-i2i)" }, i2t: { label: "照片↔食譜文字", color: "var(--c-i2t)" },
  have: { label: "手邊食材", color: "var(--c-have)" },
};
const state = { meta: null, file: null, weights: {}, browse: { category: "", dish: "" },
  // 四個搜尋維度：料理方式、廚具、想吃的類型（可複選）＋手邊食材
  dims: { methods: new Set(), equip: new Set(), cats: new Set() }, have: [],
  // 我的廚房：存在這個瀏覽器的 localStorage
  kitchen: { equipment: [], pantry: [], useEq: false, usePantry: false },
  // 以下只用來把目前狀態寫回網址（syncUrl）：
  view: "search", imgUrl: null, searched: null, recipe: null };

const KITCHEN_KEY = "tsfe.kitchen.v1";
function loadKitchen() {
  try {
    const k = JSON.parse(localStorage.getItem(KITCHEN_KEY) || "{}");
    state.kitchen = { equipment: Array.isArray(k.equipment) ? k.equipment.map(String) : [], pantry: Array.isArray(k.pantry) ? k.pantry.map(String) : [],
      useEq: !!k.useEq, usePantry: !!k.usePantry };
  } catch (_) { /* 不能用 localStorage（無痕或被停用）：這次先放在記憶體裡 */ }
}
function saveKitchen() {
  try { localStorage.setItem(KITCHEN_KEY, JSON.stringify(state.kitchen)); return true; } catch (_) { return false; }
}

/* ───────── 網址狀態 ─────────
 * 每次搜尋、切換分頁、冰箱推薦、瀏覽、開關食譜後，把狀態寫回網址（replaceState），
 * 重新整理或把網址傳給別人都能還原。上傳的照片放不進網址；只有來自網址的圖（範例圖、?img=）會保留。 */
const FILTER_KEYS = { kcal: "#f-kcal", time: "#f-time", serv: "#f-serv", inc: "#f-inc", exc: "#f-exc" };
const FILTER_CHECKS = { seafood: "#f-seafood", veg: "#f-veg", mild: "#f-mild" };
function searchSnapshot() {
  const s = {};
  const q = $("#q").value.trim();
  if (q) s.q = q;
  if (state.imgUrl) s.img = state.imgUrl;
  if (q && state.file && $("#alpha").value !== "0.5") s.alpha = $("#alpha").value;
  if (state.dims.methods.size) s.m = [...state.dims.methods].join(",");
  if (state.dims.equip.size) s.eq = [...state.dims.equip].join(",");
  if (state.dims.cats.size) s.cat = [...state.dims.cats].join(",");
  if (state.have.length) s.have = state.have.join(",");
  if ($("#use-kitchen-eq").checked) s.own = "1";
  if ($("#use-pantry").checked) s.pan = "1";
  for (const [k, id] of Object.entries(FILTER_KEYS)) { const v = $(id).value.trim(); if (v) s[k] = v; }
  for (const [k, id] of Object.entries(FILTER_CHECKS)) if ($(id).checked) s[k] = "1";
  if (!$("#f-auto").checked) s.auto = "0";
  if ($("#f-fusion").value !== "zscore") s.fusion = $("#f-fusion").value;
  const w = Object.keys(CH).filter((c) => state.weights[c] !== state.meta.default_weights[c]).map((c) => `${c}:${state.weights[c]}`);
  if (w.length) s.w = w.join(",");
  return s;
}
function syncUrl() {
  const u = new URLSearchParams();
  if (state.view !== "search") u.set("view", state.view);
  Object.entries(state.searched || {}).forEach(([k, v]) => u.set(k, v));
  if (state.browse.category) u.set("bcat", state.browse.category);
  if (state.browse.dish) u.set("bdish", state.browse.dish);
  if (state.recipe) u.set("recipe", state.recipe);
  const qs = u.toString();
  try { history.replaceState(null, "", location.pathname + (qs ? "?" + qs : "")); } catch (_) { /* file:// 或沙箱內不能改網址時略過 */ }
}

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
  if (name === "kitchen") renderKitchen();
  state.view = name; syncUrl();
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
      ${(item.have || []).length ? `<div class="ings">${item.have.map((x) => `<span class="chip ok">✓ ${esc(x)}</span>`).join("")}${(item.missing || []).map((x) => `<span class="chip miss">缺 ${esc(x)}</span>`).join("")}</div>` : ""}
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
function setFile(f, url = null) {
  state.file = f || null;
  state.imgUrl = f ? url : null;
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
  // 表單裡有 id="reset" 的按鈕，會蓋掉 form.reset，所以從 prototype 呼叫
  HTMLFormElement.prototype.reset.call($("#search-form")); setFile(null); buildWeights();
  Object.values(state.dims).forEach((d) => d.clear()); state.have = []; buildDims(); renderHave();
  state.kitchen.useEq = state.kitchen.usePantry = false; saveKitchen(); syncKitchenToggles();
  ["#results", "#parsed", "#identify", "#legend"].forEach((s) => ($(s).innerHTML = ""));
  $("#search-status").textContent = ""; searchSeq++; $("#go").disabled = false;
  state.searched = null; syncUrl();
});

function collectFilters() {
  const f = {};
  const num = (id) => { const v = $(id).value.trim(); return v === "" ? null : Number(v); };
  const list = (id) => $(id).value.split(/[,，、\s]+/).map((s) => s.trim()).filter(Boolean);
  if (state.dims.methods.size) f.methods = [...state.dims.methods];
  if (state.dims.equip.size) f.equipment = [...state.dims.equip];
  if (state.dims.cats.size) f.categories = [...state.dims.cats];
  const have = [...state.have, ...($("#use-pantry").checked ? state.kitchen.pantry : [])];
  if (have.length) f.have_ingredients = [...new Set(have)];
  if ($("#use-kitchen-eq").checked && state.kitchen.equipment.length) f.owned_equipment = state.kitchen.equipment;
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

let searchSeq = 0;
$("#search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const pending = $("#have-input");
  if (pending.value.trim()) { addHave(pending.value); pending.value = ""; }
  const q = $("#q").value.trim(), filters = collectFilters();
  const status = $("#search-status");
  status.className = "status";
  if (!q && !state.file && !Object.keys(filters).length) {
    status.className = "status err"; status.textContent = "請輸入一句描述、上傳料理照片，或從下面任一個維度選一項。"; return;
  }
  state.searched = searchSnapshot(); syncUrl();
  const fd = new FormData();
  fd.append("q", q);
  if (state.file) fd.append("image", state.file);
  fd.append("alpha", $("#alpha").value);
  fd.append("k", "24");
  fd.append("filters", JSON.stringify(filters));
  fd.append("auto_parse", $("#f-auto").checked ? "true" : "false");
  fd.append("fusion", $("#f-fusion").value);
  fd.append("weights", JSON.stringify(state.weights));
  // 連點幾個維度標籤會送出好幾個請求：只採用最後一個的結果，先送後到的舊回應直接丟掉
  const seq = ++searchSeq;
  $("#go").disabled = true; status.textContent = "搜尋中…";
  try {
    const t0 = performance.now();
    const res = await api("/api/search", { method: "POST", body: fd });
    if (seq === searchSeq) renderSearch(res, performance.now() - t0);
  } catch (err) {
    if (seq === searchSeq) { status.className = "status err"; status.textContent = `搜尋失敗：${err.message}`; }
  } finally { if (seq === searchSeq) $("#go").disabled = false; }
});

function renderSearch(res, ms) {
  const status = $("#search-status");
  let msg = `資料庫 ${res.n_total} 篇中有 ${res.n_candidates} 篇符合條件，顯示前 ${res.results.length} 筆（${ms.toFixed(0)} ms）`;
  if (res.relaxed) msg = `沒有食譜同時符合所有條件，已改為不套用條件篩選、只依相似度排序。` + msg.replace(/中有.*?條件，/, "，");
  else if (!res.scored) msg += "。目前只有篩選條件，順序是隨機打散的；加一句描述或手邊食材就會依適合度排序";
  status.textContent = msg;
  const p = res.parsed, chips = [];
  (p.notes || []).filter((n) => !n.startsWith("手邊有")).forEach((n) => chips.push(`<span class="chip cond">${esc(n)}</span>`));
  (p.ingredients || []).forEach((n) => chips.push(`<span class="chip ok">偏好食材：${esc(n)}</span>`));
  if ((p.have || []).length) chips.push(`<span class="chip cond">手邊有：${esc(p.have.join("、"))}</span>`);
  if ((p.unknown_have || []).length) chips.push(`<span class="chip miss">認不得的食材：${esc(p.unknown_have.join("、"))}</span>`);
  $("#parsed").innerHTML = chips.length ? `<span class="ex-label">系統理解的條件：</span>${chips.join("")}` : "";
  const idn = res.identify;
  $("#identify").innerHTML = idn ? `
    <div><h4>這張照片可能是（依最相似的 10 張照片投票）</h4>${idn.knn.map((v) => voteHTML(v.dish, v.share)).join("")}</div>
    <div><h4>CLIP zero-shot 分類（與 ${state.meta.dishes.length} 個料理名稱的文字向量比對）</h4>${idn.zero_shot.map((v) => voteHTML(v.dish, v.prob)).join("")}</div>` : "";
  const used = [...new Set(res.results.flatMap((r) => r.channels.map((c) => c.channel)))];
  $("#legend").innerHTML = used.length ? `<span>分數來源：</span>` + used.map((c) => `<span><i style="background:${CH[c].color}"></i>${esc(CH[c].label)}</span>`).join("") : "";
  $("#results").innerHTML = res.results.length
    ? res.results.map((r, i) => cardHTML(r, i, explainHTML(r))).join("")
    : `<div class="empty">找不到符合的食譜，試著放寬條件或換個描述。</div>`;
}
const voteHTML = (name, v) => `<div class="vote"><span>${esc(name)}</span><span class="bar"><i style="width:${(v * 100).toFixed(0)}%"></i></span><span>${(v * 100).toFixed(0)}%</span></div>`;

function buildWeights(custom = {}) {
  state.weights = { ...state.meta.default_weights, ...custom };
  $("#weights").innerHTML = Object.keys(CH).map((c) => `<label><span><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${CH[c].color}"></i> ${esc(CH[c].label)} 權重</span>
    <input type="range" min="0" max="2" step="0.1" value="${state.weights[c]}" data-w="${c}"><output>${state.weights[c].toFixed(1)}</output></label>`).join("");
  $$("#weights input").forEach((inp) => inp.addEventListener("input", () => {
    state.weights[inp.dataset.w] = Number(inp.value); inp.nextElementSibling.textContent = Number(inp.value).toFixed(1);
  }));
}

function buildExamples() {
  const pick = (dish) => state.meta.samples?.[dish];
  const ex = [
    { label: "一句話：有雞蛋和高麗菜，想用煎的", q: "我有雞蛋和高麗菜，想用煎的做個餅" },
    { label: "一句話：只有電鍋，想吃飯", q: "只有電鍋，想吃飯" },
    { label: "一句話：氣炸鍋＋雞腿", q: "我有氣炸鍋和雞腿，不想太油" },
    { label: "條件：兩人、海鮮、30 分鐘內", q: "我想找一道適合兩個人吃、含有海鮮，而且製作時間不超過 30 分鐘的台灣料理。" },
    { label: "只記得外觀：外皮酥脆、有蚵仔和雞蛋", q: "外皮酥脆、裡面有蚵仔和雞蛋的台灣小吃。" },
    { label: "以圖搜尋", img: pick("牛肉麵") },
    { label: "照片＋文字：熱量低、有雞肉和蔬菜", q: "希望找一道有雞肉、蔬菜，且熱量不要太高的料理。", img: pick("涼麵") || pick("雞肉飯") },
  ].filter((x) => x.q || x.img);
  $("#examples").innerHTML = ex.map((x, i) => `<button type="button" class="chip" data-ex="${i}">${esc(x.label)}${x.img ? `<img src="${esc(x.img)}" alt="">` : ""}</button>`).join("");
  $$("#examples [data-ex]").forEach((b) => b.addEventListener("click", async () => {
    const x = ex[Number(b.dataset.ex)];
    $("#q").value = x.q || "";
    Object.values(state.dims).forEach((d) => d.clear()); state.have = []; buildDims(); renderHave();
    if (x.img) {
      const blob = await (await fetch(x.img)).blob();
      setFile(new File([blob], "example.jpg", { type: blob.type || "image/jpeg" }), x.img);
    } else setFile(null);
    updateMode();
    $("#search-form").requestSubmit();
  }));
}

/* ───────── 搜尋維度 ───────── */
function toggleChips(box, items, set, onChange) {
  $(box).innerHTML = items.map((x) => `<button type="button" class="chip ${set.has(x.name) ? "on" : ""}" aria-pressed="${set.has(x.name)}" data-v="${esc(x.name)}">${esc(x.name)}${x.count != null ? ` <small>${x.count}</small>` : ""}</button>`).join("");
  $$(`${box} [data-v]`).forEach((b) => b.addEventListener("click", () => {
    const v = b.dataset.v;
    set.has(v) ? set.delete(v) : set.add(v);
    b.classList.toggle("on", set.has(v)); b.setAttribute("aria-pressed", set.has(v));
    onChange();
  }));
}
function dimSearch() {
  // 取消最後一個條件後什麼都不剩：清掉結果就好，不要跳出「請輸入…」的錯誤
  if (!$("#q").value.trim() && !state.file && !Object.keys(collectFilters()).length) {
    ["#results", "#parsed", "#identify", "#legend"].forEach((x) => ($(x).innerHTML = ""));
    $("#search-status").className = "status"; $("#search-status").textContent = "";
    searchSeq++; $("#go").disabled = false;
    state.searched = null; syncUrl(); return;
  }
  $("#search-form").requestSubmit();
}
function buildDims() {
  const m = state.meta;
  toggleChips("#dim-methods", m.methods, state.dims.methods, dimSearch);
  toggleChips("#dim-equip", m.equipment.filter((e) => e.count), state.dims.equip, dimSearch);
  toggleChips("#dim-cats", m.categories, state.dims.cats, dimSearch);
}
function chipInput(inputSel, chipsSel, getList, onChange) {
  const render = () => {
    $(chipsSel).innerHTML = getList().map((x, i) => `<span class="chip on">${esc(x)} <button type="button" class="x" style="width:18px;height:18px;font-size:13px" data-rm="${i}" aria-label="移除 ${esc(x)}">×</button></span>`).join("");
    $$(`${chipsSel} [data-rm]`).forEach((b) => b.addEventListener("click", () => { getList().splice(Number(b.dataset.rm), 1); render(); onChange(); }));
  };
  const add = (text) => {
    text.split(/[,，、\n]+/).map((t) => t.trim()).filter(Boolean).forEach((t) => { if (!getList().includes(t)) getList().push(t); });
    render(); onChange();
  };
  $(inputSel).addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === "," || e.key === "，" || e.key === "、") && !e.isComposing) {
      if (e.target.value.trim()) { e.preventDefault(); e.stopPropagation(); add(e.target.value); e.target.value = ""; }
      else if (e.key !== "Enter") e.preventDefault();
    } else if (e.key === "Backspace" && !e.target.value && getList().length) { getList().pop(); render(); onChange(); }
  });
  return { render, add };
}
const haveBox = chipInput("#have-input", "#have-chips", () => state.have, () => {});
const renderHave = haveBox.render, addHave = haveBox.add;

/* ───────── 我的廚房（localStorage） ───────── */
const kSaved = () => { $("#k-status").textContent = saveKitchen() ? "已儲存在這個瀏覽器" : "這個瀏覽器不允許儲存，關掉分頁後會消失"; syncKitchenToggles(); };
const pantryBox = chipInput("#k-input", "#k-chips", () => state.kitchen.pantry, kSaved);
function renderKitchen() {
  const set = new Set(state.kitchen.equipment);
  toggleChips("#k-equip", state.meta.equipment.map((e) => ({ name: e.name })), set, () => { state.kitchen.equipment = [...set]; kSaved(); });
  pantryBox.render();
}
function syncKitchenToggles() {
  const k = state.kitchen, eq = $("#use-kitchen-eq"), pan = $("#use-pantry");
  eq.disabled = !k.equipment.length; pan.disabled = !k.pantry.length;
  eq.checked = k.useEq && !eq.disabled; pan.checked = k.usePantry && !pan.disabled;
  $("#kitchen-eq-note").textContent = k.equipment.length ? `（${k.equipment.join("、")}）` : "（還沒設定，到「我的廚房」記下家裡有的廚具）";
  $("#pantry-note").textContent = k.pantry.length ? `（${k.pantry.join("、")}）` : "（還沒設定，到「我的廚房」記下常備的食材）";
}
$("#use-kitchen-eq").addEventListener("change", (e) => { state.kitchen.useEq = e.target.checked; saveKitchen(); dimSearch(); });
$("#use-pantry").addEventListener("change", (e) => { state.kitchen.usePantry = e.target.checked; saveKitchen(); dimSearch(); });
$("#k-clear").addEventListener("click", () => {
  state.kitchen = { equipment: [], pantry: [], useEq: false, usePantry: false };
  kSaved(); renderKitchen();
});
$("#k-search").addEventListener("click", () => {
  const k = state.kitchen, st = $("#k-status");
  if (!k.equipment.length && !k.pantry.length) { st.textContent = "先選幾樣廚具或加幾樣食材。"; return; }
  k.useEq = k.equipment.length > 0; k.usePantry = k.pantry.length > 0; saveKitchen(); syncKitchenToggles();
  showView("search"); dimSearch();
});

/* ───────── 資料庫自動更新的狀態 ───────── */
async function loadCrawler() {
  const box = $("#crawler");
  let c;
  try { c = await api("/api/crawler"); } catch (_) { box.textContent = ""; return; }
  const when = (t) => new Date(t * 1000).toLocaleString("zh-TW", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
  let msg = c.running ? "正在自動蒐集新食譜…" : c.last_run ? `資料庫上次自動更新：${when(c.last_run)}，新增 ${c.last_added} 篇` : "資料庫尚未自動更新過";
  if (!c.running && c.last_discovered?.length) msg += `、新料理：${c.last_discovered.join("、")}`;
  if (!c.running && c.last_error) msg += "（上次更新失敗）";
  if (c.enabled && c.next_run && !c.running) msg += `；下次 ${when(c.next_run)}`;
  if (!c.enabled) msg += "；定期更新未啟用";
  box.innerHTML = `<span>${esc(msg)}</span><button type="button" id="crawl-now" ${c.running ? "disabled" : ""}>立即更新</button>`;
  $("#crawl-now").addEventListener("click", async () => {
    try { await api("/api/crawler/run", { method: "POST" }); } catch (_) { /* 狀態列會顯示 */ }
    setTimeout(loadCrawler, 800);
  });
  if (c.running) setTimeout(loadCrawler, 8000);
  else if (state.meta && c.n_recipes !== state.meta.n_recipes) refreshMeta();
}
async function refreshMeta() {
  state.meta = { ...(await api("/api/meta")) };
  const m = state.meta;
  $("#stats").innerHTML = `<span><b>${m.n_recipes}</b>篇食譜</span><span><b>${m.dishes.length}</b>種料理</span><span><b>${m.categories.length}</b>個類別</span>`;
  buildDims(); buildBrowse();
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
        ${(t.equipment || []).length ? `<div class="d-src">需要的廚具（由步驟推斷）：${esc(t.equipment.join("、"))}</div>` : ""}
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
  else f.categories = [...new Set(state.meta.dishes.map((d) => d.category))];   // 全部
  const fd = new FormData();
  fd.append("q", ""); fd.append("k", "60"); fd.append("filters", JSON.stringify(f));
  try {
    const res = await api("/api/search", { method: "POST", body: fd });
    $("#browse-status").textContent = `共 ${res.n_candidates} 篇，顯示 ${res.results.length} 篇`;
    $("#browse-results").innerHTML = res.results.map((r) => cardHTML(r, null)).join("");
  } catch (err) { $("#browse-status").textContent = `載入失敗：${err.message}`; }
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
  $("#stats").innerHTML = `<span><b>${m.n_recipes}</b>篇食譜</span><span><b>${m.dishes.length}</b>種料理</span><span><b>${m.categories.length}</b>個類別</span>`;
  const sug = m.top_ingredients.slice(0, 20).map((x) => `<button type="button" class="chip" data-add="${esc(x)}">${esc(x)}</button>`).join("");
  $("#have-suggest").innerHTML = sug; $("#k-suggest").innerHTML = sug;
  $$("#have-suggest [data-add]").forEach((b) => b.addEventListener("click", () => { addHave(b.dataset.add); dimSearch(); }));
  $$("#k-suggest [data-add]").forEach((b) => b.addEventListener("click", () => pantryBox.add(b.dataset.add)));
  loadKitchen(); syncKitchenToggles();
  buildWeights(); buildExamples(); buildDims(); buildBrowse(); updateMode(); loadCrawler();
  // 還原網址上的狀態（由 syncUrl 寫入；也可以手寫，例如 ?q=蚵仔煎、?have=蛋,蝦&m=煎、?recipe=ID）
  const p = new URLSearchParams(location.search);
  const view = p.get("view"), recipe = p.get("recipe");
  if (p.get("bcat") || p.get("bdish")) {
    state.browse = { category: p.get("bcat") || "", dish: p.get("bdish") || "" };
    buildBrowse();
  }
  const searchKeys = ["q", "img", "m", "eq", "cat", "have", "own", "pan", ...Object.keys(FILTER_KEYS), ...Object.keys(FILTER_CHECKS)];
  const hasSearch = searchKeys.some((k) => p.get(k));
  if (hasSearch) {
    $("#q").value = p.get("q") || "";
    const names = (key, list) => new Set((p.get(key) || "").split(",").filter((v) => list.some((x) => x.name === v)));
    state.dims = { methods: names("m", m.methods), equip: names("eq", m.equipment), cats: names("cat", m.categories) };
    buildDims();
    if (p.get("have")) addHave(p.get("have"));
    if (p.get("own")) state.kitchen.useEq = p.get("own") === "1";
    if (p.get("pan")) state.kitchen.usePantry = p.get("pan") === "1";
    syncKitchenToggles();
    for (const [k, id] of Object.entries(FILTER_KEYS)) if (p.get(k)) $(id).value = p.get(k);
    for (const [k, id] of Object.entries(FILTER_CHECKS)) $(id).checked = p.get(k) === "1";
    if (p.get("auto") === "0") $("#f-auto").checked = false;
    if (p.get("fusion")) $("#f-fusion").value = p.get("fusion");
    if (p.get("alpha")) $("#alpha").value = p.get("alpha");
    if (p.get("w")) {
      const custom = {};
      p.get("w").split(",").forEach((kv) => { const [c, v] = kv.split(":"); if (CH[c] && Number.isFinite(Number(v))) custom[c] = Math.min(2, Math.max(0, Number(v))); });
      buildWeights(custom);
    }
    if ([...Object.keys(FILTER_KEYS), ...Object.keys(FILTER_CHECKS)].some((k) => p.get(k)) || p.get("w") || p.get("fusion") || p.get("auto")) $(".adv").open = true;
    if (p.get("img")) {
      try { const blob = await (await fetch(p.get("img"))).blob(); setFile(new File([blob], "query.jpg", { type: blob.type || "image/jpeg" }), p.get("img")); } catch (_) { /* 忽略壞連結 */ }
    }
    updateMode();
  }
  showView(["browse", "kitchen"].includes(view) ? view : "search");
  if (hasSearch) $("#search-form").requestSubmit();
  if (recipe) openRecipe(recipe);
})();
