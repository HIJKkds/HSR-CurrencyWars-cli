// 货币战争 Season 2 动态数据配置中心（零硬编码，全量实时读写后端数据库）
(() => {
  // [标题, 说明, 是否可保存]
  const TAB_META = {
    aliases: ["模板库别名映射", "为角色和装备配置英文或拼音文件名别名，用于匹配模板库图片；保存时自动同步到 data/ 与图库目录。", true],
    partners: ["奇遇伙伴与高费留牌", "维护奇遇伙伴变体识别关键词、决策倾向，以及写入 season_rules.yaml 的赛季默认高费辅助留牌名单（桌面端个人偏好会覆盖此默认名单）。", true],
    stages: ["阶段节点调度", "标记补给、首领与遭遇节点所在的回合号，帮助状态机在补给与装备箱界面准确分流。", true],
    halos: ["主角光环权重", "配置各主角光环的梯度、基础权重与适配角色/羁绊，决定是否直接选取或刷新。", true],
    tea_break: ["幕间茶歇选项权重", "配置幕间茶歇（幕后茶歇）增益选项的关键词、分位面权重及血量/金币/羁绊动态调权规则，返回默认基准分低于普通增益。", true],
    special_multi: ["特殊多选与织梦权重", "配置列车商店商品定价与优先级、装备选择覆写、安全退出面板关键词以及织梦单角色权重。", true],
    overrides: ["特殊伙伴 / 环境替代规则", "针对特殊机制伙伴或投资环境覆盖经济留钱、刷店抑制、强保/禁买角色等行为，保存前自动经引擎校验。", true],
    account_profile: ["账号星魂与奇缘星魂配置", "填写个人账号拥有的本体、星魂等级(0-6)与奇缘星魂，保存后同时对模型推理与 Agent 模式实时生效（默认全试用）。", true],
    weights_hub: ["角色 / 装备 / 投资权重工作台", "以下 2 项已有独立的实时调优工作台（另 2 项投资权重已迁至桌面端「策略」页），数据与本中心共用同一本地数据库，点击即可打开。", false],
  };
  const State = {
    tab: "aliases", bootstrap: null, configs: {}, dirtyTabs: new Set(),
    aliasFilterType: "characters", aliasSearch: "", aliasOnlyMissing: false,
    stageBrush: "supply_stages", selectedRuleIdx: 0,
  };
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const splitList = (v) => String(v).split(/[,，]/).map((s) => s.trim()).filter(Boolean);
  const num = (v, d) => (v === null || v === undefined || String(v).trim() === "" || Number.isNaN(Number(v)) ? d : Number(v));
  function toast(msg, type = "success") {
    const el = document.createElement("div");
    el.className = `toast toast-${type}`;
    el.textContent = msg;
    $("toast-container").appendChild(el);
    setTimeout(() => el.remove(), 3200);
  }
  /** 重渲染前保存滚动位置 / 表格滚动 / 焦点与光标，避免输入时视图跳动 */
  function preserveScroll(renderFn) {
    const winX = window.scrollX, winY = window.scrollY;
    const wraps = Array.from(document.querySelectorAll(".table-wrap")).map((el) => ({ top: el.scrollTop, left: el.scrollLeft }));
    const activeEl = document.activeElement;
    const activeId = activeEl && activeEl.id ? activeEl.id : null;
    const selStart = activeEl && typeof activeEl.selectionStart === "number" ? activeEl.selectionStart : null;
    const selEnd = activeEl && typeof activeEl.selectionEnd === "number" ? activeEl.selectionEnd : null;
    renderFn();
    const restore = () => {
      const newWraps = document.querySelectorAll(".table-wrap");
      wraps.forEach((pos, idx) => { if (newWraps[idx]) { newWraps[idx].scrollTop = pos.top; newWraps[idx].scrollLeft = pos.left; } });
      window.scrollTo(winX, winY);
    };
    restore();
    requestAnimationFrame(restore);
    if (activeId) {
      const nextEl = document.getElementById(activeId);
      if (nextEl && typeof nextEl.focus === "function") {
        nextEl.focus({ preventScroll: true });
        if (selStart !== null && typeof nextEl.setSelectionRange === "function") { try { nextEl.setSelectionRange(selStart, selEnd); } catch (_) {} }
      }
    }
  }
  /** 搜索框：输入后重渲染并恢复光标位置（光环 / 茶歇两页共用） */
  function bindSearch(id, getter, setter, rerender) {
    const el = $(id);
    if (!el) return;
    el.oninput = (e) => {
      const pos = e.target.selectionStart;
      setter(e.target.value);
      rerender();
      const next = $(id);
      if (next) { next.focus(); try { next.setSelectionRange(pos, pos); } catch (_) {} }
    };
  }
  function markDirty(tab = State.tab) { State.dirtyTabs.add(tab); updateDirtyIndicator(); }
  function clearDirty(tab = State.tab) { State.dirtyTabs.delete(tab); updateDirtyIndicator(); }
  function updateDirtyIndicator() {
    $("dirty-pill").classList.toggle("hidden", !State.dirtyTabs.has(State.tab));
    document.querySelectorAll(".nav-item[data-tab]").forEach((btn) => {
      btn.classList.toggle("is-dirty", State.dirtyTabs.has(btn.dataset.tab));
    });
  }
  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok || !data.success) throw new Error(data.error || `请求失败 (${res.status})`);
    return data;
  }
  async function apiPost(url, payload) {
    const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await res.json();
    if (!res.ok || !data.success) throw new Error(data.error || `保存失败 (${res.status})`);
    return data;
  }
  function fillDatalists() {
    const b = State.bootstrap;
    if (!b) return;
    const setList = (id, items) => { const el = $(id); if (el) el.innerHTML = items.map((x) => `<option value="${esc(x)}"></option>`).join(""); };
    setList("dl-characters", (b.characters || []).map((c) => c.name));
    setList("dl-bonds", (b.bonds || []).map((x) => x.name));
    setList("dl-equipment", (b.equipment || []).map((e) => e.name));
    setList("dl-environments", b.environment_titles || []);
    setList("dl-strategies", b.strategy_titles || []);
  }
  function updateBadges() {
    const c = (State.bootstrap && State.bootstrap.counts) || {};
    const map = {
      aliases: c.aliases ?? 0, partners: c.partners ?? 0, stages: c.stages ?? 0, halos: c.halos ?? 0,
      tea_break: c.tea_break ?? 0, special_multi: (c.special_multi ?? 0) + (c.dreamweave ?? 0), overrides: c.overrides ?? 0, account_profile: c.account_profile ?? 0,
    };
    Object.entries(map).forEach(([k, v]) => { const el = $(`badge-${k}`); if (el) el.textContent = String(v); });
  }
  async function loadBootstrap() {
    State.bootstrap = await apiGet("/api/studio/bootstrap");
    fillDatalists();
    updateBadges();
  }
  async function ensureConfigLoaded(tab, force = false) {
    if (tab === "weights_hub") return;
    if (tab === "special_multi") {
      if (force || !State.configs.special_multi) State.configs.special_multi = (await apiGet("/api/studio/config/special_multi")).data;
      if (force || !State.configs.dreamweave) State.configs.dreamweave = (await apiGet("/api/studio/config/dreamweave")).data;
      return;
    }
    if (force || !State.configs[tab]) State.configs[tab] = (await apiGet(`/api/studio/config/${tab}`)).data;
  }
  async function switchTab(tab) {
    if (State.dirtyTabs.has(State.tab) && tab !== State.tab) {
      if (!confirm("当前页面有未保存的修改，确定先切换吗？（修改会暂留在内存，刷新页面才会丢失）")) return;
    }
    State.tab = tab;
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    const [title, desc, savable] = TAB_META[tab];
    $("page-title").textContent = title;
    $("page-desc").textContent = desc;
    $("btn-save").classList.toggle("hidden", !savable);
    updateDirtyIndicator();
    $("content-area").innerHTML = `<div class="loading-box">正在加载数据...</div>`;
    try { await ensureConfigLoaded(tab); renderCurrentTab(); }
    catch (err) { $("content-area").innerHTML = `<div class="card">加载失败：${esc(err.message)}</div>`; toast(err.message, "error"); }
  }
  async function saveCurrentTab() {
    const tab = State.tab;
    if (!TAB_META[tab][2]) return;
    try {
      if (tab === "special_multi") {
        await apiPost("/api/studio/config/special_multi", State.configs.special_multi);
        await apiPost("/api/studio/config/dreamweave", State.configs.dreamweave);
      } else {
        await apiPost(`/api/studio/config/${tab}`, State.configs[tab]);
      }
      clearDirty(tab);
      await loadBootstrap();
      toast("已安全保存到本地配置文件并同步缓存", "success");
      renderCurrentTab();
    } catch (err) { toast(err.message, "error"); }
  }
  // ===================== 1. 模板库别名映射 =====================
  function getReverseAliasMap() {
    const rev = {};
    Object.entries((State.configs.aliases && State.configs.aliases.alias_to_canonical) || {}).forEach(([alias, canonical]) => {
      (rev[canonical] = rev[canonical] || []).push(alias);
    });
    Object.values(rev).forEach((arr) => arr.sort());
    return rev;
  }
  function addAliasForTarget(canonical, rawAlias) {
    const alias = String(rawAlias || "").trim();
    if (!alias) return;
    const flat = State.configs.aliases.alias_to_canonical;
    const lower = alias.toLowerCase();
    for (const [k, v] of Object.entries(flat)) {
      if (k.toLowerCase() === lower && v !== canonical) { toast(`别名冲突：「${alias}」已被「${v}」占用`, "error"); return; }
    }
    flat[alias] = canonical;
    markDirty("aliases");
    preserveScroll(renderAliasesTab);
  }
  function removeAliasKey(alias) { delete State.configs.aliases.alias_to_canonical[alias]; markDirty("aliases"); preserveScroll(renderAliasesTab); }
  function renderAliasesTab() {
    const b = State.bootstrap;
    const flat = State.configs.aliases.alias_to_canonical || {};
    const rev = getReverseAliasMap();
    const gallery = b.gallery_files || { characters: [], characters_low: [], items: [] };
    const gallerySet = new Set([...(gallery.characters || []), ...(gallery.characters_low || []), ...(gallery.items || [])].map((s) => s.replace(/(_v\d+|_\d+)$/i, "").toLowerCase()));
    const charNames = new Set((b.characters || []).map((c) => c.name));
    const eqNames = new Set((b.equipment || []).map((e) => e.name));
    let rows;
    if (State.aliasFilterType === "characters") rows = (b.characters || []).map((c) => ({ name: c.name, meta: `${c.cost}费 · ${c.position || "-"}`, aliases: rev[c.name] || [] }));
    else if (State.aliasFilterType === "equipment") rows = (b.equipment || []).map((e) => ({ name: e.name, meta: e.category || "装备", aliases: rev[e.name] || [] }));
    else {
      const specials = new Set(["空", "金币"]);
      Object.values(flat).forEach((cn) => { if (!charNames.has(cn) && !eqNames.has(cn)) specials.add(cn); });
      rows = Array.from(specials).sort().map((cn) => ({ name: cn, meta: "系统/特殊标记", aliases: rev[cn] || [] }));
    }
    const q = State.aliasSearch.trim().toLowerCase();
    const filtered = rows.filter((r) => {
      if (State.aliasOnlyMissing && r.aliases.length > 0) return false;
      if (!q) return true;
      return r.name.toLowerCase().includes(q) || r.aliases.some((x) => x.toLowerCase().includes(q));
    });
    const charCovered = (b.characters || []).filter((c) => (rev[c.name] || []).length > 0).length;
    const eqCovered = (b.equipment || []).filter((e) => (rev[e.name] || []).length > 0).length;
    const seg = (t, label, n) => `<button class="seg-btn ${State.aliasFilterType === t ? "active" : ""}" data-atype="${t}">${label}${n !== "" && n !== null && n !== undefined ? ` (${n})` : ""}</button>`;
    $("content-area").innerHTML = `
      <div class="card"><div class="card-header"><div><div class="card-title">模板文件名映射总览</div>
            <div class="card-sub">落盘格式严格为 <code>{"英文/拼音文件名": "标准中文名"}</code>，保存时自动同步到 <code>data/character_alias.json</code> 与图库目录。
              当前覆盖：角色 <b>${charCovered}/${(b.characters || []).length}</b> · 装备 <b>${eqCovered}/${(b.equipment || []).length}</b> · 总映射 <b>${Object.keys(flat).length}</b> 条。</div>
          </div><div class="chips"><span class="chip">图库商店图: ${(gallery.characters || []).length}</span><span class="chip">图库场上图: ${(gallery.characters_low || []).length}</span><span class="chip">图库装备图: ${(gallery.items || []).length}</span></div></div><div class="toolbar">
          <div class="seg-tabs">${seg("characters", "角色", (b.characters || []).length)}${seg("equipment", "装备", (b.equipment || []).length)}${seg("special", "特殊标记 (空槽等)", "")}</div><input type="text" id="inp-alias-search" placeholder="搜索中文名或英文别名..." value="${esc(State.aliasSearch)}" style="min-width:220px;">
          <label style="display:inline-flex;align-items:center;gap:6px;font-size:13px;color:var(--text-muted);cursor:pointer;"><input type="checkbox" id="chk-alias-missing" ${State.aliasOnlyMissing ? "checked" : ""}> 仅看未配置别名的项</label>
          <button class="btn btn-sm" id="btn-add-special-target" style="margin-left:auto;">+ 新增自定义映射</button></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th style="width:180px;">标准名称（来自数据库）</th><th style="width:130px;">分类/费用</th><th>已绑定模板别名（绿色表示图库已有对应文件名）</th><th style="width:230px;">快速添加英文/拼音别名</th></tr></thead><tbody>
            ${filtered.map((r) => `
              <tr><td><b>${esc(r.name)}</b></td><td style="color:var(--text-muted);">${esc(r.meta)}</td><td><div class="chips">${r.aliases.length === 0
                  ? `<span style="color:var(--text-dim);font-size:12px;">尚未配置</span>`
                  : r.aliases.map((x) => { const hit = gallerySet.has(x.toLowerCase()); return `<span class="chip ${hit ? "chip-ok" : ""}" title="${hit ? "图库中已检测到匹配前缀的图片" : "图库中暂未检测到该前缀图片"}">${esc(x)}<button class="chip-x" data-del-alias="${esc(x)}">×</button></span>`; }).join("")}</div></td>
                <td><div style="display:flex;gap:6px;"><input type="text" class="inp-new-alias" data-target="${esc(r.name)}" placeholder="如 dht 或 fgp" style="width:140px;"><button class="btn btn-sm btn-add-alias" data-target="${esc(r.name)}">添加</button></div></td></tr>`).join("")}
          </tbody></table></div></div>`;
    document.querySelectorAll("[data-atype]").forEach((btn) => { btn.onclick = () => { State.aliasFilterType = btn.dataset.atype; renderAliasesTab(); }; });
    $("inp-alias-search").oninput = (e) => { State.aliasSearch = e.target.value; preserveScroll(renderAliasesTab); };
    $("chk-alias-missing").onchange = (e) => { State.aliasOnlyMissing = e.target.checked; preserveScroll(renderAliasesTab); };
    document.querySelectorAll("[data-del-alias]").forEach((btn) => { btn.onclick = () => removeAliasKey(btn.dataset.delAlias); });
    document.querySelectorAll(".btn-add-alias").forEach((btn) => { btn.onclick = () => addAliasForTarget(btn.dataset.target, btn.parentElement.querySelector(".inp-new-alias").value); });
    document.querySelectorAll(".inp-new-alias").forEach((inp) => { inp.onkeydown = (e) => { if (e.key === "Enter") addAliasForTarget(inp.dataset.target, inp.value); }; });
    $("btn-add-special-target").onclick = () => {
      const alias = prompt("输入英文/拼音模板别名（如 empty6）：");
      if (!alias || !alias.trim()) return;
      const canonical = prompt("输入对应的标准名称（如 空 / 金币 / 角色名）：");
      if (!canonical || !canonical.trim()) return;
      addAliasForTarget(canonical.trim(), alias.trim());
    };
  }
  // ===================== 2. 奇遇伙伴与高费留牌 =====================
  function renderPartnersTab() {
    const cfg = State.configs.partners;
    const byVid = cfg.partner_variants.by_variant_id || {};
    const hcsr = cfg.high_cost_support_roles || [];
    $("content-area").innerHTML = `
      <div class="card"><div class="card-header"><div><div class="card-title">奇遇伙伴变体表</div><div class="card-sub">用于开局或奇遇伙伴栏 OCR 识别具体变体，并触发对应的行为覆盖规则。</div></div><button class="btn btn-sm btn-primary" id="btn-add-partner">+ 新增伙伴变体</button></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th style="width:130px;">变体编号</th><th style="width:120px;">伙伴名称 <span style="color:var(--danger);">*</span></th><th style="width:120px;">展示标签</th><th>效果识别关键词（逗号分隔）</th><th style="width:110px;">策略倾向</th><th style="width:70px;">操作</th></tr></thead><tbody>${Object.keys(byVid).length === 0
            ? `<tr><td colspan="6" style="text-align:center;color:var(--text-dim);padding:24px;">暂无奇遇伙伴变体，点击右上角新增</td></tr>`
            : Object.entries(byVid).map(([vid, item]) => `
              <tr><td><code>${esc(vid)}</code></td>
                <td><input type="text" class="${!String(item.partner_name || "").trim() ? "input-required-empty" : ""}" placeholder="必填：伙伴名称" data-pv-vid="${esc(vid)}" data-pv-field="partner_name" value="${esc(item.partner_name)}" style="width:100%;"></td><td><input type="text" data-pv-vid="${esc(vid)}" data-pv-field="display_label" value="${esc(item.display_label)}" style="width:100%;"></td>
                <td><input type="text" data-pv-vid="${esc(vid)}" data-pv-field="effect_keywords" value="${esc((item.effect_keywords || []).join(", "))}" style="width:100%;" placeholder="如：绯绯狐, 利息上限, 60"></td>
                <td><select data-pv-vid="${esc(vid)}" data-pv-field="decision_profile" style="width:100%;">${["economy", "reroll", "combat", "equipment", "balanced"].map((opt) => `<option value="${opt}" ${item.decision_profile === opt ? "selected" : ""}>${opt}</option>`).join("")}</select></td>
                <td><button class="btn btn-sm btn-danger" data-del-pv="${esc(vid)}">删除</button></td></tr>`).join("")}
          </tbody></table></div></div><div class="card">
        <div class="card-header"><div><div class="card-title">赛季默认高费辅助留牌名单（season_rules.yaml）</div><div class="card-sub">同步写入 <code>data/season_rules.yaml</code> 作为赛季默认规则（保留其他羁绊特殊联动配置）；若桌面端「策略」页已设置个人留牌偏好，个人偏好将覆盖此处默认名单。</div></div></div>
        <div class="chips" style="margin-bottom:12px;">${hcsr.length === 0 ? `<span style="color:var(--text-dim);font-size:12px;">暂未配置</span>` : hcsr.map((r, i) => `<span class="chip">${esc(r)}<button class="chip-x" data-del-hcsr="${i}">×</button></span>`).join("")}</div>
        <div style="display:flex;gap:8px;"><input type="text" id="inp-add-hcsr" list="dl-characters" placeholder="选择或输入角色名..." style="width:220px;"><button class="btn btn-sm" id="btn-add-hcsr">添加留牌角色</button></div></div>`;
    $("btn-add-partner").onclick = () => {
      const vid = prompt("输入唯一变体编号（英文/下划线，例如 feifeihu_1）：");
      if (!vid || !vid.trim()) return;
      const key = vid.trim();
      if (byVid[key]) { toast("该变体编号已存在", "warn"); return; }
      byVid[key] = { partner_name: "", display_label: key, effect_keywords: [], decision_profile: "economy", notes: "" };
      markDirty("partners");
      renderPartnersTab();
    };
    document.querySelectorAll("[data-pv-vid]").forEach((el) => {
      const syncPv = () => {
        const vid = el.dataset.pvVid, field = el.dataset.pvField;
        byVid[vid][field] = field === "effect_keywords" ? splitList(el.value) : el.value.trim();
        if (field === "partner_name") el.classList.toggle("input-required-empty", !el.value.trim());
        markDirty("partners");
      };
      el.onchange = syncPv;
      if (el.dataset.pvField === "partner_name") el.oninput = syncPv;
    });
    document.querySelectorAll("[data-del-pv]").forEach((btn) => { btn.onclick = () => { delete byVid[btn.dataset.delPv]; markDirty("partners"); renderPartnersTab(); }; });
    document.querySelectorAll("[data-del-hcsr]").forEach((btn) => { btn.onclick = () => { hcsr.splice(Number(btn.dataset.delHcsr), 1); markDirty("partners"); renderPartnersTab(); }; });
    $("btn-add-hcsr").onclick = () => {
      const v = $("inp-add-hcsr").value.trim();
      if (!v || hcsr.includes(v)) return;
      hcsr.push(v); markDirty("partners"); renderPartnersTab();
    };
  }
  // ===================== 3. 阶段节点调度（可视化网格点选） =====================
  function renderStagesTab() {
    const cfg = State.configs.stages;
    const sets = { supply_stages: new Set(cfg.supply_stages || []), boss_stages: new Set(cfg.boss_stages || []), encounter_stages: new Set(cfg.encounter_stages || []) };
    const blocks = [];
    for (let s = 1; s <= 3; s++) {
      const nodeCount = s === 1 ? 9 : 7;
      const cells = [];
      for (let r = 1; r <= nodeCount; r++) {
        const code = `${s}-${r}`;
        cells.push(`<div class="stage-cell" data-stage="${code}"><div class="st-code">${code}</div><div class="st-tags">`
          + `${sets.supply_stages.has(code) ? `<span class="st-tag st-supply">补给</span>` : ""}`
          + `${sets.boss_stages.has(code) ? `<span class="st-tag st-boss">首领</span>` : ""}`
          + `${sets.encounter_stages.has(code) ? `<span class="st-tag st-encounter">遭遇</span>` : ""}</div></div>`);
      }
      blocks.push(`<div style="margin-bottom:14px;"><div style="font-size:12px;color:var(--text-muted);margin-bottom:6px;font-weight:600;">第 ${s} 位面（${s}-1 ~ ${s}-${nodeCount}，共 ${nodeCount} 个节点）</div><div class="stage-grid" style="grid-template-columns:repeat(${nodeCount}, minmax(0, 1fr));">${cells.join("")}</div></div>`);
    }
    const brush = (key, label) => `<button class="seg-btn ${State.stageBrush === key ? "active" : ""}" data-brush="${key}">${label}</button>`;
    $("content-area").innerHTML = `
      <div class="card"><div class="card-header"><div><div class="card-title">回合节点画笔</div><div class="card-sub">先选定要标记的节点类型，再直接点击下方对应回合格子即可开关。</div></div><div class="seg-tabs">${brush("supply_stages", "补给节点")}${brush("boss_stages", "首领节点")}${brush("encounter_stages", "遭遇节点")}</div></div>
        ${blocks.join("")}
      </div>`;
    document.querySelectorAll("[data-brush]").forEach((btn) => { btn.onclick = () => { State.stageBrush = btn.dataset.brush; renderStagesTab(); }; });
    document.querySelectorAll(".stage-cell").forEach((cell) => {
      cell.onclick = () => {
        const code = cell.dataset.stage;
        const arr = cfg[State.stageBrush] || [];
        const idx = arr.indexOf(code);
        if (idx >= 0) arr.splice(idx, 1); else arr.push(code);
        cfg[State.stageBrush] = arr;
        markDirty("stages");
        preserveScroll(renderStagesTab);
      };
    });
  }
  // ===================== 4. 主角光环权重 =====================
  let haloSearchQuery = "";
  function renderHalosTab() {
    const cfg = State.configs.halos;
    const byTitle = cfg.by_title || {};
    const q = haloSearchQuery.trim().toLowerCase();
    const entries = Object.entries(byTitle).filter(([title, item]) => !q || title.toLowerCase().includes(q) || String(item.description || "").toLowerCase().includes(q)
      || String(item.notes || "").toLowerCase().includes(q) || (item.suitable_roles || []).join(",").toLowerCase().includes(q) || (item.suitable_bonds || []).join(",").toLowerCase().includes(q));
    $("content-area").innerHTML = `
      <div class="card"><div class="card-header"><div><div class="card-title">主角光环评分库</div><div class="card-sub">最高光环分达到满意阈值时直接选取，低于阈值时优先考虑刷新。</div></div>
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;"><input type="text" id="inp-halo-search" placeholder="搜索光环名、效果描述或适配..." value="${esc(haloSearchQuery)}" style="width:220px;">
            <label style="font-size:12px;color:var(--text-muted);">停止刷新阈值</label><input type="number" id="inp-halo-sat" min="0" max="100" step="1" value="${esc(cfg.default_satisfactory_weight)}" style="width:78px;"><button class="btn btn-sm btn-primary" id="btn-add-halo">+ 新增光环</button>
          </div></div><div class="table-wrap"><table class="data-table">
          <thead><tr><th style="width:130px;">光环标题</th><th style="min-width:260px;">效果描述</th><th style="width:76px;">梯度</th><th style="width:86px;">权重(0-100)</th><th style="width:160px;">适配角色（逗号分隔）</th><th style="width:150px;">适配羁绊（逗号分隔）</th><th style="width:66px;">操作</th></tr></thead><tbody>${entries.length === 0
            ? `<tr><td colspan="7" style="text-align:center;color:var(--text-dim);padding:24px;">暂无匹配的主角光环条目</td></tr>`
            : entries.map(([title, item]) => `
              <tr><td><b>${esc(title)}</b>${item.notes ? `<div style="font-size:11px;color:var(--text-muted);margin-top:2px;">${esc(item.notes)}</div>` : ""}</td>
                <td><textarea rows="2" data-halo="${esc(title)}" data-hfield="description" placeholder="光环效果描述" style="width:100%;min-height:46px;resize:vertical;line-height:1.45;font-size:12px;">${esc(item.description || "")}</textarea></td>
                <td><select data-halo="${esc(title)}" data-hfield="tier">${["T0", "T1", "T2", "T3"].map((t) => `<option value="${t}" ${item.tier === t ? "selected" : ""}>${t}</option>`).join("")}</select></td>
                <td><input type="number" min="0" max="100" step="1" data-halo="${esc(title)}" data-hfield="weight" value="${esc(item.weight)}" style="width:74px;"></td>
                <td><input type="text" list="dl-characters" data-halo="${esc(title)}" data-hfield="suitable_roles" value="${esc((item.suitable_roles || []).join(", "))}" style="width:100%;"></td>
                <td><input type="text" list="dl-bonds" data-halo="${esc(title)}" data-hfield="suitable_bonds" value="${esc((item.suitable_bonds || []).join(", "))}" style="width:100%;"></td><td><button class="btn btn-sm btn-danger" data-del-halo="${esc(title)}">删除</button></td></tr>`).join("")}</tbody>
        </table></div></div>`;
    bindSearch("inp-halo-search", () => haloSearchQuery, (v) => { haloSearchQuery = v; }, renderHalosTab);
    $("inp-halo-sat").onchange = (e) => { cfg.default_satisfactory_weight = num(e.target.value, 80); markDirty("halos"); };
    $("btn-add-halo").onclick = () => {
      const title = prompt("输入主角光环完整名称：");
      if (!title || !title.trim()) return;
      const k = title.trim();
      if (byTitle[k]) { toast("该光环已存在", "warn"); return; }
      byTitle[k] = { halo_id: `halo_${Object.keys(byTitle).length + 1}`, tier: "T1", weight: 82, suitable_roles: [], suitable_bonds: [], description: "", notes: "" };
      markDirty("halos"); renderHalosTab();
    };
    document.querySelectorAll("[data-halo]").forEach((el) => {
      el.onchange = () => {
        const k = el.dataset.halo, f = el.dataset.hfield;
        if (f === "weight") byTitle[k][f] = num(el.value, 0);
        else if (f === "suitable_roles" || f === "suitable_bonds") byTitle[k][f] = splitList(el.value);
        else byTitle[k][f] = el.value;
        markDirty("halos");
      };
    });
    document.querySelectorAll("[data-del-halo]").forEach((btn) => { btn.onclick = () => { delete byTitle[btn.dataset.delHalo]; markDirty("halos"); renderHalosTab(); }; });
  }
  // ===================== 5. 幕间茶歇选项权重 =====================
  let teaBreakSearch = "";
  const TB_STATE_KEYS = ["low_hp_threshold", "low_hp_bonus", "high_gold_threshold", "high_gold_bonus", "preferred_bond_bonus"];
  function renderTeaBreakTab() {
    const cfg = State.configs.tea_break || {};
    const byOpt = cfg.by_option || {};
    cfg.by_option = byOpt;
    const q = teaBreakSearch.trim().toLowerCase();
    const entries = Object.entries(byOpt).filter(([title, item]) => !q || title.toLowerCase().includes(q) || String(item.partner || "").toLowerCase().includes(q)
      || String(item.description || "").toLowerCase().includes(q) || String(item.notes || "").toLowerCase().includes(q) || (item.aliases || []).join(",").toLowerCase().includes(q));
    const g = (label, id, attrs, val) => `<label style="font-size:12px;color:var(--text-muted);">${label}</label><input id="${id}" ${attrs} value="${esc(val)}" style="width:76px;">`;
    $("content-area").innerHTML = `
      <div class="card"><div class="card-header"><div><div class="card-title">幕间茶歇全局行为参数</div><div class="card-sub">推进阶段点击右下角「点击空白处继续」，选项阶段选中后再点击选项框右侧确定。以 TODO_ 开头的示例条目运行时自动跳过。</div></div></div><div class="toolbar">
          ${g("返回基准分", "tb-ret-w", 'type="number" step="1"', cfg.return_base_weight ?? 10)}
          ${g("未录入增益默认分", "tb-def-w", 'type="number" step="1"', cfg.default_option_weight ?? 50)}
          ${g("框内右侧确认比例", "tb-x-ratio", 'type="number" min="0.55" max="0.96" step="0.01"', cfg.confirm_x_ratio ?? 0.85)}
          <label style="font-size:12px;color:var(--text-muted);">无按钮兜底帧数</label><input type="number" id="tb-zero-fb" min="1" max="15" step="1" value="${esc(cfg.zero_btn_fallback_frames ?? 3)}" style="width:68px;"></div></div><div class="card">
        <div class="card-header"><div><div class="card-title">幕间茶歇增益选项规则库</div><div class="card-sub">实机遇到新选项时可直接新增：支持别名匹配、按位面（1-/2-/3-）打分，以及低血/高金/低金/羁绊动态加减分。</div></div>
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;"><input type="text" id="inp-tb-search" placeholder="搜索选项名、伙伴或描述..." value="${esc(teaBreakSearch)}" style="width:210px;"><button class="btn btn-sm btn-primary" id="btn-add-tb">+ 新增茶歇选项</button></div></div>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th style="width:140px;">选项关键字/标题</th><th style="width:90px;">限定伙伴</th><th style="width:78px;">基础分</th><th style="width:185px;">位面权重 (1- / 2- / 3-)</th><th style="min-width:230px;">对局状态动态调权 (低血 / 高金 / 低金 / 羁绊)</th><th style="min-width:170px;">别名 & 效果备注</th><th style="width:64px;">操作</th></tr></thead>
          <tbody>${entries.length === 0
            ? `<tr><td colspan="7" style="text-align:center;color:var(--text-dim);padding:24px;">暂无匹配的幕间茶歇选项</td></tr>`
            : entries.map(([title, item]) => {
                const sw = item.stage_weights || {}, sr = item.state_rules || {};
                const tb = `data-tb="${esc(title)}"`;
                const swIn = (pk, label) => `<input type="number" step="1" title="${label} (${pk})" placeholder="${pk}" ${tb} data-tbf="sw_${pk[0]}" value="${esc(sw[pk] ?? "")}" style="width:56px;">`;
                const srIn = (f, val, w) => `<input type="number" ${tb} data-tbf="${f}" value="${esc(val)}" style="width:${w}px;padding:3px 5px;">`;
                return `<tr><td><b>${esc(title)}</b>${title.startsWith("TODO_") ? `<div style="font-size:11px;color:var(--warning);margin-top:2px;">占位示例（运行时跳过）</div>` : ""}</td><td><input type="text" ${tb} data-tbf="partner" placeholder="不限" value="${esc(item.partner || "")}" style="width:100%;"></td>
                  <td><input type="number" step="1" ${tb} data-tbf="weight" value="${esc(item.weight ?? 60)}" style="width:72px;"></td><td><div style="display:flex;gap:4px;">${swIn("1-", "一位面")}${swIn("2-", "二位面")}${swIn("3-", "三位面")}</div></td><td><div style="display:flex;flex-direction:column;gap:4px;">
                    <div style="display:flex;gap:4px;align-items:center;font-size:11px;flex-wrap:wrap;"><span>血≤</span>${srIn("low_hp_threshold", sr.low_hp_threshold ?? 50, 48)}<span>加</span>${srIn("low_hp_bonus", sr.low_hp_bonus ?? 0, 52)}<span>金≥</span>${srIn("high_gold_threshold", sr.high_gold_threshold ?? 40, 48)}<span>加</span>${srIn("high_gold_bonus", sr.high_gold_bonus ?? 0, 52)}</div>
                    <div style="display:flex;gap:4px;align-items:center;font-size:11px;flex-wrap:wrap;"><span>金≤</span>${srIn("low_gold_threshold", sr.low_gold_threshold ?? 15, 48)}<span>加</span>${srIn("low_gold_bonus", sr.low_gold_bonus ?? 0, 52)}<input type="text" list="dl-bonds" placeholder="偏好羁绊（逗号分隔）" ${tb} data-tbf="preferred_bonds" value="${esc((sr.preferred_bonds || []).join(", "))}" style="flex:1;min-width:110px;padding:3px 6px;"><span>加</span>${srIn("preferred_bond_bonus", sr.preferred_bond_bonus ?? 15, 52)}</div>
                  </div></td><td><div style="display:flex;flex-direction:column;gap:4px;"><input type="text" placeholder="OCR别名（逗号分隔）" ${tb} data-tbf="aliases" value="${esc((item.aliases || []).join(", "))}" style="width:100%;padding:4px 6px;font-size:12px;">
                    <input type="text" placeholder="效果描述 / 备注" ${tb} data-tbf="description" value="${esc(item.description || item.notes || "")}" style="width:100%;padding:4px 6px;font-size:12px;"></div></td><td><button class="btn btn-sm btn-danger" data-del-tb="${esc(title)}">删除</button></td></tr>`;
              }).join("")}
          </tbody></table></div></div>`;
    const bindNum = (id, field, dflt) => { $(id).onchange = (e) => { cfg[field] = num(e.target.value, dflt); markDirty("tea_break"); }; };
    bindNum("tb-ret-w", "return_base_weight", 10);
    bindNum("tb-def-w", "default_option_weight", 50);
    bindNum("tb-x-ratio", "confirm_x_ratio", 0.85);
    bindNum("tb-zero-fb", "zero_btn_fallback_frames", 3);
    bindSearch("inp-tb-search", () => teaBreakSearch, (v) => { teaBreakSearch = v; }, renderTeaBreakTab);
    $("btn-add-tb").onclick = () => {
      const t = prompt("输入幕间茶歇选项名称或核心关键词：");
      if (!t || !t.trim()) return;
      const k = t.trim();
      if (byOpt[k]) { toast("该选项已存在", "warn"); return; }
      byOpt[k] = { weight: 75, aliases: [], partner: "", stage_weights: { "1-": 80, "2-": 75, "3-": 70 },
        state_rules: { low_hp_threshold: 50, low_hp_bonus: 0, high_gold_threshold: 40, high_gold_bonus: 0, low_gold_threshold: 15, low_gold_bonus: 0, preferred_bonds: [], preferred_bond_bonus: 15 },
        description: "", notes: "" };
      markDirty("tea_break"); renderTeaBreakTab();
    };
    document.querySelectorAll("[data-tb]").forEach((el) => {
      el.onchange = () => {
        const k = el.dataset.tb, f = el.dataset.tbf, it = byOpt[k];
        if (!it) return;
        it.stage_weights = it.stage_weights || {};
        it.state_rules = it.state_rules || {};
        if (f === "weight") it.weight = num(el.value, 0);
        else if (f === "partner") it.partner = el.value.trim();
        else if (f === "description") { it.description = el.value.trim(); it.notes = ""; }
        else if (f === "aliases") it.aliases = splitList(el.value);
        else if (f.startsWith("sw_")) {
          const pk = `${f.slice(-1)}-`;
          if (String(el.value).trim() === "") delete it.stage_weights[pk]; else it.stage_weights[pk] = Number(el.value);
        } else if (f === "preferred_bonds") it.state_rules.preferred_bonds = splitList(el.value);
        else it.state_rules[f] = num(el.value, 0);
        markDirty("tea_break");
      };
    });
    document.querySelectorAll("[data-del-tb]").forEach((btn) => { btn.onclick = () => { delete byOpt[btn.dataset.delTb]; markDirty("tea_break"); renderTeaBreakTab(); }; });
  }
  // ===================== 6. 特殊多选与织梦权重 =====================
  function renderSpecialMultiTab() {
    const sm = State.configs.special_multi;
    const dw = State.configs.dreamweave;
    const tsItems = sm.train_shop.by_title || {};
    const dwRoles = dw.by_role || {};
    $("content-area").innerHTML = `
      <div class="grid-2"><div class="card"><div class="card-header"><div><div class="card-title">列车商店商品表（模糊匹配 · 价格不定）</div><div class="card-sub">星穹列车相关词条运行时自动模糊匹配；参考价填 0 表示价格不定（自动按当前画面识别或按权重尝试购买）。</div></div><button class="btn btn-sm btn-primary" id="btn-add-ts">+ 新增商品</button></div>
          <div class="table-wrap" style="max-height:320px;"><table class="data-table"><thead><tr><th>商品名称</th><th style="width:92px;">参考价(0=不定)</th><th style="width:86px;">权重</th><th style="width:66px;">操作</th></tr></thead><tbody>${Object.keys(tsItems).length === 0
              ? `<tr><td colspan="4" style="text-align:center;color:var(--text-dim);padding:18px;">暂无商品</td></tr>`
              : Object.entries(tsItems).map(([t, it]) => `<tr><td><b>${esc(t)}</b></td><td><input type="number" data-ts="${esc(t)}" data-tsf="price" value="${esc(it.price)}" style="width:68px;"></td><td><input type="number" data-ts="${esc(t)}" data-tsf="weight" value="${esc(it.weight)}" style="width:74px;"></td>
                  <td><button class="btn btn-sm btn-danger" data-del-ts="${esc(t)}">删</button></td></tr>`).join("")}</tbody>
          </table></div><div class="form-field" style="margin-top:12px;"><label>直接退出的忽略面板关键词（逗号分隔）</label><input type="text" id="inp-ignored-kw" value="${esc((sm.ignored_panels.keywords || []).join(", "))}"></div></div><div class="card">
          <div class="card-header"><div><div class="card-title">梦境交织（织梦）单角色权重</div><div class="card-sub">系统会自动选出画面中权重最高的 2 位角色。</div></div><button class="btn btn-sm btn-primary" id="btn-add-dw">+ 添加角色</button></div><div class="table-wrap" style="max-height:320px;"><table class="data-table">
            <thead><tr><th>角色名</th><th style="width:92px;">权重</th><th>备注</th><th style="width:66px;">操作</th></tr></thead><tbody>${Object.entries(dwRoles).map(([rn, it]) => `<tr><td><b>${esc(rn)}</b></td>
                <td><input type="number" data-dw="${esc(rn)}" data-dwf="weight" value="${esc(it.weight)}" style="width:80px;"></td><td><input type="text" data-dw="${esc(rn)}" data-dwf="notes" value="${esc(it.notes || "")}" style="width:100%;"></td>
                <td><button class="btn btn-sm btn-danger" data-del-dw="${esc(rn)}">删</button></td></tr>`).join("")}</tbody></table></div></div>
      </div>`;
    $("btn-add-ts").onclick = () => {
      const t = prompt("输入列车商店商品名称：");
      if (!t || !t.trim()) return;
      const key = t.trim();
      if (tsItems[key]) { toast("该商品已存在", "warn"); return; }
      tsItems[key] = { price: 0, weight: 80, aliases: [], description: "", notes: "" };
      markDirty("special_multi"); preserveScroll(renderSpecialMultiTab);
    };
    document.querySelectorAll("[data-ts]").forEach((el) => { el.onchange = () => { tsItems[el.dataset.ts][el.dataset.tsf] = num(el.value, 0); markDirty("special_multi"); }; });
    document.querySelectorAll("[data-del-ts]").forEach((btn) => { btn.onclick = () => { delete tsItems[btn.dataset.delTs]; markDirty("special_multi"); renderSpecialMultiTab(); }; });
    $("inp-ignored-kw").onchange = (e) => { sm.ignored_panels.keywords = splitList(e.target.value); markDirty("special_multi"); };
    $("btn-add-dw").onclick = () => {
      const rn = prompt("输入织梦角色标准名：");
      if (!rn || !rn.trim()) return;
      const key = rn.trim();
      if (dwRoles[key]) { toast("该角色已存在", "warn"); return; }
      dwRoles[key] = { weight: 85, notes: "" };
      markDirty("special_multi"); renderSpecialMultiTab();
    };
    document.querySelectorAll("[data-dw]").forEach((el) => {
      el.onchange = () => { const rn = el.dataset.dw, f = el.dataset.dwf; dwRoles[rn][f] = f === "weight" ? num(el.value, 0) : el.value; markDirty("special_multi"); };
    });
    document.querySelectorAll("[data-del-dw]").forEach((btn) => { btn.onclick = () => { delete dwRoles[btn.dataset.delDw]; markDirty("special_multi"); renderSpecialMultiTab(); }; });
  }
  // ===================== 7. 特殊伙伴 / 环境替代规则 =====================

  const ACCOUNT_KEY_ROLES = [
    ["景元", "有奇缘星魂后成为强力低费一路到底主C"],
    ["丹恒·饮月", "仅绝对主C时吃奇缘星魂/高星魂质变"],
    ["流萤", "高星魂解锁击破羁绊，全试用下击破极弱"],
    ["瓦尔特", "有本体练度显著变强，可低费一路到底"],
    ["砂金·戏浪", "试用已有强度，高星魂强度爆炸"],
    ["姬子·启行", "试用仅作辅助挂件，高星魂可作主C"],
    ["千冶·刃", "高星魂可放前排当主C"],
    ["遐蝶", "高星魂主C强度显著提升"],
    ["银狼LV.999", "全试用远不如绯英，高星魂后质变"],
    ["飞霄", "具全局成长，高星魂显著质变"],
    ["昔涟", "顶级通用拐，高星魂更强"],
  ];

  function renderAccountProfileTab() {
    const cfg = State.configs.account_profile || { enabled: true, high_eidolon_threshold: 2, characters: {} };
    cfg.characters = cfg.characters || {};
    State.configs.account_profile = cfg;
    const entries = Object.entries(cfg.characters);
    const quickBtns = ACCOUNT_KEY_ROLES.map(([name, tip]) =>
      `<button class="btn btn-sm btn-ghost ap-quick-add" data-role="${esc(name)}" title="${esc(tip)}">+ ${esc(name)}</button>`
    ).join("");
    const rows = entries.length === 0
      ? `<tr><td colspan="7" style="text-align:center;color:var(--muted);padding:20px;">当前为默认「全试用」配置。点击上方快捷按钮或下方添加角色即可自定义星魂/奇缘星魂。</td></tr>`
      : entries.map(([name, st]) => `
        <tr data-ap-role="${esc(name)}">
          <td><strong>${esc(name)}</strong></td>
          <td><input type="checkbox" class="ap-owned" ${st.owned ? "checked" : ""}></td>
          <td><input type="number" class="ap-eidolon" min="0" max="6" value="${st.eidolon ?? 0}" style="width:64px;"></td>
          <td><input type="checkbox" class="ap-qiyuan" ${st.qiyuan_eidolon ? "checked" : ""}></td>
          <td><input type="checkbox" class="ap-sig" ${st.signature_lightcone ? "checked" : ""}></td>
          <td><input type="number" class="ap-inv" min="0.5" max="2.0" step="0.1" value="${st.investment_score ?? 1.0}" style="width:72px;"></td>
          <td><button class="btn btn-sm btn-danger ap-del">移除</button></td>
        </tr>`).join("");
    $("content-area").innerHTML = `
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">全局开关与高星魂阈值</div>
            <div class="card-sub">保存后模型推理与 Agent 模式同步读取此配置，无需重新训练模型。</div>
          </div>
          <label style="display:inline-flex;align-items:center;gap:8px;font-weight:600;">
            <input type="checkbox" id="ap-enabled" ${cfg.enabled !== false ? "checked" : ""}> 启用自定义账号配置
          </label>
        </div>
        <div class="grid-2" style="margin-top:8px;">
          <div class="form-field"><label>高星魂判定阈值（默认 2 魂）</label><input type="number" id="ap-thr" min="1" max="6" value="${cfg.high_eidolon_threshold ?? 2}"></div>
          <div class="form-field"><label>添加任意角色</label><div style="display:flex;gap:8px;"><input type="text" id="ap-new-role" list="dl-characters" placeholder="输入标准角色名"><button class="btn btn-primary btn-sm" id="ap-add-btn">添加</button></div></div>
        </div>
        <div style="margin-top:10px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
          <span style="font-size:12px;color:var(--muted);">S2 重点质变角色快捷添加：</span>${quickBtns}
        </div>
      </div>
      <div class="card" style="margin-top:14px;">
        <div class="card-header"><div class="card-title">已配置角色清单（${entries.length}）</div></div>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>角色名</th><th style="width:72px;">自有本体</th><th style="width:88px;">星魂(0-6)</th><th style="width:88px;">奇缘星魂</th><th style="width:72px;">专武</th><th style="width:92px;">练度评分</th><th style="width:76px;">操作</th></tr></thead>
          <tbody>${rows}</tbody>
        </table></div>
      </div>`;
    $("ap-enabled").onchange = (e) => { cfg.enabled = e.target.checked; markDirty("account_profile"); };
    $("ap-thr").onchange = (e) => { cfg.high_eidolon_threshold = Math.max(1, Math.min(6, parseInt(e.target.value || "2", 10) || 2)); markDirty("account_profile"); };
    const addRole = (rname) => {
      const clean = (rname || "").trim();
      if (!clean) return;
      if (!cfg.characters[clean]) {
        cfg.characters[clean] = { owned: true, eidolon: 2, qiyuan_eidolon: clean === "景元" || clean === "丹恒·饮月", signature_lightcone: false, investment_score: 1.2 };
        markDirty("account_profile");
        renderAccountProfileTab();
      }
    };
    $("ap-add-btn").onclick = () => addRole($("ap-new-role").value);
    document.querySelectorAll(".ap-quick-add").forEach((btn) => { btn.onclick = () => addRole(btn.dataset.role); });
    document.querySelectorAll("tr[data-ap-role]").forEach((tr) => {
      const rname = tr.dataset.apRole;
      const st = cfg.characters[rname];
      tr.querySelector(".ap-owned").onchange = (e) => { st.owned = e.target.checked; markDirty("account_profile"); };
      tr.querySelector(".ap-eidolon").onchange = (e) => { st.eidolon = Math.max(0, Math.min(6, parseInt(e.target.value || "0", 10) || 0)); markDirty("account_profile"); };
      tr.querySelector(".ap-qiyuan").onchange = (e) => { st.qiyuan_eidolon = e.target.checked; markDirty("account_profile"); };
      tr.querySelector(".ap-sig").onchange = (e) => { st.signature_lightcone = e.target.checked; markDirty("account_profile"); };
      tr.querySelector(".ap-inv").onchange = (e) => { st.investment_score = Math.max(0.5, Math.min(2.0, parseFloat(e.target.value || "1.0") || 1.0)); markDirty("account_profile"); };
      tr.querySelector(".ap-del").onclick = () => { delete cfg.characters[rname]; markDirty("account_profile"); renderAccountProfileTab(); };
    });
  }

  function renderOverridesTab() {
    const rules = State.configs.overrides.rules || [];
    if (State.selectedRuleIdx >= rules.length) State.selectedRuleIdx = Math.max(0, rules.length - 1);
    const cur = rules[State.selectedRuleIdx];
    if (cur) { cur.when = cur.when || {}; cur.overrides = cur.overrides || {}; }
    const listHtml = rules.length === 0
      ? `<div style="color:var(--text-dim);font-size:13px;padding:12px;">暂无规则，点击上方新增。</div>`
      : rules.map((r, i) => `<div class="rule-list-item ${i === State.selectedRuleIdx ? "active" : ""}" data-ridx="${i}">
            <div style="display:flex;justify-content:space-between;align-items:center;"><b>${esc(r.rule_id)}</b><span class="chip ${r.enabled !== false ? "chip-ok" : "chip-warn"}">${r.enabled !== false ? "启用" : "停用"}</span></div>
            <div style="font-size:12px;color:var(--text-muted);margin-top:4px;">优先级: ${r.priority ?? 10}</div></div>`).join("");
    const field = (label, id, val, list) => `<div class="form-field"><label>${label}</label><input type="text" ${list ? `list="${list}" ` : ""}id="${id}" value="${esc(val)}"></div>`;
    const detailHtml = !cur ? `<div class="card">请在左侧选择或新增一条替代规则。</div>` : `
      <div class="card"><div class="card-header"><div class="card-title">编辑规则：${esc(cur.rule_id)}</div>
          <div style="display:flex;gap:8px;align-items:center;"><label style="font-size:12px;display:inline-flex;align-items:center;gap:5px;"><input type="checkbox" id="ov-enabled" ${cur.enabled !== false ? "checked" : ""}> 启用</label>
            <button class="btn btn-sm btn-danger" id="btn-del-rule">删除此规则</button></div></div><div class="grid-3" style="margin-bottom:14px;">
          ${field("规则编号", "ov-rule-id", cur.rule_id)}
          <div class="form-field"><label>优先级（数字越小越先生效）</label><input type="number" id="ov-priority" value="${esc(cur.priority ?? 10)}"></div>
          ${field("生效阶段前缀（逗号分隔，如 1-, 2-1）", "ov-stages", ((cur.when && cur.when.stages) || []).join(", "))}
        </div><div class="grid-2" style="margin-bottom:14px;">
          ${field("匹配奇遇伙伴名（逗号分隔）", "ov-partners", ((cur.when && cur.when.partner_names) || []).join(", "))}
          ${field("匹配投资环境（逗号分隔）", "ov-envs", ((cur.when && cur.when.environments) || []).join(", "), "dl-environments")}
        </div><div class="grid-3" style="margin-bottom:14px;"><div class="form-field"><label>覆盖留钱底线（空=不覆盖）</label><input type="number" id="ov-gold-floor" value="${cur.overrides.gold_floor_override ?? ""}"></div>
          <div class="form-field"><label>覆盖利息上限（空=不覆盖）</label><input type="number" id="ov-interest-cap" value="${cur.overrides.interest_cap_override ?? ""}"></div>
          <div class="form-field"><label>覆盖目标人口等级（空=不覆盖）</label><input type="number" id="ov-target-lvl" value="${cur.overrides.target_level_override ?? ""}"></div></div><div class="grid-2">
          ${field("优先购买 / 保留角色（逗号分隔）", "ov-pref-roles", (cur.overrides.preferred_roles || []).join(", "), "dl-characters")}
          ${field("禁止购买角色（逗号分隔）", "ov-forbid-roles", (cur.overrides.forbidden_roles || []).join(", "), "dl-characters")}
        </div></div>`;
    $("content-area").innerHTML = `
      <div class="rule-layout"><div class="card"><div class="card-header"><div class="card-title">规则列表 (${rules.length})</div><button class="btn btn-sm btn-primary" id="btn-add-rule">+ 新增</button></div>${listHtml}</div><div>${detailHtml}</div></div>`;
    $("btn-add-rule").onclick = () => {
      let maxId = 0;
      rules.forEach((r) => {
        const m = /^rule_(\d+)$/i.exec(String((r && r.rule_id) || "").trim());
        if (m) maxId = Math.max(maxId, Number(m[1]));
      });
      let nextNum = maxId + 1;
      let newId = `rule_${nextNum}`;
      while (rules.some((r) => r && r.rule_id === newId)) { nextNum += 1; newId = `rule_${nextNum}`; }
      rules.push({ rule_id: newId, enabled: true, priority: 10 + rules.length * 10, when: { partner_names: [], environments: [], stages: [] }, overrides: { preferred_roles: [], forbidden_roles: [] } });
      State.selectedRuleIdx = rules.length - 1;
      markDirty("overrides"); renderOverridesTab();
    };
    document.querySelectorAll("[data-ridx]").forEach((el) => { el.onclick = () => { State.selectedRuleIdx = Number(el.dataset.ridx); renderOverridesTab(); }; });
    if (cur) {
      const optNum = (v) => (String(v).trim() === "" ? null : Number(v));
      $("ov-enabled").onchange = (e) => { cur.enabled = e.target.checked; markDirty("overrides"); renderOverridesTab(); };
      $("ov-rule-id").onchange = (e) => { cur.rule_id = e.target.value.trim() || cur.rule_id; markDirty("overrides"); renderOverridesTab(); };
      $("ov-priority").onchange = (e) => { cur.priority = num(e.target.value, 10); markDirty("overrides"); renderOverridesTab(); };
      $("ov-stages").onchange = (e) => { cur.when.stages = splitList(e.target.value); markDirty("overrides"); };
      $("ov-partners").onchange = (e) => { cur.when.partner_names = splitList(e.target.value); markDirty("overrides"); };
      $("ov-envs").onchange = (e) => { cur.when.environments = splitList(e.target.value); markDirty("overrides"); };
      $("ov-gold-floor").onchange = (e) => { cur.overrides.gold_floor_override = optNum(e.target.value); markDirty("overrides"); };
      $("ov-interest-cap").onchange = (e) => { cur.overrides.interest_cap_override = optNum(e.target.value); markDirty("overrides"); };
      $("ov-target-lvl").onchange = (e) => { cur.overrides.target_level_override = optNum(e.target.value); markDirty("overrides"); };
      $("ov-pref-roles").onchange = (e) => { cur.overrides.preferred_roles = splitList(e.target.value); markDirty("overrides"); };
      $("ov-forbid-roles").onchange = (e) => { cur.overrides.forbidden_roles = splitList(e.target.value); markDirty("overrides"); };
      $("btn-del-rule").onclick = () => { rules.splice(State.selectedRuleIdx, 1); markDirty("overrides"); renderOverridesTab(); };
    }
  }
  // ===================== 8. 已有权重工作台联动总览 =====================
  function renderWeightsHubTab() {
    const c = (State.bootstrap && State.bootstrap.counts) || {};
    const cards = [
      { title: "角色基础分与羁绊权重", stat: `${c.characters ?? 0} 角色 · ${c.bonds ?? 0} 羁绊`, desc: "调整角色抓取基础分、羁绊权重与候选主羁绊，实时写入 characters.json 与 bonds.json。", href: "/weights" },
      { title: "角色配装与装备权重", stat: `${c.equipment ?? 0} 装备 · ${c.equipment_weights ?? 0} 已设权`, desc: "定制各角色最优进阶装备及基础/进阶装备权重，实时写入 equipment.json 与 equipment_weights.json。", href: "/equipment" },
      { title: "投资策略 T 级与权重", stat: `${c.strategies ?? 0} 条策略`, desc: "投资策略梯度与打分权重已迁移至桌面端「策略」页（环境 / 策略两个分段），数据同源。", href: null },
      { title: "投资环境 T 级与权重", stat: `${c.environments ?? 0} 条环境`, desc: "开局投资环境梯度与选择优先级同样在桌面端「策略」页调整，数据同源。", href: null },
    ];
    $("content-area").innerHTML = `<div class="grid-2">${cards.map((it) => `
      <div class="hub-card"><div><div class="card-title">${esc(it.title)}</div><div class="hub-stat" style="margin:8px 0;">${esc(it.stat)}</div><div class="card-sub">${esc(it.desc)}</div></div>
        <div>${it.href ? `<a class="btn btn-primary" href="${it.href}" target="_blank">打开工作台</a>` : `<span class="chip">桌面端「策略」页内调整</span>`}</div></div>`).join("")}</div>`;
  }
  function renderCurrentTab() {
    preserveScroll(() => {
      if (State.tab === "aliases") renderAliasesTab();
      else if (State.tab === "partners") renderPartnersTab();
      else if (State.tab === "stages") renderStagesTab();
      else if (State.tab === "halos") renderHalosTab();
      else if (State.tab === "tea_break") renderTeaBreakTab();
      else if (State.tab === "special_multi") renderSpecialMultiTab();
      else if (State.tab === "overrides") renderOverridesTab();
      else if (State.tab === "account_profile") renderAccountProfileTab();
      else if (State.tab === "weights_hub") renderWeightsHubTab();
    });
  }
  async function init() {
    document.querySelectorAll(".nav-item").forEach((btn) => { btn.onclick = () => switchTab(btn.dataset.tab); });
    $("btn-save").onclick = saveCurrentTab;
    $("btn-reload").onclick = async () => {
      if (State.dirtyTabs.size > 0) {
        if (!confirm("当前有未保存的修改，刷新数据库将丢失这些修改，确定继续吗？")) return;
      }
      try {
        State.dirtyTabs.clear();
        State.configs = {};
        updateDirtyIndicator();
        await loadBootstrap();
        await ensureConfigLoaded(State.tab, true);
        renderCurrentTab();
        toast("已重新读取本地数据库最新内容", "success");
      } catch (err) { toast(err.message, "error"); }
    };
    const exportZipBtn = $("btn-export-zip");
    if (exportZipBtn) {
      exportZipBtn.addEventListener("click", (e) => {
        if (State.dirtyTabs.size > 0 && !confirm("当前有未保存的修改，导出的 ZIP 仅包含已保存到本地磁盘的配置。确定继续导出吗？")) {
          e.preventDefault();
        }
      });
    }
    window.addEventListener("beforeunload", (e) => {
      if (State.dirtyTabs.size > 0) { e.preventDefault(); e.returnValue = ""; }
    });
    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        saveCurrentTab();
      }
    });
    $("btn-toggle-theme").onclick = () => {
      const next = document.body.dataset.theme === "slate" ? "paper" : "slate";
      document.body.dataset.theme = next;
      $("btn-toggle-theme").textContent = next === "slate" ? "切换浅色主题" : "切换深色主题";
    };
    try {
      await loadBootstrap();
      await ensureConfigLoaded("aliases");
      renderCurrentTab();
    } catch (err) {
      $("content-area").innerHTML = `<div class="card">初始化失败：${esc(err.message)}</div>`;
      toast(err.message, "error");
    }
  }
  init();
})();
