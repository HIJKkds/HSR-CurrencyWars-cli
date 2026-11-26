// 货币战争 · 统一可视化交互打分面板（实时读写数据库）
(() => {
  const TIER_DEFAULT_SCORE = { T0: 95, T1: 80, T2: 65, T3: 45 };
  const $ = (id) => document.getElementById(id);

  const S = {
    tab: "characters",
    dirty: new Set(),
    data: {
      characters: [],
      bonds: [],
      equipment: [],
      equipment_weights: {},
      environments: { by_title: {} },
      strategies: { by_title: {} },
      halos: { default_satisfactory_weight: 80, by_title: {} },
    },
    filter: {
      q: "",
      cost: "all",
      bond: "all",
      category: "all",
      tier: "all",
      sort: "score_desc",
    },
  };

  function esc(v) {
    return String(v ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function toast(msg, type = "ok") {
    const el = document.createElement("div");
    el.className = `toast toast-${type}`;
    el.textContent = msg;
    $("toast-box").appendChild(el);
    setTimeout(() => el.remove(), 2800);
  }

  function preserveScroll(renderFn) {
    const winX = window.scrollX;
    const winY = window.scrollY;
    const activeEl = document.activeElement;
    const activeId = activeEl && activeEl.id ? activeEl.id : null;
    const selStart = activeEl && typeof activeEl.selectionStart === "number" ? activeEl.selectionStart : null;
    const selEnd = activeEl && typeof activeEl.selectionEnd === "number" ? activeEl.selectionEnd : null;

    renderFn();

    window.scrollTo(winX, winY);
    requestAnimationFrame(() => window.scrollTo(winX, winY));

    if (activeId) {
      const nextEl = document.getElementById(activeId);
      if (nextEl && typeof nextEl.focus === "function") {
        nextEl.focus({ preventScroll: true });
        if (selStart !== null && typeof nextEl.setSelectionRange === "function") {
          try { nextEl.setSelectionRange(selStart, selEnd); } catch (_) {}
        }
      }
    }
  }

  function markDirty(tab = S.tab) {
    S.dirty.add(tab);
    $("dirty-badge").classList.toggle("hidden", !S.dirty.has(S.tab));
  }

  function clearDirty(tab = S.tab) {
    S.dirty.delete(tab);
    $("dirty-badge").classList.toggle("hidden", !S.dirty.has(S.tab));
  }

  async function loadAll() {
    const res = await fetch("/api/scorer/all", { cache: "no-store" });
    const json = await res.json();
    if (!res.ok || !json.success) throw new Error(json.error || "读取数据库失败");
    S.data.characters = json.characters || [];
    S.data.bonds = json.bonds || [];
    S.data.equipment = json.equipment || [];
    S.data.equipment_weights = json.equipment_weights || {};
    S.data.environments = json.environments || { by_title: {} };
    S.data.strategies = json.strategies || { by_title: {} };
    S.data.halos = json.halos || { default_satisfactory_weight: 80, by_title: {} };

    // 将 equipment_weights 合并到 equipment 展示权重上
    S.data.equipment.forEach((eq) => {
      if (eq.name in S.data.equipment_weights) {
        eq.weight = Number(S.data.equipment_weights[eq.name]);
      } else if (eq.weight == null) {
        eq.weight = 1.0;
      }
    });

    $("dl-chars").innerHTML = S.data.characters.map((c) => `<option value="${esc(c.name)}"></option>`).join("");
    $("dl-bonds").innerHTML = S.data.bonds.map((b) => `<option value="${esc(b.name)}"></option>`).join("");
    updateCounts();
  }

  function updateCounts() {
    $("cnt-characters").textContent = S.data.characters.length;
    $("cnt-equipment").textContent = S.data.equipment.length;
    $("cnt-environments").textContent = Object.keys((S.data.environments && S.data.environments.by_title) || {}).length;
    $("cnt-strategies").textContent = Object.keys((S.data.strategies && S.data.strategies.by_title) || {}).length;
    $("cnt-halos").textContent = Object.keys((S.data.halos && S.data.halos.by_title) || {}).length;
  }

  function recomputeTierSummary(obj) {
    const summary = { T0: 0, T1: 0, T2: 0, T3: 0, T4: 0, "未评级": 0 };
    Object.values(obj.by_title || {}).forEach((item) => {
      const t = item.tier || "未评级";
      summary[t] = (summary[t] || 0) + 1;
    });
    obj.tier_summary = summary;
    obj.total_count = Object.keys(obj.by_title || {}).length;
  }

  async function saveCurrent() {
    try {
      let url = "";
      let body = null;
      if (S.tab === "characters") {
        url = "/api/save_weights";
        body = { characters: S.data.characters, bonds: S.data.bonds };
      } else if (S.tab === "equipment") {
        url = "/api/save_equipment_weights";
        const weights = {};
        S.data.equipment.forEach((e) => { weights[e.name] = Number(e.weight ?? 1.0); });
        body = { weights };
      } else if (S.tab === "environments") {
        url = "/api/save_environment_weights";
        recomputeTierSummary(S.data.environments);
        body = S.data.environments;
      } else if (S.tab === "strategies") {
        url = "/api/save_strategy_weights";
        recomputeTierSummary(S.data.strategies);
        body = S.data.strategies;
      } else if (S.tab === "halos") {
        url = "/api/studio/config/halos";
        body = S.data.halos;
      }
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const out = await res.json();
      if (!res.ok || !out.success) throw new Error(out.error || "保存失败");
      clearDirty(S.tab);
      updateCounts();
      toast("已保存并同步到本地数据库", "ok");
    } catch (err) {
      toast(err.message, "err");
    }
  }

  function charBonds(c) {
    const arr = (c.multi_bonds || []).map((b) => (typeof b === "object" ? b.name : b)).filter(Boolean);
    if (c.single_bond && c.single_bond.name) arr.push(c.single_bond.name);
    return arr;
  }

  // =========================================================================
  // 1. 角色打分
  // =========================================================================
  function renderCharacters() {
    const allBonds = Array.from(new Set(S.data.bonds.map((b) => b.name))).sort();
    $("filter-bar").innerHTML = `
      <input type="text" id="f-q" placeholder="搜索角色名或羁绊..." value="${esc(S.filter.q)}" style="min-width:200px;">
      <div class="seg">
        ${["all", "5", "4", "3", "2", "1"].map((c) =>
          `<button class="${S.filter.cost === c ? "active" : ""}" data-fcost="${c}">${c === "all" ? "全费用" : c + "费"}</button>`
        ).join("")}
      </div>
      <select id="f-bond">
        <option value="all">全部羁绊</option>
        ${allBonds.map((b) => `<option value="${esc(b)}" ${S.filter.bond === b ? "selected" : ""}>${esc(b)}</option>`).join("")}
      </select>
      <select id="f-sort">
        <option value="score_desc" ${S.filter.sort === "score_desc" ? "selected" : ""}>按分数从高到低</option>
        <option value="cost_desc" ${S.filter.sort === "cost_desc" ? "selected" : ""}>按费用从高到低</option>
      </select>
    `;

    const q = S.filter.q.trim().toLowerCase();
    const list = S.data.characters.filter((c) => {
      if (S.filter.cost !== "all" && String(c.cost) !== S.filter.cost) return false;
      const bds = charBonds(c);
      if (S.filter.bond !== "all" && !bds.includes(S.filter.bond)) return false;
      if (q && !c.name.toLowerCase().includes(q) && !bds.some((b) => b.toLowerCase().includes(q))) return false;
      return true;
    });
    list.sort((a, b) =>
      S.filter.sort === "cost_desc"
        ? (b.cost - a.cost) || ((b.base_score || 0) - (a.base_score || 0))
        : ((b.base_score || 0) - (a.base_score || 0)) || (b.cost - a.cost)
    );

    $("grid-wrap").innerHTML = `<div class="cards-grid">${list.map((c) => {
      const score = Number(c.base_score ?? 100);
      const bds = charBonds(c);
      return `
        <div class="score-card">
          <div class="sc-head">
            <div>
              <div class="sc-title cost-${c.cost}">${esc(c.name)}</div>
              <div class="sc-meta">
                <span class="tag">${c.cost}费</span>
                <span class="tag">${esc(c.position || "-")}</span>
                ${bds.map((b) => `<span class="tag">${esc(b)}</span>`).join("")}
              </div>
            </div>
          </div>
          <div class="score-row">
            <input type="range" min="0" max="220" step="5" value="${score}" data-char-range="${esc(c.name)}">
            <input type="number" class="score-num" min="0" max="300" step="5" value="${score}" data-char-num="${esc(c.name)}">
          </div>
          <div class="quick-btns">
            ${[["核心 160", 160], ["主力 120", 120], ["过渡 80", 80], ["挂件 40", 40]].map(([lbl, val]) =>
              `<button class="qbtn ${score === val ? "active-val" : ""}" data-char-q="${esc(c.name)}" data-val="${val}">${lbl}</button>`
            ).join("")}
          </div>
        </div>
      `;
    }).join("")}</div>`;

    $("f-q").oninput = (e) => { S.filter.q = e.target.value; preserveScroll(renderCharacters); };
    document.querySelectorAll("[data-fcost]").forEach((b) => { b.onclick = () => { S.filter.cost = b.dataset.fcost; preserveScroll(renderCharacters); }; });
    $("f-bond").onchange = (e) => { S.filter.bond = e.target.value; preserveScroll(renderCharacters); };
    $("f-sort").onchange = (e) => { S.filter.sort = e.target.value; preserveScroll(renderCharacters); };

    const setCharScore = (name, val) => {
      const item = S.data.characters.find((x) => x.name === name);
      if (!item) return;
      item.base_score = Number(val || 0);
      markDirty("characters");
      const escName = CSS.escape(name);
      const r = document.querySelector(`[data-char-range="${escName}"]`);
      const n = document.querySelector(`[data-char-num="${escName}"]`);
      if (r) r.value = item.base_score;
      if (n) n.value = item.base_score;
      document.querySelectorAll(`[data-char-q="${escName}"]`).forEach((btn) => {
        btn.classList.toggle("active-val", Number(btn.dataset.val) === item.base_score);
      });
    };
    document.querySelectorAll("[data-char-range]").forEach((el) => { el.oninput = () => setCharScore(el.dataset.charRange, el.value); });
    document.querySelectorAll("[data-char-num]").forEach((el) => { el.onchange = () => setCharScore(el.dataset.charNum, el.value); });
    document.querySelectorAll("[data-char-q]").forEach((el) => { el.onclick = () => setCharScore(el.dataset.charQ, el.dataset.val); });
  }

  const VARIANT_EQUIP_PREFIX_RE = /^改件[·•.\s-]*/;
  const VARIANT_EQUIP_RE = /(?:[·•.\s-]*(?:特权|ProMax|Pro|Max|LV\.?\d+|\+))+$/i;

  function isMappedEquipVariant(eq) {
    if (!eq || !eq.name) return false;
    if (eq.category === "特权装备") return true;
    const base = eq.name.replace(VARIANT_EQUIP_PREFIX_RE, "").replace(VARIANT_EQUIP_RE, "").trim();
    if (!base || base === eq.name) return false;
    return S.data.equipment.some((x) => x.name === base) || /^管理员手套/i.test(eq.name);
  }

  // =========================================================================
  // 2. 装备打分（自动隐藏已映射到本体的特权 / Max / Pro / LV 增强件）
  // =========================================================================
  function renderEquipment() {
    const baseList = S.data.equipment.filter((e) => !isMappedEquipVariant(e));
    const cats = Array.from(new Set(baseList.map((e) => e.category || e.type || "其他"))).sort();
    $("filter-bar").innerHTML = `
      <input type="text" id="f-q" placeholder="搜索装备名称或效果描述..." value="${esc(S.filter.q)}" style="min-width:240px;">
      <select id="f-cat">
        <option value="all">全部本体分类 (${baseList.length})</option>
        ${cats.map((c) => `<option value="${esc(c)}" ${S.filter.category === c ? "selected" : ""}>${esc(c)}</option>`).join("")}
      </select>
      <span style="font-size:12px;color:var(--muted);">特权与 Max/Pro/LV 增强件已自动归并至本体装备</span>
    `;
    const q = S.filter.q.trim().toLowerCase();
    const list = baseList.filter((e) => {
      const cat = e.category || e.type || "其他";
      if (S.filter.category !== "all" && cat !== S.filter.category) return false;
      if (
        q &&
        !e.name.toLowerCase().includes(q) &&
        !String(e.description || "").toLowerCase().includes(q) &&
        !String(e.source || "").toLowerCase().includes(q)
      ) return false;
      return true;
    });
    list.sort((a, b) => Number(b.weight ?? 1) - Number(a.weight ?? 1));

    $("grid-wrap").innerHTML = `<div class="cards-grid">${list.map((e) => {
      const w = Number(e.weight ?? 1.0);
      return `
        <div class="score-card">
          <div class="sc-head">
            <div>
              <div class="sc-title">${esc(e.name)}</div>
              <div class="sc-meta">
                <span class="tag">${esc(e.category || e.type || "装备")}</span>
                ${e.source ? `<span class="tag">${esc(e.source)}</span>` : ""}
              </div>
            </div>
            <input type="number" class="score-num" min="0" max="10" step="0.1" value="${w}" data-eq-num="${esc(e.name)}">
          </div>
          <div class="sc-desc">${esc(e.description || "暂无装备描述")}</div>
          <div class="quick-btns">
            ${[0.5, 1.0, 1.5, 2.0, 3.0].map((val) =>
              `<button class="qbtn ${Math.abs(w - val) < 0.01 ? "active-val" : ""}" data-eq-q="${esc(e.name)}" data-val="${val}">${val}</button>`
            ).join("")}
          </div>
        </div>
      `;
    }).join("")}</div>`;

    $("f-q").oninput = (e) => { S.filter.q = e.target.value; preserveScroll(renderEquipment); };
    $("f-cat").onchange = (e) => { S.filter.category = e.target.value; preserveScroll(renderEquipment); };
    const setEqWeight = (name, val) => {
      const item = S.data.equipment.find((x) => x.name === name);
      if (!item) return;
      item.weight = Number(val || 1.0);
      markDirty("equipment");
      const escName = CSS.escape(name);
      const n = document.querySelector(`[data-eq-num="${escName}"]`);
      if (n) n.value = item.weight;
      document.querySelectorAll(`[data-eq-q="${escName}"]`).forEach((btn) => {
        btn.classList.toggle("active-val", Math.abs(item.weight - Number(btn.dataset.val)) < 0.01);
      });
    };
    document.querySelectorAll("[data-eq-num]").forEach((el) => {
      el.onchange = () => setEqWeight(el.dataset.eqNum, el.value);
    });
    document.querySelectorAll("[data-eq-q]").forEach((el) => {
      el.onclick = () => setEqWeight(el.dataset.eqQ, el.dataset.val);
    });
  }

  // =========================================================================
  // 3 & 4. 投资环境 / 投资策略 T 级打分（共用渲染器）
  // =========================================================================
  function renderTieredMap(tabKey, rootObj) {
    const byTitle = rootObj.by_title || {};
    $("filter-bar").innerHTML = `
      <input type="text" id="f-q" placeholder="搜索名称或效果描述..." value="${esc(S.filter.q)}" style="min-width:240px;">
      <div class="seg">
        ${["all", "T0", "T1", "T2", "T3"].map((t) =>
          `<button class="${S.filter.tier === t ? "active" : ""}" data-ftier="${t}">${t === "all" ? "全梯度" : t}</button>`
        ).join("")}
      </div>
    `;
    const q = S.filter.q.trim().toLowerCase();
    const entries = Object.entries(byTitle).filter(([title, it]) => {
      if (S.filter.tier !== "all" && (it.tier || "") !== S.filter.tier) return false;
      if (q && !title.toLowerCase().includes(q) && !String(it.description || "").toLowerCase().includes(q)) return false;
      return true;
    });
    entries.sort((a, b) => Number(b[1].weight || 0) - Number(a[1].weight || 0));

    $("grid-wrap").innerHTML = `<div class="cards-grid">${entries.map(([title, it]) => {
      const tier = it.tier || "T2";
      const w = Number(it.weight ?? 65);
      return `
        <div class="score-card">
          <div class="sc-head">
            <div>
              <div class="sc-title">${esc(title)}</div>
              <div class="sc-meta">
                ${it.rarity ? `<span class="tag">${esc(it.rarity)}</span>` : ""}
                ${it.category ? `<span class="tag">${esc(it.category)}</span>` : ""}
                ${it.source ? `<span class="tag">${esc(it.source)}</span>` : ""}
              </div>
            </div>
            <input type="number" class="score-num" min="0" max="100" step="1" value="${w}" data-tm-num="${esc(title)}">
          </div>
          <div class="sc-desc">${esc(it.description || "")}</div>
          <div class="quick-btns">
            ${["T0", "T1", "T2", "T3"].map((t) =>
              `<button class="qbtn ${tier === t ? "active-" + t.toLowerCase() : ""}" data-tm-tier="${esc(title)}" data-t="${t}">${t} (${TIER_DEFAULT_SCORE[t]})</button>`
            ).join("")}
          </div>
        </div>
      `;
    }).join("")}</div>`;

    $("f-q").oninput = (e) => { S.filter.q = e.target.value; preserveScroll(() => renderTieredMap(tabKey, rootObj)); };
    document.querySelectorAll("[data-ftier]").forEach((b) => { b.onclick = () => { S.filter.tier = b.dataset.ftier; preserveScroll(() => renderTieredMap(tabKey, rootObj)); }; });
    document.querySelectorAll("[data-tm-num]").forEach((el) => {
      el.onchange = () => { byTitle[el.dataset.tmNum].weight = Number(el.value || 0); markDirty(tabKey); };
    });
    document.querySelectorAll("[data-tm-tier]").forEach((el) => {
      el.onclick = () => {
        const k = el.dataset.tmTier, t = el.dataset.t;
        byTitle[k].tier = t;
        byTitle[k].weight = TIER_DEFAULT_SCORE[t];
        markDirty(tabKey);
        const escK = CSS.escape(k);
        const numEl = document.querySelector(`[data-tm-num="${escK}"]`);
        if (numEl) numEl.value = byTitle[k].weight;
        document.querySelectorAll(`[data-tm-tier="${escK}"]`).forEach((btn) => {
          btn.classList.remove("active-t0", "active-t1", "active-t2", "active-t3");
          if (btn.dataset.t === t) btn.classList.add("active-" + t.toLowerCase());
        });
      };
    });
  }

  // =========================================================================
  // 5. 主角光环打分
  // =========================================================================
  function renderHalos() {
    const h = S.data.halos;
    const byTitle = h.by_title || {};
    $("filter-bar").innerHTML = `
      <input type="text" id="f-q" placeholder="搜索光环名、效果描述或适配角色/羁绊..." value="${esc(S.filter.q)}" style="min-width:260px;">
      <label style="font-size:12px;color:var(--muted);">满意停止刷新阈值</label>
      <input type="number" id="inp-sat" min="0" max="100" value="${esc(h.default_satisfactory_weight ?? 80)}" style="width:74px;">
      <button class="btn btn-primary btn-sm" id="btn-add-halo" style="margin-left:auto;">+ 新增主角光环</button>
    `;
    const q = S.filter.q.trim().toLowerCase();
    const entries = Object.entries(byTitle).filter(([t, it]) =>
      !q ||
      t.toLowerCase().includes(q) ||
      String(it.description || "").toLowerCase().includes(q) ||
      String(it.notes || "").toLowerCase().includes(q) ||
      (it.suitable_roles || []).join(",").toLowerCase().includes(q) ||
      (it.suitable_bonds || []).join(",").toLowerCase().includes(q)
    );
    entries.sort((a, b) => Number(b[1].weight || 0) - Number(a[1].weight || 0));

    $("grid-wrap").innerHTML = entries.length === 0
      ? `<div class="empty-tip">暂无主角光环条目，点击右上角「+ 新增主角光环」开始录入。</div>`
      : `<div class="cards-grid">${entries.map(([title, it]) => {
          const tier = it.tier || "T1";
          const w = Number(it.weight ?? 80);
          return `
            <div class="score-card">
              <div class="sc-head">
                <div>
                  <div class="sc-title">${esc(title)}</div>
                  ${it.notes ? `<div class="sc-meta"><span class="tag">${esc(it.notes)}</span></div>` : ""}
                </div>
                <button class="btn btn-ghost btn-sm" data-del-h="${esc(title)}">删除</button>
              </div>
              <div class="sc-desc">${esc(it.description || "暂无光环描述")}</div>
              <div class="score-row">
                <input type="range" min="0" max="100" step="1" value="${w}" data-h-rng="${esc(title)}">
                <input type="number" class="score-num" min="0" max="100" value="${w}" data-h-num="${esc(title)}">
              </div>
              <div class="quick-btns">
                ${["T0", "T1", "T2", "T3"].map((t) =>
                  `<button class="qbtn ${tier === t ? "active-" + t.toLowerCase() : ""}" data-h-t="${esc(title)}" data-t="${t}">${t}</button>`
                ).join("")}
              </div>
              <input type="text" list="dl-chars" placeholder="适配角色（逗号分隔）" value="${esc((it.suitable_roles || []).join(", "))}" data-h-roles="${esc(title)}">
              <input type="text" list="dl-bonds" placeholder="适配羁绊（逗号分隔）" value="${esc((it.suitable_bonds || []).join(", "))}" data-h-bonds="${esc(title)}">
            </div>
          `;
        }).join("")}</div>`;

    $("f-q").oninput = (e) => { S.filter.q = e.target.value; preserveScroll(renderHalos); };
    $("inp-sat").onchange = (e) => { h.default_satisfactory_weight = Number(e.target.value || 80); markDirty("halos"); };
    $("btn-add-halo").onclick = () => {
      const t = prompt("输入主角光环完整名称：");
      if (!t || !t.trim()) return;
      const k = t.trim();
      byTitle[k] = { halo_id: `halo_${Object.keys(byTitle).length + 1}`, tier: "T1", weight: 82, suitable_roles: [], suitable_bonds: [], description: "", notes: "" };
      markDirty("halos");
      preserveScroll(renderHalos);
    };
    document.querySelectorAll("[data-del-h]").forEach((b) => { b.onclick = () => { delete byTitle[b.dataset.delH]; markDirty("halos"); preserveScroll(renderHalos); }; });
    document.querySelectorAll("[data-h-rng]").forEach((el) => {
      el.oninput = () => {
        byTitle[el.dataset.hRng].weight = Number(el.value);
        markDirty("halos");
        const n = document.querySelector(`[data-h-num="${CSS.escape(el.dataset.hRng)}"]`);
        if (n) n.value = el.value;
      };
    });
    document.querySelectorAll("[data-h-num]").forEach((el) => {
      el.onchange = () => {
        const k = el.dataset.hNum;
        byTitle[k].weight = Number(el.value || 0);
        markDirty("halos");
        const r = document.querySelector(`[data-h-rng="${CSS.escape(k)}"]`);
        if (r) r.value = byTitle[k].weight;
      };
    });
    document.querySelectorAll("[data-h-t]").forEach((el) => {
      el.onclick = () => {
        const k = el.dataset.hT, t = el.dataset.t;
        byTitle[k].tier = t;
        byTitle[k].weight = TIER_DEFAULT_SCORE[t];
        markDirty("halos");
        const escK = CSS.escape(k);
        const r = document.querySelector(`[data-h-rng="${escK}"]`);
        const n = document.querySelector(`[data-h-num="${escK}"]`);
        if (r) r.value = byTitle[k].weight;
        if (n) n.value = byTitle[k].weight;
        document.querySelectorAll(`[data-h-t="${escK}"]`).forEach((btn) => {
          btn.classList.remove("active-t0", "active-t1", "active-t2", "active-t3");
          if (btn.dataset.t === t) btn.classList.add("active-" + t.toLowerCase());
        });
      };
    });
    document.querySelectorAll("[data-h-roles]").forEach((el) => {
      el.onchange = () => { byTitle[el.dataset.hRoles].suitable_roles = el.value.split(/[,，]/).map((s) => s.trim()).filter(Boolean); markDirty("halos"); };
    });
    document.querySelectorAll("[data-h-bonds]").forEach((el) => {
      el.onchange = () => { byTitle[el.dataset.hBonds].suitable_bonds = el.value.split(/[,，]/).map((s) => s.trim()).filter(Boolean); markDirty("halos"); };
    });
  }

  function render() {
    $("dirty-badge").classList.toggle("hidden", !S.dirty.has(S.tab));
    if (S.tab === "characters") renderCharacters();
    else if (S.tab === "equipment") renderEquipment();
    else if (S.tab === "environments") renderTieredMap("environments", S.data.environments);
    else if (S.tab === "strategies") renderTieredMap("strategies", S.data.strategies);
    else if (S.tab === "halos") renderHalos();
  }

  async function init() {
    document.querySelectorAll(".tab-pill").forEach((b) => {
      b.onclick = () => {
        S.tab = b.dataset.tab;
        S.filter.q = "";
        S.filter.tier = "all";
        document.querySelectorAll(".tab-pill").forEach((x) => x.classList.toggle("active", x.dataset.tab === S.tab));
        render();
      };
    });
    $("btn-save").onclick = saveCurrent;
    $("btn-reload").onclick = async () => {
      await loadAll();
      clearDirty(S.tab);
      render();
      toast("已重新加载最新数据库", "ok");
    };
    $("btn-theme").onclick = () => {
      const next = document.body.dataset.theme === "slate" ? "paper" : "slate";
      document.body.dataset.theme = next;
      $("btn-theme").textContent = next === "slate" ? "浅色" : "深色";
    };

    try {
      await loadAll();
      render();
    } catch (err) {
      $("grid-wrap").innerHTML = `<div class="empty-tip">加载失败：${esc(err.message)}</div>`;
      toast(err.message, "err");
    }
  }

  init();
})();
