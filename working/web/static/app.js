// HSR Currency War Helper Frontend App
document.addEventListener('DOMContentLoaded', () => {
    function escapeHtml(val) {
        return String(val ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }
    
    // DB Catalog Cache
    let dbCache = {
        characters: [],
        bonds: [],
        equipment: []
    };
    
    let isCaptureActive = false;
    let selectedLearnSlot = null;
    
    // UI Elements
    const captureStatusDot = document.getElementById('capture-status-dot');
    const captureStatusText = document.getElementById('capture-status-text');
    const btnToggleCapture = document.getElementById('btn-toggle-capture');
    
    const boardContainer = document.getElementById('board-container');
    const selectAddChar = document.getElementById('select-add-char');
    const btnAddChar = document.getElementById('btn-add-char');
    const btnClearBoard = document.getElementById('btn-clear-board');
    
    const shopRowsContainer = document.getElementById('shop-rows-container');
    const shopRowTemplate = document.getElementById('shop-row-template');
    const shopModeBadge = document.getElementById('shop-mode-badge');
    
    const shopRecContainer = document.getElementById('shop-rec-container');
    const equipRecContainer = document.getElementById('equip-rec-container');
    const bondsContainer = document.getElementById('bonds-container');
    
    // Catalog Tables & Search Inputs
    const dbCharsBody = document.getElementById('db-chars-body');
    const dbBondsBody = document.getElementById('db-bonds-body');
    const dbEquipsBody = document.getElementById('db-equips-body');
    
    const searchChars = document.getElementById('search-chars');
    const searchBonds = document.getElementById('search-bonds');
    const searchEquips = document.getElementById('search-equips');

    // 1. Initial Load of DB from Server
    fetch('/api/db')
        .then(res => res.json())
        .then(data => {
            dbCache = data;
            
            // Populate select dropdown for Board Add
            // Sort characters by name
            const sortedChars = [...data.characters].sort((a,b) => a.name.localeCompare(b.name, 'zh-CN'));
            sortedChars.forEach(c => {
                const opt = document.createElement('option');
                opt.value = c.name;
                opt.textContent = `${c.name} (${c.cost}费)`;
                selectAddChar.appendChild(opt);
            });
            
            // Build the 5 shop slots in UI
            initShopSlots(data.characters);
            
            // Render Database Catalogs
            renderCatalogChars();
            renderCatalogBonds();
            renderCatalogEquips();
            
            // Start Polling Loop
            startStatusLoop();
            fetchLineupModelStatus();
            setInterval(fetchLineupModelStatus, 5000);
        })
        .catch(err => console.error("Error loading Database catalog:", err));

    // 1.5 Fetch Unified Lineup Model & Boss Counter Status
    function fetchLineupModelStatus() {
        const onnxBadge = document.getElementById('lm-onnx-badge');
        const guidesEl = document.getElementById('lm-guides-count');
        const modelTypeEl = document.getElementById('lm-model-type');
        const metricsEl = document.getElementById('lm-val-metrics');
        const mainBondEl = document.getElementById('lm-main-bond');
        const supportBondsEl = document.getElementById('lm-support-bonds');
        const activeGuideEl = document.getElementById('lm-active-guide');
        const activeGuideConfEl = document.getElementById('lm-active-guide-conf');
        const bossCardEl = document.getElementById('lm-boss-card');
        const bossIconEl = document.getElementById('lm-boss-icon');
        const bossCountEl = document.getElementById('lm-boss-active-count');
        const alertsEl = document.getElementById('lm-boss-alerts');
        if (!onnxBadge || !guidesEl || !alertsEl) return;

        fetch('/api/lineup_model_status')
            .then(res => res.json())
            .then(data => {
                if (!data || !data.success) return;
                if (data.available) {
                    onnxBadge.textContent = 'ONNX 已启用';
                    onnxBadge.className = 'px-2 py-0.5 rounded bg-emerald-950/70 text-emerald-300 border border-emerald-700/60 font-medium';
                } else {
                    onnxBadge.textContent = data.degraded ? '模型降级' : 'ONNX 未启用';
                    onnxBadge.className = 'px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 font-medium';
                }
                const count = typeof data.guides_count === "number" ? data.guides_count : 0;
                guidesEl.textContent = `已加载 ${count} 套攻略`;

                if (modelTypeEl) {
                    modelTypeEl.textContent = data.model_type ? `(${data.model_type})` : '';
                }

                if (metricsEl && data.val_metrics) {
                    const parts = [];
                    if (typeof data.val_metrics.top1_hit === "number") {
                        parts.push(`Top-1 ${(data.val_metrics.top1_hit * 100).toFixed(1)}%`);
                    }
                    if (typeof data.val_metrics.ndcg3 === "number") {
                        parts.push(`NDCG@3 ${data.val_metrics.ndcg3.toFixed(3)}`);
                    }
                    if (typeof data.val_metrics.trap_avoid_rate === "number") {
                        parts.push(`陷阱规避 ${(data.val_metrics.trap_avoid_rate * 100).toFixed(1)}%`);
                    }
                    metricsEl.textContent = parts.join(" · ");
                }

                if (mainBondEl) {
                    const mainBond = data.main_bond || '';
                    mainBondEl.textContent = mainBond || '待定阵';
                    mainBondEl.className = mainBond
                        ? 'px-2 py-0.5 rounded bg-indigo-950/70 text-indigo-300 border border-indigo-700/60 font-semibold'
                        : 'px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 font-semibold';
                }

                if (supportBondsEl) {
                    const supports = Array.isArray(data.support_bonds) && data.support_bonds.length > 0
                        ? data.support_bonds
                        : (data.support_bond ? [data.support_bond] : []);
                    if (supports.length > 0) {
                        supportBondsEl.innerHTML = supports
                            .map(sb => `<span class="px-1.5 py-0.5 rounded bg-emerald-950/60 text-emerald-300 border border-emerald-700/50">${escapeHtml(sb)}</span>`)
                            .join('');
                    } else {
                        supportBondsEl.innerHTML = '<span class="text-slate-500">暂无</span>';
                    }
                }

                if (activeGuideEl) {
                    const guide = data.active_guide_summary || {};
                    const guideText = guide.guide_title || guide.guide_id || '';
                    activeGuideEl.textContent = guideText || '等待进入对局或识别场上角色后自动匹配';
                    if (activeGuideConfEl) {
                        if (typeof guide.confidence === 'number') {
                            activeGuideConfEl.textContent = `(${(guide.confidence * 100).toFixed(0)}%)`;
                            activeGuideConfEl.classList.remove('hidden');
                        } else {
                            activeGuideConfEl.textContent = '';
                            activeGuideConfEl.classList.add('hidden');
                        }
                    }
                }

                const plan = data.boss_counter_plan || {};
                const alerts = Array.isArray(plan.alerts) ? plan.alerts : [];
                const activeBossCount = typeof plan.active_count === 'number' ? plan.active_count : alerts.length;
                if (bossCountEl) {
                    bossCountEl.textContent = `${activeBossCount} 激活`;
                    bossCountEl.className = activeBossCount > 0
                        ? 'px-1.5 py-0.5 rounded bg-amber-950/70 text-amber-300 border border-amber-700/60 text-[11px] font-medium'
                        : 'px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 text-[11px]';
                }
                if (bossCardEl) {
                    bossCardEl.className = alerts.length > 0
                        ? 'lg:col-span-5 bg-slate-950/80 border border-amber-600/70 rounded-lg px-3.5 py-2.5 flex flex-col justify-center gap-1.5'
                        : 'lg:col-span-5 bg-slate-950/80 border border-slate-800 rounded-lg px-3.5 py-2.5 flex flex-col justify-center gap-1.5';
                }
                if (bossIconEl) {
                    bossIconEl.className = alerts.length > 0
                        ? 'fa-solid fa-triangle-exclamation text-amber-400'
                        : 'fa-solid fa-shield-halved text-emerald-400';
                }

                if (alerts.length > 0) {
                    const tags = alerts.map(a =>
                        `<span class="px-2 py-0.5 rounded bg-amber-950/70 text-amber-300 border border-amber-700/60 font-medium"><i class="fa-solid fa-triangle-exclamation mr-1"></i>${escapeHtml(a)}</span>`
                    );
                    if (plan.need_healer) {
                        tags.push('<span class="px-1.5 py-0.5 rounded bg-emerald-950/70 text-emerald-300 border border-emerald-700/60">建议补奶</span>');
                    }
                    if (plan.need_cleanse) {
                        tags.push('<span class="px-1.5 py-0.5 rounded bg-sky-950/70 text-sky-300 border border-sky-700/60">建议解控</span>');
                    }
                    alertsEl.innerHTML = tags.join('');
                } else {
                    alertsEl.innerHTML = '<span class="text-slate-400">无特殊首领预警（3 位专怪未触发）</span>';
                }
            })
            .catch(() => {});
    }

    // 2. Initialize Shop Slots GUI
    function initShopSlots(charactersList) {
        shopRowsContainer.innerHTML = '';
        const sortedChars = [...charactersList].sort((a,b) => a.name.localeCompare(b.name, 'zh-CN'));
        
        for (let i = 0; i < 5; i++) {
            const clone = shopRowTemplate.content.cloneNode(true);
            const slotDiv = clone.querySelector('div');
            
            const label = slotDiv.querySelector('.slot-label');
            label.textContent = `槽位 ${i + 1}`;
            
            const select = slotDiv.querySelector('.select-shop-char');
            select.setAttribute('data-slot-idx', i);
            
            // Add options
            sortedChars.forEach(c => {
                const opt = document.createElement('option');
                opt.value = c.name;
                opt.textContent = `${c.name} (${c.cost}费)`;
                select.appendChild(opt);
            });
            
            const btnLearn = slotDiv.querySelector('.btn-learn-portrait');
            btnLearn.setAttribute('data-slot-idx', i);
            btnLearn.addEventListener('click', () => triggerLearnPortrait(i, select.value));
            
            // Manual Change Handler
            select.addEventListener('change', () => {
                sendShopUpdate();
            });
            
            shopRowsContainer.appendChild(slotDiv);
        }
    }

    // Send manual shop state to server
    function sendShopUpdate() {
        const selects = document.querySelectorAll('.select-shop-char');
        const shopState = Array.from(selects).map(s => s.value);
        
        fetch('/api/shop/update', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ shop: shopState })
        })
        .then(res => res.json())
        .catch(err => console.error("Error updating shop:", err));
    }

    // Trigger Screen Crop & Learn for an avatar
    function triggerLearnPortrait(slotIdx, charName) {
        if (charName === '-') {
            alert('请先选择一个有效的角色名！');
            return;
        }
        
        fetch('/api/perception/learn', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: charName, slot_index: slotIdx })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                alert(data.message);
            } else {
                alert("学习错误: " + data.error);
            }
        })
        .catch(err => alert("Failed to learn template: " + err));
    }

    // 3. Status Polling Loop (fetches every 1s)
    let loopTimeout = null;
    function startStatusLoop() {
        fetch('/api/status')
            .then(res => res.json())
            .then(data => {
                updateUI(data);
                loopTimeout = setTimeout(startStatusLoop, 1000);
            })
            .catch(err => {
                console.error("Error checking status:", err);
                loopTimeout = setTimeout(startStatusLoop, 2000);
            });
    }

    // Update UI Elements with server status
    function updateUI(status) {
        isCaptureActive = status.is_capture_active;
        
        // A. Update Capture toggle state
        if (isCaptureActive) {
            captureStatusDot.style.backgroundColor = '#22c55e'; // green
            captureStatusText.textContent = "WGC 自动捕获中 (星铁窗口)";
            btnToggleCapture.textContent = "关闭自动捕获";
            btnToggleCapture.className = "bg-red-600 hover:bg-red-500 active:bg-red-700 text-white font-bold py-1.5 px-4 rounded text-xs transition duration-200 shadow";
            shopModeBadge.textContent = "WGC 自动识别";
            shopModeBadge.className = "text-xs font-semibold text-green-400 bg-green-950/50 px-2 py-0.5 rounded border border-green-800";
            
            // Show Learn Buttons
            document.querySelectorAll('.btn-learn-portrait').forEach(b => b.classList.remove('hidden'));
        } else {
            captureStatusDot.style.backgroundColor = '#ef4444'; // red
            captureStatusText.textContent = "WGC 自动捕获已停用";
            btnToggleCapture.textContent = "开启自动捕获";
            btnToggleCapture.className = "bg-indigo-600 hover:bg-indigo-500 active:bg-indigo-700 text-white font-bold py-1.5 px-4 rounded text-xs transition duration-200 shadow";
            shopModeBadge.textContent = "手动模拟";
            shopModeBadge.className = "text-xs font-semibold text-slate-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800";
            
            // Hide Learn Buttons
            document.querySelectorAll('.btn-learn-portrait').forEach(b => b.classList.add('hidden'));
        }
        
        // B. Update Board Lineup
        renderBoardBadges(status.board);
        
        // C. Update Shop Selects (only set values if different and no user focus is active to avoid resetting selections)
        const selects = document.querySelectorAll('.select-shop-char');
        selects.forEach((select, idx) => {
            const serverVal = status.shop[idx] || '-';
            if (select.value !== serverVal && document.activeElement !== select) {
                select.value = serverVal;
            }
        });
        
        // D. Render Buy Recommendations
        renderShopRecommendations(status.recommendations.shop_recommendations);
        
        // E. Render Equipment Recommendations
        renderEquipmentRecommendations(status.recommendations.equipment_recommendations);
        
        // F. Render Active Bonds
        renderActiveBonds(status.recommendations.active_bonds);
    }

    // Render current lineup badges with removal handlers
    function renderBoardBadges(boardList) {
        boardContainer.innerHTML = '';
        if (boardList.length === 0) {
            boardContainer.innerHTML = '<span class="text-xs text-slate-500 self-center">（暂无角色上阵，请在下方点击添加）</span>';
            return;
        }
        
        boardList.forEach(name => {
            const safeName = escapeHtml(name);
            const badge = document.createElement('div');
            badge.className = "flex items-center gap-1.5 bg-indigo-950/70 border border-indigo-700/60 text-indigo-200 px-3 py-1 rounded-full text-xs font-semibold shadow-sm";
            badge.innerHTML = `
                <span>${safeName}</span>
                <button class="text-indigo-400 hover:text-red-400 transition ml-1 btn-remove-board-char" data-name="${safeName}">
                    <i class="fa-solid fa-circle-xmark"></i>
                </button>
            `;
            boardContainer.appendChild(badge);
        });
        
        // Bind Click Handlers
        document.querySelectorAll('.btn-remove-board-char').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const name = btn.getAttribute('data-name');
                removeCharacter(name);
            });
        });
    }

    // Render Buying recommendations list
    function renderShopRecommendations(recs) {
        shopRecContainer.innerHTML = '';
        if (!recs || recs.length === 0) {
            shopRecContainer.innerHTML = '<div class="text-xs text-slate-500 p-2 italic">没有待评估的商店角色。</div>';
            return;
        }
        
        // Sort: Priority (VERY HIGH > HIGH > MEDIUM > LOW)
        const priorityOrder = { "VERY HIGH": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3 };
        const sortedRecs = [...recs].sort((a, b) => (priorityOrder[a.priority] ?? 99) - (priorityOrder[b.priority] ?? 99));
        
        sortedRecs.forEach(r => {
            if (r.name === '-') return;
            
            const card = document.createElement('div');
            
            let badgeColor = "bg-slate-900 border-slate-800 text-slate-400";
            if (r.priority === "VERY HIGH") badgeColor = "bg-red-950/40 border-red-800/80 text-red-400 font-bold";
            else if (r.priority === "HIGH") badgeColor = "bg-emerald-950/40 border-emerald-800/80 text-emerald-400";
            else if (r.priority === "MEDIUM") badgeColor = "bg-yellow-950/40 border-yellow-800/80 text-yellow-400";
            
            card.className = `flex flex-col p-3 border rounded-lg shadow-sm ${badgeColor}`;
            card.innerHTML = `
                <div class="flex justify-between items-center">
                    <span class="text-sm font-bold">${escapeHtml(r.name)} <span class="text-xs font-normal">(${escapeHtml(r.cost)}金币)</span></span>
                    <span class="text-xs uppercase font-bold tracking-wider px-2 py-0.5 rounded border border-current">${escapeHtml(r.priority)}</span>
                </div>
                <p class="text-xs mt-1.5 opacity-90">${escapeHtml(r.reason)}</p>
            `;
            shopRecContainer.appendChild(card);
        });
    }

    // Render Equipment recommendation cards
    function renderEquipmentRecommendations(recs) {
        equipRecContainer.innerHTML = '';
        if (!recs || recs.length === 0) {
            equipRecContainer.innerHTML = '<div class="text-xs text-slate-500 p-2 italic">（暂无装备推荐。上阵已配置核心输出角色或激活关键流派羁绊时，将在此推荐本命装备）</div>';
            return;
        }
        
        recs.forEach(r => {
            const card = document.createElement('div');
            
            let priorityBadgeColor = "bg-slate-950 text-slate-400 border border-slate-800";
            if (r.priority === "VERY HIGH") {
                priorityBadgeColor = "bg-yellow-950/60 text-yellow-300 border border-yellow-700 font-bold";
            } else if (r.priority === "HIGH") {
                priorityBadgeColor = "bg-indigo-950/50 text-indigo-300 border border-indigo-700";
            }
            
            card.className = "flex flex-col p-3 bg-slate-950 border border-slate-800 rounded-lg shadow-sm";
            card.innerHTML = `
                <div class="flex justify-between items-center">
                    <span class="text-xs font-bold text-slate-400">穿戴角色: <strong class="text-slate-200 text-sm font-bold">${escapeHtml(r.character)}</strong></span>
                    <span class="text-[10px] uppercase font-semibold px-2 py-0.5 rounded ${priorityBadgeColor}">本命专属</span>
                </div>
                <div class="mt-2 text-sm font-semibold text-yellow-500">
                    <i class="fa-solid fa-gift"></i> ${escapeHtml(r.equipment)}
                </div>
                <p class="text-xs mt-1 text-slate-400">${escapeHtml(r.reason)}</p>
            `;
            equipRecContainer.appendChild(card);
        });
    }

    // Render active faction/path bonds with colored level badges
    function renderActiveBonds(bondsList) {
        bondsContainer.innerHTML = '';
        if (!bondsList || bondsList.length === 0) {
            bondsContainer.innerHTML = '<div class="col-span-full text-xs text-slate-500 text-center py-6">暂无激活羁绊，请上阵角色。</div>';
            return;
        }
        
        bondsList.forEach(b => {
            const card = document.createElement('div');
            
            // Determine border color based on activity
            let borderColor = "border-slate-800 bg-slate-950/40";
            let badgeHtml = '<span class="text-[10px] text-slate-500 px-1.5 py-0.5 rounded border border-slate-700">未激活</span>';
            
            if (b.is_active) {
                borderColor = "border-indigo-800/80 bg-indigo-950/20";
                
                // Color levels (Gold/Silver/Bronze)
                let medalColor = "border-amber-700/60 text-amber-500 bg-amber-950/25"; // Bronze
                if (b.active_tier === b.tiers[b.tiers.length - 1]) {
                    medalColor = "border-yellow-600/70 text-yellow-400 bg-yellow-950/30"; // Gold
                } else if (b.tiers.length > 1 && b.active_tier === b.tiers[b.tiers.length - 2]) {
                    medalColor = "border-slate-500/70 text-slate-300 bg-slate-950/40"; // Silver
                }
                
                badgeHtml = `<span class="text-[10px] font-bold uppercase px-2 py-0.5 rounded border ${medalColor}">${b.active_tier}人羁绊</span>`;
            }
            
            // Calculate progress bar percentage
            const maxVal = Number(b.max_count) || 0;
            const currentVal = Number(b.current_count) || 0;
            const pct = maxVal > 0 ? Math.min(100, Math.floor((currentVal / maxVal) * 100)) : 0;
            
            // Get next tier info
            const nextTierText = b.next_tier ? `下一档: ${escapeHtml(b.next_tier)}人` : "已满级";
            
            card.className = `flex flex-col p-4 border rounded-xl shadow-sm ${borderColor}`;
            card.innerHTML = `
                <div class="flex justify-between items-center mb-2">
                    <span class="text-sm font-bold text-slate-100">${escapeHtml(b.name)} <span class="text-xs text-indigo-400 font-normal">(${escapeHtml(b.id)})</span></span>
                    ${badgeHtml}
                </div>
                
                <!-- Progress bar -->
                <div class="w-full bg-slate-900 rounded-full h-2 mt-1">
                    <div class="bg-indigo-500 h-2 rounded-full transition-all duration-300" style="width: ${pct}%"></div>
                </div>
                
                <div class="flex justify-between items-center text-[10px] text-slate-400 mt-2 font-medium">
                    <span>当前: ${currentVal} / ${maxVal} 人</span>
                    <span>${nextTierText}</span>
                </div>
            `;
            bondsContainer.appendChild(card);
        });
    }

    // 4. Client Board Action Handlers
    function addCharacter(charName) {
        fetch('/api/board/add', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: charName })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) renderBoardBadges(data.board);
        })
        .catch(err => console.error("Error adding character:", err));
    }

    function removeCharacter(charName) {
        fetch('/api/board/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: charName })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) renderBoardBadges(data.board);
        })
        .catch(err => console.error("Error removing character:", err));
    }

    // Click Listeners
    btnAddChar.addEventListener('click', () => {
        const val = selectAddChar.value;
        if (val) addCharacter(val);
    });

    btnClearBoard.addEventListener('click', () => {
        fetch('/api/board/clear', { method: 'POST' })
            .then(res => res.json())
            .then(data => {
                if (data.success) renderBoardBadges(data.board);
            });
    });

    // Capture Toggle Listener
    btnToggleCapture.addEventListener('click', () => {
        const targetState = !isCaptureActive;
        fetch('/api/capture/toggle', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enable: targetState })
        })
        .then(res => res.json())
        .then(data => {
            if (!data.success) {
                alert("自动捕获启动失败: " + data.error);
            }
        })
        .catch(err => alert("Error toggling capture: " + err));
    });

    // 5. DB Catalog Search Rendering
    function renderCatalogChars(searchQuery = '') {
        dbCharsBody.innerHTML = '';
        const filtered = dbCache.characters.filter(c => 
            c.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
            c.id.toLowerCase().includes(searchQuery.toLowerCase())
        );
        
        filtered.forEach(c => {
            const tr = document.createElement('tr');
            tr.className = "border-b border-slate-800 hover:bg-slate-900/60";
            
            const sbText = c.single_bond ? `${c.single_bond.name}(${c.single_bond.id})` : '-';
            const mbText = c.multi_bonds.map(b => `${b.name}(${b.id})`).join('、') || '-';
            
            // Format cost as string (list or number)
            const costText = Array.isArray(c.cost) ? c.cost.join(', ') : c.cost;
            
            tr.innerHTML = `
                <td class="p-2 font-mono text-slate-400">${escapeHtml(c.id)}</td>
                <td class="p-2 font-bold text-slate-200">${escapeHtml(c.name)}</td>
                <td class="p-2 text-yellow-500">${escapeHtml(costText)}费</td>
                <td class="p-2 text-indigo-400">${escapeHtml(sbText)}</td>
                <td class="p-2 text-slate-300">${escapeHtml(mbText)}</td>
            `;
            dbCharsBody.appendChild(tr);
        });
    }

    function renderCatalogBonds(searchQuery = '') {
        dbBondsBody.innerHTML = '';
        const filtered = dbCache.bonds.filter(b => 
            b.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
            b.id.toLowerCase().includes(searchQuery.toLowerCase())
        );
        
        filtered.forEach(b => {
            const tr = document.createElement('tr');
            tr.className = "border-b border-slate-800 hover:bg-slate-900/60";
            
            const listText = b.characters.map(c => {
                const cost = Array.isArray(c.cost) ? c.cost.join('/') : c.cost;
                return `${c.name}(${c.id},${cost}费)`;
            }).join('、');
            
            tr.innerHTML = `
                <td class="p-2 font-mono text-slate-400">${escapeHtml(b.id)}</td>
                <td class="p-2 text-slate-400">${escapeHtml(b.type)}</td>
                <td class="p-2 font-bold text-indigo-400">${escapeHtml(b.name)}</td>
                <td class="p-2">${escapeHtml(b.character_count)}人</td>
                <td class="p-2 text-slate-300 max-w-sm truncate" title="${escapeHtml(listText)}">${escapeHtml(listText)}</td>
            `;
            dbBondsBody.appendChild(tr);
        });
    }

    function renderCatalogEquips(searchQuery = '') {
        dbEquipsBody.innerHTML = '';
        const q = searchQuery.toLowerCase();
        const filtered = dbCache.equipment.filter(e => 
            e.name.toLowerCase().includes(q) ||
            (e.category || '').toLowerCase().includes(q) ||
            (e.description || '').toLowerCase().includes(q) ||
            (e.source || '').toLowerCase().includes(q)
        );
        
        filtered.forEach(e => {
            const tr = document.createElement('tr');
            tr.className = "border-b border-slate-800 hover:bg-slate-900/60";
            
            const desc = e.description ? escapeHtml(e.description) : '<span class="text-slate-600">（无数值机制）</span>';
            const src = e.source || '-';
            
            tr.innerHTML = `
                <td class="p-2 font-bold text-yellow-500">${escapeHtml(e.name)}</td>
                <td class="p-2 text-slate-400">${escapeHtml(e.category)}</td>
                <td class="p-2 text-slate-300 font-medium whitespace-pre-line">${desc}</td>
                <td class="p-2 text-indigo-400 font-semibold">${escapeHtml(src)}</td>
            `;
            dbEquipsBody.appendChild(tr);
        });
    }

    // Bind Search Input Listeners
    searchChars.addEventListener('input', (e) => renderCatalogChars(e.target.value));
    searchBonds.addEventListener('input', (e) => renderCatalogBonds(e.target.value));
    searchEquips.addEventListener('input', (e) => renderCatalogEquips(e.target.value));

    // 6. Encyclopedia Tabs Logic
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            // Remove active classes
            tabButtons.forEach(b => {
                b.classList.remove('bg-indigo-600', 'text-white');
                b.classList.add('bg-slate-800', 'text-slate-300');
            });
            tabContents.forEach(c => c.classList.add('hidden'));
            
            // Set active
            btn.classList.remove('bg-slate-800', 'text-slate-300');
            btn.classList.add('bg-indigo-600', 'text-white');
            
            const targetTab = btn.getAttribute('data-tab');
            document.getElementById(targetTab).classList.remove('hidden');
        });
    });
    
    // Set first tab button active by default
    tabButtons[0].classList.add('bg-indigo-600', 'text-white');
});
