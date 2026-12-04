# 货币战争桌面端 · 前端重设计蓝图（施工版）

范围：`A:\StarRailAutoChess\autochess\desktop\src`。**不得改动** `services/apiClient.ts`、`services/wsClient.ts`、`services/tauriBridge.ts`、`store/appStore.ts`、`types/api.ts`，只在它们的消费侧重构。

---

## 1. 现状诊断（按影响排序）

1. **没有组件层，全靠内联 `style={{}}`**：每个文件里都在重复写 `background: var(--inset); border: 1px solid var(--border)` 这类按钮和卡片样式（HomePage L183-206 三个一模一样的按钮，Settings/Report/Strategy 里也到处都是）。悬停只有 `hover:opacity-85` 这一种反馈，按下没有反馈，**全局没有 `:focus-visible`**，键盘用户看不出焦点在哪。原生控件用的是 `accent-amber-500`（Settings L155/165、Report L88/106、Strategy L302），不跟设计 token 走，浅色主题下颜色也不对。
2. **`HomePage.tsx` 有 608 行，信息层级是平的**：页面纵向堆了 5 块权重一样的卡片。最关键的“当前操作”（`action_hint`，L267-274）只是右栏里一行 12px 的弱色文字，“阵容推理 & 首领预警”（L360-521）被挤到首屏以下。16:9 的预览图（L210-263）占了 7/12 宽度，可没连接的时候这块只显示三段很长的空状态文案，而且和 `GameGateBanner` 的文案重复。4 张指标卡（L85-158）的数字字号一样，没有主次。
3. **徽章堆得太多**：一块区域里同时有 ONNX 状态徽章、主攻羁绊 chip、辅助羁绊 chip、三组 `·` 分隔的指标、首领预警边框色（L365-519）。还把首领名直接写死成文案：`"专怪首领预警 (亚婆离 / 死龙 / 帕姆王)"`（L497）。
4. **页面里混着业务逻辑和重复逻辑**：lineup-model 的 5 秒轮询写在页面组件里（L21-38）。“当前位面”的判断，Home（L286-288）和 HUD（L42-48、L173-175）**各写了一套，而且算法不一样**，同一时刻两边可能高亮不同的位面。
5. **`HudOverlayPage.tsx` 噪音太大**：用了渐变底 + 1.5px 金色描边 + `backdrop-filter: blur(14px)`（L56-59）。透明的原生窗口模糊不到窗口后面的游戏画面，所以这个 blur 只是白白耗 GPU。颜色全部写死成 hex，共有 20 多处。最重要的提示（`action_hint`）放在最底下（L240-253），只有 12px 还被截成两行。三张指标卡、伙伴卡、羁绊 chip 全都带框，整体像“框套框”。非管理员告警是一整句长文案（L103）。底部快捷键条一直显示。容器用 `justify-between` 布局，数据一变内容就跳动。
6. **`TitleBar` 塞得太满，窄窗口会溢出**：品牌、赛季 chip、状态胶囊、搜索框、4 个动作按钮、窗口控件都挤在一行。除了搜索框会隐藏，其他元素都没有做响应式。窗口按钮的悬停样式是 `hover:bg-black/10`，在深色主题下几乎看不见（L149/156）。
7. **状态信息到处重复**：连接状态同时出现在 TitleBar 胶囊、SideRail 底部圆点（L72-76）、GameGateBanner 和 HomePage 的空状态里，共 4 处。主题切换同时出现在 SideRail、Settings 和命令面板里。GameGateBanner 最多会同时叠 3 条整宽的彩色长横幅，把内容往下推。横幅文案还写死了端口 `127.0.0.1:18765`（L117），以后迁到 Rust 的 18766 时会出错。
8. **次级页面的交互问题**：Strategy 的权重滑块每触发一次 `onChange` 就调一次 `updateWeight`（L299-301），拖动时会连续打请求；列表 `slice(0,40)` 截断了但界面上没有任何提示。Settings 里“已强制开启”这类只读项长得像开关。Report 的折线图没有坐标轴、没有节点标签，也没有最新值。Toast 固定在 `bottom-11`，日志抽屉展开后会被遮住。

---

## 2. Design Tokens（整体替换 `src/index.css`）

原有变量名（`--bg --shell --rail --card --card-hover --inset --border --border-top --text --text-2 --text-3 --accent --accent-soft --accent-fg --ok* --warn* --danger*`）**全部保留**，所以现有代码不改也能继续渲染。新加的 token 通过 Tailwind v4 的 `@theme inline` 映射成工具类，内联 style 可以逐步替换掉。

```css
@import "tailwindcss";

/* ---------- Dark (默认) ---------- */
:root,
[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0b0d11;
  --shell: #0f1116;
  --rail: #0d0f13;
  --card: #14171d;
  --card-hover: #181c23;
  --inset: #0f1217;
  --raised: #1b1f27;              /* popover / palette / toast */
  --hover: rgba(255, 255, 255, 0.045);
  --press: rgba(255, 255, 255, 0.07);
  --border: rgba(255, 255, 255, 0.07);
  --border-top: rgba(255, 255, 255, 0.11);
  --border-strong: rgba(255, 255, 255, 0.14);

  --text: #e8eaee;
  --text-2: #a1a8b3;
  --text-3: #6b7380;
  --text-4: #474e59;              /* disabled / placeholder */

  --accent: #c9a86a;              /* 克制金：唯一强调色 */
  --accent-hover: #d6b77d;
  --accent-soft: rgba(201, 168, 106, 0.12);
  --accent-line: rgba(201, 168, 106, 0.38);
  --accent-fg: #15110a;

  --info: #7ea4d4;   --info-soft: rgba(126, 164, 212, 0.12);
  --ok: #4fb286;     --ok-soft: rgba(79, 178, 134, 0.12);
  --warn: #d49a4e;   --warn-soft: rgba(212, 154, 78, 0.12);
  --danger: #d9646f; --danger-soft: rgba(217, 100, 111, 0.12);

  --cost-1: #8b939e; --cost-2: #4fb286; --cost-3: #6f9bd6; --cost-4: #a585d6; --cost-5: #c9a86a;

  --shadow-pop: 0 12px 32px -8px rgba(0, 0, 0, 0.6), 0 0 0 1px var(--border-top);
  --ring: 0 0 0 2px var(--bg), 0 0 0 4px var(--accent-line);
}

/* ---------- Light ---------- */
[data-theme="light"] {
  color-scheme: light;
  --bg: #f4f4f2;
  --shell: #fafaf8;
  --rail: #efeeeb;
  --card: #ffffff;
  --card-hover: #fcfcfb;
  --inset: #f1f0ed;
  --raised: #ffffff;
  --hover: rgba(20, 20, 24, 0.04);
  --press: rgba(20, 20, 24, 0.07);
  --border: rgba(20, 20, 24, 0.08);
  --border-top: rgba(20, 20, 24, 0.08);
  --border-strong: rgba(20, 20, 24, 0.15);

  --text: #17181b;
  --text-2: #4f5560;
  --text-3: #858b95;
  --text-4: #b3b7bd;

  --accent: #9a7230;
  --accent-hover: #87631f;
  --accent-soft: rgba(154, 114, 48, 0.10);
  --accent-line: rgba(154, 114, 48, 0.40);
  --accent-fg: #ffffff;

  --info: #3e6fae;   --info-soft: rgba(62, 111, 174, 0.10);
  --ok: #1f8a5b;     --ok-soft: rgba(31, 138, 91, 0.10);
  --warn: #b26d17;   --warn-soft: rgba(178, 109, 23, 0.11);
  --danger: #c23f4d; --danger-soft: rgba(194, 63, 77, 0.10);

  --cost-1: #7b828c; --cost-2: #1f8a5b; --cost-3: #3e6fae; --cost-4: #7d58b8; --cost-5: #9a7230;

  --shadow-pop: 0 12px 32px -10px rgba(20, 20, 24, 0.18), 0 0 0 1px var(--border-strong);
  --ring: 0 0 0 2px var(--bg), 0 0 0 4px var(--accent-line);
}

/* ---------- HUD 专用（永远深色，不跟主题） ---------- */
:root {
  --hud-bg: rgba(12, 14, 19, 0.86);
  --hud-cell: rgba(255, 255, 255, 0.04);
  --hud-line: rgba(255, 255, 255, 0.09);
  --hud-text: #eef0f3;
  --hud-text-2: rgba(238, 240, 243, 0.64);
  --hud-text-3: rgba(238, 240, 243, 0.40);
  --hud-accent: #d9bb7e;
  --hud-ok: #6cc79c;
  --hud-warn: #e2ab62;
  --hud-danger: #ec7f89;
  --hud-shadow-text: 0 1px 1px rgba(0, 0, 0, 0.55);
}

/* ---------- 尺度：字号 / 圆角 / 动效 ---------- */
:root {
  --fs-10: 10px; --fs-11: 11px; --fs-12: 12px; --fs-13: 13px;
  --fs-15: 15px; --fs-20: 20px; --fs-26: 26px;
  --r-xs: 4px; --r-sm: 6px; --r-md: 8px; --r-lg: 10px; --r-xl: 14px;
  --ease-out: cubic-bezier(0.22, 1, 0.36, 1);
  --ease-in-out: cubic-bezier(0.65, 0, 0.35, 1);
  --dur-1: 120ms;  /* hover / press */
  --dur-2: 180ms;  /* 状态色、数值条 */
  --dur-3: 240ms;  /* 抽屉、面板进出 */
}

@theme inline {
  --color-bg: var(--bg);
  --color-shell: var(--shell);
  --color-rail: var(--rail);
  --color-card: var(--card);
  --color-inset: var(--inset);
  --color-raised: var(--raised);
  --color-line: var(--border);
  --color-line-strong: var(--border-strong);
  --color-fg: var(--text);
  --color-fg-2: var(--text-2);
  --color-fg-3: var(--text-3);
  --color-fg-4: var(--text-4);
  --color-accent: var(--accent);
  --color-accent-soft: var(--accent-soft);
  --color-ok: var(--ok);
  --color-warn: var(--warn);
  --color-danger: var(--danger);
  --color-info: var(--info);
  --font-sans: "Inter", "Microsoft YaHei UI", "PingFang SC", system-ui, sans-serif;
  --font-mono: "Cascadia Mono", "JetBrains Mono", ui-monospace, Consolas, monospace;
}

html, body, #root { height: 100%; margin: 0; padding: 0; font-family: var(--font-sans); }
body { font-size: var(--fs-12); line-height: 1.5; -webkit-font-smoothing: antialiased; }
body.window-main { background: var(--bg); color: var(--text); overflow: hidden; }
body.window-hud { background: transparent !important; overflow: hidden; user-select: none; }

.tabular-nums, .num { font-variant-numeric: tabular-nums; }
.font-mono-code { font-family: var(--font-mono); }
.label-caps { font-size: var(--fs-11); color: var(--text-3); letter-spacing: 0.02em; }

/* 表面 */
.surface-card, .card {
  background: var(--card);
  border: 1px solid var(--border);
  border-top-color: var(--border-top);
  border-radius: var(--r-lg);
}
.card-inset { background: var(--inset); border: 1px solid var(--border); border-radius: var(--r-md); }
.divide-x-line > * + * { border-left: 1px solid var(--border); }

/* 按钮 */
.btn {
  display: inline-flex; align-items: center; gap: 6px;
  height: 28px; padding: 0 10px; border-radius: var(--r-md);
  font-size: var(--fs-12); font-weight: 500; white-space: nowrap; cursor: pointer;
  border: 1px solid transparent; color: var(--text-2); background: transparent;
  transition: background var(--dur-1) var(--ease-out), color var(--dur-1) var(--ease-out),
    border-color var(--dur-1) var(--ease-out), transform var(--dur-1) var(--ease-out);
}
.btn:hover { background: var(--hover); color: var(--text); }
.btn:active { transform: scale(0.97); background: var(--press); }
.btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
.btn-sm { height: 24px; padding: 0 8px; font-size: var(--fs-11); }
.btn-icon { width: 28px; padding: 0; justify-content: center; }
.btn-secondary { background: var(--card); border-color: var(--border-strong); color: var(--text); }
.btn-secondary:hover { background: var(--card-hover); }
.btn-primary { background: var(--accent); color: var(--accent-fg); }
.btn-primary:hover { background: var(--accent-hover); color: var(--accent-fg); }
.btn-danger { color: var(--danger); }
.btn-danger:hover { background: var(--danger-soft); color: var(--danger); }
.btn[aria-pressed="true"] { background: var(--accent-soft); color: var(--accent); border-color: var(--accent-line); }

/* 分段控件 / 输入框 / 开关 / chip */
.seg { display: inline-flex; padding: 2px; gap: 2px; border-radius: var(--r-md); background: var(--inset); border: 1px solid var(--border); }
.seg > button { height: 24px; padding: 0 10px; border-radius: var(--r-sm); font-size: var(--fs-12); color: var(--text-3); cursor: pointer; transition: all var(--dur-1) var(--ease-out); }
.seg > button:hover { color: var(--text); }
.seg > button[aria-selected="true"] { background: var(--card); color: var(--text); box-shadow: 0 0 0 1px var(--border-top); }

.field { height: 28px; padding: 0 10px; border-radius: var(--r-md); background: var(--inset); border: 1px solid var(--border); color: var(--text); font-size: var(--fs-12); outline: none; transition: border-color var(--dur-1) var(--ease-out); }
.field::placeholder { color: var(--text-4); }
.field:focus-within, .field:focus { border-color: var(--accent-line); }

.switch { position: relative; width: 30px; height: 18px; border-radius: 999px; background: var(--border-strong); transition: background var(--dur-2) var(--ease-out); flex-shrink: 0; cursor: pointer; }
.switch::after { content: ""; position: absolute; top: 2px; left: 2px; width: 14px; height: 14px; border-radius: 999px; background: #fff; transition: transform var(--dur-2) var(--ease-out); box-shadow: 0 1px 2px rgba(0,0,0,.3); }
.switch[aria-checked="true"] { background: var(--accent); }
.switch[aria-checked="true"]::after { transform: translateX(12px); }

.chip { display: inline-flex; align-items: center; gap: 4px; height: 20px; padding: 0 6px; border-radius: var(--r-xs); font-size: var(--fs-11); color: var(--text-2); background: var(--inset); }
.chip-accent { color: var(--accent); background: var(--accent-soft); }

.kbd-badge { font-family: var(--font-mono); font-size: 10.5px; line-height: 16px; padding: 0 5px; border-radius: var(--r-xs); border: 1px solid var(--border); background: var(--inset); color: var(--text-3); }

/* 进度条 */
.meter { height: 4px; border-radius: 999px; background: var(--inset); overflow: hidden; }
.meter > i { display: block; height: 100%; border-radius: inherit; background: var(--ok); transition: width var(--dur-2) var(--ease-out); }

/* range 滑块 */
input[type="range"].range { appearance: none; height: 4px; border-radius: 999px; background: linear-gradient(to right, var(--accent) var(--pct, 0%), var(--border-strong) var(--pct, 0%)); cursor: pointer; }
input[type="range"].range::-webkit-slider-thumb { appearance: none; width: 12px; height: 12px; border-radius: 999px; background: var(--text); border: 2px solid var(--accent); }

/* 焦点 */
:focus-visible { outline: none; box-shadow: var(--ring); border-radius: var(--r-sm); }

/* 动效 */
@keyframes pulseDot { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
.dot-pulse { animation: pulseDot 1.8s ease-in-out infinite; }
@keyframes popIn { from { opacity: 0; transform: translateY(-4px) scale(0.985); } to { opacity: 1; transform: none; } }
.anim-pop { animation: popIn var(--dur-2) var(--ease-out); }
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
.anim-fade { animation: fadeIn var(--dur-2) var(--ease-out); }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 1ms !important; transition-duration: 1ms !important; }
}

::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 999px; }
```

**排版约定**
- 正文 12px/400，`text-fg-2`；卡片标题 13px/600，`text-fg`；元信息和标签 11px，`text-fg-3`；关键提示 15px/500；指标数字 20px/600；HUD 主数字 18px/600。所有数字都加 `.num`，阶段号、计数、坐标用 `font-mono-code`。
- 全站字重只用 400、500、600 三档，不用 `font-bold`。
- 强调色只用在：主按钮、当前选中项、达标状态、置信度。语义色只表达状态，不拿来装饰。徽章遵守“一块区域最多 1 个填充 chip”，其余用纯文字配 `text-fg-3`。

---

## 3. 壳层与逐页规格

### 3.0 全局 UI 原语：新建 `src/components/ui/`
| 文件 | 导出 | 说明 |
|---|---|---|
| `Button.tsx` | `Button({variant:'primary'\|'secondary'\|'ghost'\|'danger', size:'sm'\|'md', icon?, kbd?, pressed?})` | 映射到 `.btn*` 类；`pressed` 对应 `aria-pressed` |
| `Panel.tsx` | `Panel({title, meta?, actions?, children, className})` | 卡片头部高 36px：左边 13px/600 标题加 `meta`（11px，fg-3），右边放 actions；内容区 padding 12px |
| `Segmented.tsx` | `Segmented<T>({value, options:[T,label][], onChange})` | 用 `.seg` 类，`role="tablist"`，支持左右方向键切换 |
| `Switch.tsx` | `Switch({checked, onChange, disabled, label})` | `<button role="switch" aria-checked>`，替换所有原生 checkbox |
| `Stat.tsx` | `Stat({label, value, sub?, tone?})` | 指标单元 |
| `Meter.tsx` | `Meter({pct, tone})` | 用 `.meter` 类 |
| `EmptyState.tsx` | `EmptyState({title, hint?, action?})` | 单行标题加一行提示，高度不超过 96px |
| `Kbd.tsx` | `Kbd` | 用 `.kbd-badge` 类 |
| `Toast.tsx` | 从 App.tsx 抽出 | 位置：`top-12 right-4`（标题栏下方，避开日志抽屉），`role="status"`，加 `.anim-pop` |

新建 `src/utils/match.ts`：`getActivePlaneIdx(ms)`（**Home 和 HUD 共用同一套算法**：先看 `stage` 前缀，再用 `current_boss` 匹配兜底）、`clampPct`、`bondPct(b)`、`bondReached(b)`、`supportBonds(lineupModel)`。

### 3.1 Shell
- **App.tsx**：`<main>` 改为 `flex-1 overflow-y-auto`，里面再包一层 `mx-auto max-w-[1440px] px-5 py-4 space-y-3`。追加快捷键 `Ctrl+1..4` 切换页面（只改 App 的 keydown，store 用已有的 `setActiveTab`）。
- **TitleBar**（高 40px）：
  - 左侧：20px 品牌方块（accent-soft 底，“币”）+ “货币战争” 12px/600 + 赛季名（纯文字 11px fg-3，去掉 chip 底色）+ 状态胶囊（保留现有状态逻辑，样式改为圆点加文字，背景用 `*-soft`）。
  - 中间：命令面板入口，宽 224px，宽度 ≥md 时才显示。
  - 右侧控制组：`Button primary` 显示“开始/暂停/继续”，配 Play/Pause 图标和 `Kbd F7`；截图（Camera 图标）、悬浮窗（`PanelTopOpen` 图标，`pressed={hudVisible}`）、停止（Square 图标，`variant=danger`）这三个按钮在 <lg 时只显示图标，用 `title` 提示功能和快捷键。
  - 窗口控件：40×40；最小化和最大化悬停用 `var(--hover)`；关闭悬停用 `#c42b1c` 底加白字（Windows 惯例）。
- **SideRail**：宽 56px。图标 18px，下方文字 10px。选中态在左侧加 2px accent 竖条（absolute），图标变 accent 色，不铺底色。悬停用 `var(--hover)`，`title` 里写上 `Ctrl+N`。**删掉底部的连接圆点**（和标题栏胶囊重复）。主题按钮保留，改成 ghost 图标按钮。
- **GameGateBanner → 单条状态通知**（文件名不变，减少改动）：
  - 一次只显示优先级最高的一条：未连接后端 > 未检测到游戏 > 需要管理员权限 > 前台守护暂停。
  - 样式：高 36px 单行；左边 3px 语义色竖条，底色用 `*-soft`；图标、标题（12px/600）、说明（fg-2，单行截断，`title` 放全文）；右侧放动作按钮（`btn-sm`）。有多条状态时右侧追加 `+N` 文字。
  - **删掉文案里写死的端口号**，改成“正在连接本地服务…”。
- **LogDrawer**：
  - 收起时高 28px：左边是最新一条日志（按级别显示圆点），右边显示计数，例如“3 警告 · 1 错误”。
  - 展开时高 200px：用 `grid-template-rows: 0fr → 1fr` 做 240ms 的过渡。顶部工具栏放 `Segmented`（全部/警告/错误，只在前端过滤 `logs`）和“复制”按钮（`navigator.clipboard`）。
  - 每行布局为 `grid-cols-[64px_8px_1fr]`，依次是时间、级别圆点、消息。
- **CommandPalette**：
  - 尺寸：`max-w-lg`，`pt-[12vh]`。遮罩用 `rgba(0,0,0,.45)`，**去掉 blur**。面板用 `var(--raised)` 底加 `var(--shadow-pop)`，入场用 `.anim-pop`。
  - 分组：按命令 id 前缀在前端分成“操作 / 导航 / 外观”三组，用 11px fg-3 组标题，不改 registry 结构。
  - 右侧提示：hint 是 `F\d` 这种真实按键才用 `Kbd` 渲染，否则显示纯文字 fg-3。
  - 交互：选中项用 `scrollIntoView({block:'nearest'})` 跟随；匹配到的子串加 `text-accent` 高亮。
  - 无障碍：输入框 `role="combobox"`，列表 `role="listbox"`，选项 `aria-selected`。

### 3.2 HomePage 拆分：`src/pages/home/`
| 文件 | 职责 | 迁移来源 |
|---|---|---|
| `useLineupModel.ts` | 封装 `apiClient.getLineupModelStatus()` 5 秒轮询，依赖项保持 `[apiConnected, stage, current_boss]` 不变 | L14, L21-38 |
| `StatusStrip.tsx` | **一张卡里用竖细线分成 4 格**（`grid-cols-4 divide-x-line`）：节点（mono 20px 的阶段号 + 阶段名）、金币（数字 + 5 格利息条）、生命（数字 + Meter，HP≤30 时变 warn，≤15 时变 danger，旁边显示连胜）、人口（`x/y` + 备战席）。窄窗口时变 `grid-cols-2` | L85-158 |
| `DecisionPanel.tsx` | **首屏主角**。标题“当前决策”，右侧显示引擎状态文字（`engineStatus.text`）。正文 15px/500 显示 `action_hint`，最多 3 行。下方一行显示首领预警：有 `alerts` 时用 warn 竖条逐条列出，没有时显示 ok 色的“无特殊首领预警”。**删掉写死的首领名单** | L267-274, L477-519 |
| `LineupCard.tsx` | 标题“阵容推理”，meta 显示 `ONNX 就绪 · N 套攻略`（纯文字，就绪时前面加 ok 圆点）。内容：主攻羁绊（唯一的 `chip-accent`）+ 辅助羁绊（纯文字，用 `·` 分隔）；匹配攻略标题 + 置信度 Meter（accent 色）；如果 `active_guide_summary.carry_roles` 有值，显示“主 C：…”（已有字段）。`val_metrics` 收到卡片底部，一行 11px mono fg-3 | L360-475 |
| `PlaneTrack.tsx` | 奇遇伙伴 + 三位面三段步进条：当前位面加 accent 下划线并把文字调亮，其他位面用 fg-3。使用 `getActivePlaneIdx` | L276-308 |
| `BondList.tsx` | 羁绊行：名称 + `count/next` mono + Meter（达标用 accent，未达标用 fg-3 灰，**不再用绿色**） | L310-355 |
| `PreviewPanel.tsx` | 画面预览 + 工具（本地图片 / 保存截图 / 目录改成 3 个 `btn-icon`，带 title）。空状态改用 `EmptyState`，未连接和未检测两种情况**只显示一行**，详细说明交给顶部状态通知 | L160-264 |
| `RosterGrid.tsx` | 搜索框 + `Segmented` + 网格 `grid-cols-[repeat(auto-fill,minmax(150px,1fr))]`。单位卡：左侧 3px 费用色（改用 `var(--cost-N)`），星级用 mono accent | L523-605 |

**`HomePage.tsx` 只保留布局，不超过 60 行：**
```
xl(≥1280) 12 列：
row1  StatusStrip                                    col-span-12
row2  DecisionPanel  col-span-7   | LineupCard  col-span-5
row3  PreviewPanel   col-span-7   | PlaneTrack + BondList  col-span-5 (纵向 stack)
row4  RosterGrid                                     col-span-12
<1024 单列顺序：Status → Decision → Lineup → PlaneTrack → Bonds → Preview → Roster
```
不另外做“快捷控制”区块，因为启停、截图、HUD 开关已经在 TitleBar 里，重复放一份只会加噪音。

### 3.3 StrategyPage
- 左栏（col-span-5）`Panel title="高费留牌" meta="已选 N"`：网格 `auto-fill minmax(150px,1fr)`。选中态用 `accent-line` 边框 + 右上角 `Check` 图标 + 名称变 accent 色，**不铺满底色**；未选中时右侧不再显示“不锁”字样。费用用小色点表示。
- 右栏（col-span-7）`Panel`：标题旁放 `Segmented`（环境/策略/简称）；搜索框放进 actions 区；列表底部显示 `显示 40 / 总数`。
- 权重行：上面是标题 + 稀有度（纯文字 fg-3）+ tier（mono），右侧显示数值（3ch，tabular）；描述单行；下面用 `.range` 滑块，`--pct` 用 style 注入。**拖动时只更新本地状态，`onPointerUp` / `onKeyUp` 时再调 `updateWeight`**（还是同一个 store 方法）。
- 简称映射：两列行表格，删除按钮用 `btn-icon btn-danger`，平时隐藏，行悬停时才显示（`group-hover:opacity-100`）。

### 3.4 SettingsPage
单列，`max-w-[880px]`，做成“设置列表”：每一节是 `Panel`，每一行是 `grid-cols-[1fr_auto]`，左边标题 12px + 说明 11px fg-3，右边是控件。分节如下：
1. **外观**：主题 `Segmented`（深色/浅色）。
2. **悬浮窗**：两个 `Switch`（auto_show_hud、hud_shop_highlight）。
3. **快捷键**：只读的 `Kbd` 列表；紧急停止那一行标题用 danger 色。
4. **权限与安全**：管理员状态 + 重启按钮；自动提权 `Switch`。“前台守护 / 游戏关闭自动退出 / 关闭即退出”改为带 `Lock` 图标的只读文字行（fg-3），**不要做成开关的样子**。
5. **游戏检测**：`gameStatus.message` + 已有的 pid、窗口尺寸（mono）+ 重新检测按钮。
6. **引擎（为 cw-core 预留）**：新建 `src/pages/settings/EngineSection.tsx`。只展示**现在已经有的字段**：`engineStatus.state/text/dry_run/block_reason`，以及 lineup 模型的 `model_type/exported_at/val_metrics`（复用 `useLineupModel`）。组件内部接收 `rows: {label, value, tone}[]`，以后 Rust 端出了截屏后端、推理延迟等真实 API，只需要追加行。**现在不渲染任何占位假数据。**
7. **数据**：导出、导入；“恢复默认”做成两段确认：第一次点击后按钮文字变成“再次点击确认”，变成 danger 实底，3 秒后自动复原。
8. **扩展**：有扩展时才显示。

### 3.5 ReportPage
- 左栏：两个道具开关改成 `Switch` 行。阵容码：`field` 输入框（mono）+ 右侧“生成并复制”（primary sm）和“解析”（secondary sm）；解析结果放在 `card-inset` 里，mono 11px fg-2，不再整段用绿色。
- 右栏 `Panel title="本局金币走势"`，actions 放三个 ghost 按钮（HTML / JSON / 目录）。
- 折线图：加 Y 轴刻度（0 / max/2 / max，11px fg-3）、X 轴节点标签（`gold_history[i].stage`，超过 8 个时隔一个显示）；最后一个点画实心圆并标出数值；折线下方用 `accent-soft` 做面积填充。图表高度 200px，SVG 用 `preserveAspectRatio="none"`，文字放在 HTML 层叠加，避免被拉伸变形。

### 3.6 HudOverlayPage（游戏内 HUD）
**原则**：一眼能读完；没有边框套边框；永远深色；不跟随主题。
- **容器**：`--hud-bg` 实色半透明，1px `--hud-line` 描边，`--r-xl` 圆角，padding 12px。**删掉渐变、金色描边、`backdrop-filter` 和 `shadow-2xl`**（透明窗口里没效果还耗性能，阴影也会被 p-1.5 裁掉）。所有文字加 `text-shadow: var(--hud-shadow-text)`，保证在亮色游戏场景上也看得清。
- **纵向固定行高**（每行都设 `min-h`，不用 `justify-between`，杜绝跳动）：
  1. **Header 20px**：状态圆点（只在运行中闪烁）+ 状态文字 11px `--hud-text-2`；右侧是阶段号（mono 13px/600 `--hud-accent`）+ `R{n}`（hud-text-3）。去掉“货币战争”品牌字样。
  2. **决策行**（最重要）：左边 2px 状态色竖条 + `action_hint` 13px/500 `--hud-text`，最多 2 行，`min-h:40px`。非管理员、未置顶这类**告警直接替换这一行的内容**（换 danger/warn 竖条和短句“需管理员权限 · 请在主窗口处理”），不再额外加一行。
  3. **指标行**：一行三格，用细竖线分隔，**不加框**。金币 18px `--hud-accent` + `+利息`；生命 18px `--hud-ok`（≤30 变 warn，≤15 变 danger），下方 2px meter；人口 `x/y` 18px + 11px 的备战席。
  4. **位面行**：伙伴名（11px）+ 三段 `位面·首领`，当前位面文字用 `--hud-text` 并加 1px accent 下划线，其他用 hud-text-3。复用 `getActivePlaneIdx`。
  5. **羁绊行**：最多 3 个，纯文字 mono 11px，`名称 3/5`，用 `·` 分隔，达标的用 `--hud-accent`，不用 chip 底色。
  6. **推荐行**（`hud_shop_highlight` 开启且有内容时才显示）：前缀“买”（hud-accent 11px/600）+ 最多 3 个名称。
  7. **快捷键脚注**：**只在空闲或暂停时显示**，运行中隐藏。
- **防误触**：根节点保留 `pointer-events-none select-none`，HUD 里**不放任何按钮和 hover 样式**，所有交互通过主窗口或快捷键完成。数值变化只做 180ms 的颜色过渡，不做位移动画；挂载时用 `.anim-fade`。
- 颜色**全部改成 `var(--hud-*)`**，组件里不再出现 hex。

---

## 4. 分步施工清单

### P0 · 基础与核心页面（必须先完成）
1. **`src/index.css`**：用第 2 节的代码整体替换。
   - 验收：`npm run build` 通过；不改任何组件时，两套主题下现有页面显示正常（旧变量都还在）。
2. **新建 `src/components/ui/{Button,Panel,Segmented,Switch,Stat,Meter,EmptyState,Kbd,Toast}.tsx`** 和 **`src/utils/match.ts`**。
   - 验收：Tab 键遍历时，每个可交互元素都有焦点环；按钮按下有缩放反馈。
3. **拆分 HomePage**：新建 `src/pages/home/{useLineupModel.ts,StatusStrip,DecisionPanel,LineupCard,PlaneTrack,BondList,PreviewPanel,RosterGrid}.tsx`，`HomePage.tsx` 只保留布局。
   - 验收：所有数据字段和轮询频率与改前一致；1280px 宽时 Decision 和 Lineup 都在首屏内；960px 宽时单列且没有横向滚动条；整个 home 目录没有 hex 颜色和 `accent-amber`。
4. **重写 `HudOverlayPage.tsx`**（按 3.6）。
   - 验收：数值从个位数变到三位数时布局不跳；亮场景截图中所有文字都清晰可读；根节点 `pointer-events-none`；文件里没有 hex 颜色；和主页高亮的当前位面一致。

### P1 · 壳层
5. `TitleBar.tsx`、`SideRail.tsx`：按 3.1 改造，并在 `App.tsx` 加 `Ctrl+1..4`、`max-w` 容器和 Toast 组件。
   - 验收：窗口宽 900px 时标题栏不溢出、不换行；关闭按钮悬停为红色；深色主题下窗口按钮悬停可见。
6. `GameGateBanner.tsx`：改成单条优先级通知。
   - 验收：同时满足多个状态时只显示一条加 `+N`；文案里没有端口号。
7. `LogDrawer.tsx`、`CommandPalette.tsx`：按 3.1 改造。
   - 验收：日志级别过滤和复制可用；抽屉展开时 Toast 不被遮挡；命令面板可以用方向键加 Enter 完成全部操作，选中项自动滚动到可见区域，Esc 能关闭。

### P2 · 次级页面
8. `StrategyPage.tsx`：滑块改为拖动结束后再提交，加截断计数，换成 Segmented/Panel。
   - 验收：拖动一次滑块只调用一次 `updateWeight`。
9. `SettingsPage.tsx` + 新建 `src/pages/settings/EngineSection.tsx`。
   - 验收：没有原生 checkbox；只读项不像开关；EngineSection 只展示已有字段；恢复默认需要点两次。
10. `ReportPage.tsx`：开关、阵容码、带坐标轴的图表。
    - 验收：0、1、2 个以及超过 20 个数据点时都能正常显示。

### 每一步的通用验收（零回归）
- `npm run build`（`tsc --noEmit`）通过。
- `git diff --stat src/services src/store src/types` **必须为空**。
- 深色和浅色主题逐页检查，浅色下没有看不清的文字。
- 窗口宽度 900、1280、1600 三档逐页检查。
- F7/F8/F9、Shift+Esc、Ctrl+K、Ctrl+1..4 都可用；所有按钮都有悬停、按下和焦点反馈。
- `rg "#[0-9a-fA-F]{3,6}" src/pages src/components` 只允许命中 `index.css`，以及 TitleBar 关闭按钮的 `#c42b1c`。
