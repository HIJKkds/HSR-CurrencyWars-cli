# cw_sim —— 独立货币战争仿真框架（零外部依赖）

`cw_sim/` 是一个**完全自包含**的《崩坏：星穹铁道》货币战争 S2 无头仿真器：
纯 Python 标准库、单核可跑数十局/秒，用于策略搜索、DNA 进化、A/B 实验与训练数据导出。
运行期**不 import** `autochess`、`core.*`、`torch`、`cv2`、`numpy`，只读取本目录 `data/*.json`。

---

## 1. 目录结构

```
cw_sim/
├── __init__.py            # 公共导出（Env / 战斗模型 / 智能体 / 批量入口）
├── schemas.py             # 数据契约（CharacterSpec / SimUnit / SimConfig / Trace / Summary）
├── data_loader.py         # 只读 data/*.json，强制经济硬性不变量（Lv3 / 连胜 / 利息 / 卡池 / 人口=等级）
├── card_pool.py           # 公共 9 张卡池 + BWIKI Lv1~Lv10 刷新概率 + 晶矿异步掉落
├── effect_parser.py       # 环境/策略/光环/词缀/奇遇 文本 → 结构化效果（可审计覆盖率）
├── nodes.py               # 基础晶矿球 + 全 9 类节点（env/strategy/supply/encounter/tea/chimera/halo/boss）
├── environment.py         # StandaloneCurrencyWarEnv：回合主循环、经济结算、合成/装备/扳手/锁店
├── combat_model.py        # 双轴（DPS/EHP）+ 倒计时行动值战斗结算（代理 2）
├── agents.py              # 可进化 DNA 启发式智能体 + 随机基线（代理 2）
├── self_play.py           # 批量自博弈 / A/B 配对 / DNA 进化 / JSONL 导出（代理 2）
├── calibrator.py          # 社区 A8 SSS 样本校准（代理 2）
├── cli.py                 # 命令行入口（代理 2）
├── guide_prior.py         # 攻略结构先验（结构 / PMI 权重）构建与查询
├── run_discovery_benchmark.py # S2 高胜率阵容发掘训练启动脚本
├── rust_bridge.py         # 可选 Rust 加速后端（cw_sim_fast）编译与常驻 worker 桥接
├── sync_data.py           # 【离线】数据同步打包工具，唯一允许读取 ../autochess/data 的脚本
├── data/                  # 自包含数据快照（11 个数据 json + meta.json 清单）
├── outputs/               # 自博弈 / 发掘产物（仅保留在用模型，见 outputs/README.md）
└── tests/
    └── test_cw_sim.py           # 基础框架 / 战斗校准 / 自博弈 / 机制边界回归测试
```

### data/ 数据快照

| 文件 | 内容 |
| --- | --- |
| `characters.json` | 61 名 S2 角色（费用/羁绊/站位/职责/推荐装） |
| `bonds.json` | 29 条羁绊（激活档位/成员/分类） |
| `equipment.json` | 8 散件 / 36 成装配方 / 21 星徽 / 179 图鉴 |
| `economy_tables.json` | 经验表、基础收入、连胜、利息、卖价表 + `hard_rules` |
| `shop_odds.json` | Lv1~Lv10 刷卡概率、卡池默认 9 张（5 费）、人口表、晶矿独立标记（分费上限见 `card_pool.DEFAULT_COPIES_BY_COST`） |
| `stage_flow.json` | 23 节点（1-1 → 3-7）流程与弹窗触发、掉落区间 |
| `combat_benchmark.json` | 难度档位、敌方战力曲线、掉血规则、光环/词缀数值 |
| `affixes.json` | 53 条真实敌人词缀（含 params） |
| `modals.json` | 72 环境 / 304 策略 / 82 光环 / 茶歇 / 奇美拉 / 补给 / 遭遇配置 |
| `community_samples.json` | 社区 A8 SSS 阵容样本（校准用） |
| `guide_structure_prior.json` | 攻略结构先验（羁绊 / 阵容 / PMI 权重，`guide_prior` 读取） |
| `meta.json` | 数据包清单（文件字节数 + 生成时间，`sync_data` 重新生成） |

---

## 2. 硬性机制（运行期强制，不随数据变动）

| 规则 | 实现位置 |
| --- | --- |
| 初始等级 **Lv3**，人口 = 等级 | `data_loader` / `environment.max_pop` |
| 连胜奖励 `1→+1 / 2→+2 / ≥3→+3`，战败重置，**无连败奖励** | `environment.compute_win_streak_bonus` |
| 利息每 10 金 +1，上限 +5（可被 `interest_cap_delta` 修正） | `environment.compute_interest` |
| 分费卡池 **24/20/16/11/9 张**（1/2/3/4/5 费，5 费严格 9 张），3 合 1 级联 1★→2★→3★，卖出按星级折返 | `card_pool` / `environment._try_merge_stars` |
| **晶矿掉落与未刷新商店异步独立**（双向场景均成立） | `card_pool.draw_crystal_hero` |
| 3★ 角色不再进入商店池 / 晶矿池 | `card_pool` `three_star_roles` |
| 装备 2 合 1 自动合成，溢出/卸下装备**必回背包**（满包不丢失） | `environment._overflow_items` |
| 拆装扳手把目标单位全部装备一次卸回背包并清空星徽羁绊 | `environment.use_wrench_detach` |
| 锁店：本节点不自动刷新，结算后自动解锁 | `environment.lock_shop` / `step_round` |

---

## 3. 数据同步（唯一允许触达 autochess 的入口）

`sync_data.py` 是**离线**打包工具，只在数据更新时运行；运行期模块完全不依赖它。

```bash
# 重新生成 cw_sim/data/*.json（读取 ../autochess/data，只读不写）
python cw_sim/sync_data.py

# 只校验已有快照：字段完整度 + 经济/卡池硬性不变量
python cw_sim/sync_data.py --check
```

`--check` 会额外校验：`initial_level == 3`、连胜表 `{1:1,2:2,3:3}`、`loss_streak_bonus is null`、
利息 `(10,1,5)`、`default_copies_per_card == 9`、`crystal_drop_independent_of_shop`、人口 = 等级。

> 指纹（`meta.json` 里的 `generated_sha256` / `source_sha256`）对 `.json/.yaml/.yml/.md/.txt` 文本文件
> 先做 `\r\n → \n` 归一化再计算 SHA256，因此 Windows CRLF 检出不会误报漂移，而内容真实变更仍会
> 触发 `fingerprint_mismatch`；修改源数据后重新运行 `python -m cw_sim.sync_data` 刷新清单即可。

> 数据快照中的 `population_by_level` 原为 estimated（1→3, 2→3, 3→4…），与 `hard_rules.population_equals_level`
> 冲突；已按用户确认规则强制为「人口 = 等级」，并写入 `population_by_level_source`。

---

## 4. 命令行（`python -m cw_sim.cli <command>`）

所有命令输出 JSON；在仓库根目录 `A:\StarRailAutoChess` 下执行。

### 4.1 `calibrate` —— 用社区 A8 SSS 样本校准战斗公式

```bash
python -m cw_sim.cli calibrate
```

### 4.2 `bench` —— 批量蒙特卡洛自博弈评测

```bash
python -m cw_sim.cli bench --episodes 100 --seed 42 --difficulty A8_20
python -m cw_sim.cli bench --episodes 200 --adventure 绯绯狐 --affix 融资危机 --affix 开局不利
python -m cw_sim.cli bench --episodes 100 --random     # 随机基线对照
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--episodes` | 100 | 局数 |
| `--seed` | 42 | 起始种子（逐局 +1） |
| `--difficulty` | A8_20 | `standard` / `A8_18` / `A8_20` 等档位 |
| `--adventure` | 无 | 奇遇伙伴名 |
| `--affix` | 空 | 可重复，敌人词缀名 |
| `--random` | 关 | 使用随机基线智能体 |

### 4.3 `ab` —— 同种子配对参数 A/B 实验

```bash
python -m cw_sim.cli ab --episodes 100 --param buy_threshold --vals 100 120
python -m cw_sim.cli ab --param roll_aggressiveness --vals 0.4 0.75
```

### 4.4 `evolve` —— 策略 DNA 进化迭代

```bash
python -m cw_sim.cli evolve --generations 4 --pop 6 --episodes 30 --out cw_sim/outputs/evolve.json
```

### 4.5 `export` —— 导出自博弈 JSONL 训练轨迹

```bash
python -m cw_sim.cli export --episodes 50 --min-hp 60 --out cw_sim/outputs/trajectories.jsonl
```

---

## 5. Rust 加速后端（可选，`cw_sim_fast`）

`cw_sim/rust_bridge.py` 把 `cw-core` 的原生仿真内核 `cw_sim_fast` 桥接成透明加速层；
二进制缺失时自动退回纯 Python 实现，数据契约与输出结构保持一致。

```bash
# 1) 编译（在 cw-core/ 目录下；产物 target/release/cw_sim_fast[.exe]）
cargo build --release --bin cw_sim_fast --no-default-features

# 2) 选择后端：auto（默认，有二进制就走 Rust）/ rust（强制，缺失即报错）/ python（强制纯 Python）
$env:CW_SIM_BACKEND = "rust"      # PowerShell；Linux/macOS 用 CW_SIM_BACKEND=rust

# 3) 可选：自定义二进制路径与单次请求超时（秒）
$env:CW_SIM_FAST_BIN = "D:\builds\cw_sim_fast.exe"
$env:CW_SIM_FAST_TIMEOUT_S = "300"
```

> `CW_SIM_BACKEND` 由 `self_play.run_batch` 读取（`cli.py` 的 bench / ab / evolve 都走该入口）；
> `rust_bridge.py` 自身读取 `CW_SIM_FAST_BIN` / `CW_SIM_FAST_TIMEOUT_S` 并负责常驻 worker 生命周期。

- **常驻 worker（`cw_sim_fast --serve`）**：每个编译后的 bundle 复用一条常驻进程 —— 第 1 行写入
  `CompiledBundle` JSON，之后每次 `run_job` 只写一行 `BatchJob`、读一行 `BatchResponse`，
  省掉逐批次的进程启动与 bundle 解析开销。
- **稳定性约束**：子进程 stderr 由 daemon 线程持续排空且只保留最近 4 KB 尾部（避免 Windows 4 KB
  管道写满死锁），失败时该尾部会拼进 `RuntimeError`；响应读取带超时保护，超过管道缓冲区的请求帧
  改由带超时的后台写线程发送（小帧内联），因此 worker 卡死也不会让调用方永久阻塞在 stdin 写入上；
  `--serve` 若返回 `{"error": ...}` 会显式抛出；关闭时 `kill()` 后仍 `wait(timeout=2.0)` 回收句柄，
  且 stdin 关闭放到后台线程，避免与卡住的写线程互相等待。
- **64 位掩码上限**：Rust 用 `u64` 位图存放羁绊/角色成员，因此 `compile_bundle` 在编译阶段即校验
  `len(bond_names) <= 64`、`len(char_names) <= 64`，超限直接抛 `ValueError`，不让 Rust 侧静默溢出。

---

## 6. 测试

```bash
python -m unittest cw_sim.tests.test_cw_sim -v            # 框架 / 机制守恒 / 校准 / 回归测试
python -m pytest -q cw_sim/tests/test_cw_sim.py          # 同一套用例（pytest 运行器）
```

---

## 7. 快速上手

```python
from cw_sim import SimConfig, HeuristicSelfPlayAgent, StandaloneCurrencyWarEnv

env = StandaloneCurrencyWarEnv(SimConfig(seed=42, difficulty="A8_20"))
summary = env.run_episode(HeuristicSelfPlayAgent())
print(summary.rank_grade, summary.final_stage, summary.final_hp, summary.main_bond)
```

更多机制细节与审核结论见 [`REVIEW_MECHANICS.md`](./REVIEW_MECHANICS.md)、战斗公式见
[`COMBAT_FORMULA.md`](./COMBAT_FORMULA.md)。

