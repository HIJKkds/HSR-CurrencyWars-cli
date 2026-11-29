# ArcFace v2 重训、64×64 空槽头与 Open-Set 实机校准交接手册

> **对应审计项**：[`PROJECT_FULL_AUDIT_AND_RUST_ROADMAP_20261129.md`](<A:/StarRailAutoChess/docs/PROJECT_FULL_AUDIT_AND_RUST_ROADMAP_20261129.md>) **P0-2**（BUG-METRIC-01 + BUG-METRIC-02 + §3.2）  
> **生产权重保护**：当前线上 `YOLO/deep_metric/models/arcface_slot_classifier.onnx`（v1 179 类）保持原样未修改；全部重训、校准产物默认写入候选目录 `YOLO/deep_metric/runs/arcface_v2_candidate/`，仅在验收通过并显式执行 `--promote-to-prod` / `--promote-only` 时才会备份并原子替换生产模型。

---

## 1. v2 架构升级与运行时向下兼容说明

| 模块 | v1 线上基线 | v2 升级能力 | 向下兼容机制 |
| :--- | :--- | :--- | :--- |
| **闭集类目** | 179 类（含 `empty`；`jjwzx`/`jywzx` 被排除） | `specials` 独立闭集切片（武装箱/星徽盲袋/聘用书）+ 拆出 `empty` | `arcface_onnx.py` 与 `load_or_build_taxonomy` 同时支持含 `empty` 的 v1 meta 与含 `specials` 的 v2 meta |
| **ArcFace 头** | 单中心 `K=1`，固定 `m=0.35` | **Sub-center `K=3`**（`max_k cos`）+ **AdaFace** 质量自适应 margin | `ArcFaceSlotNet` 默认 `sub_centers=1, adaface=False`，老 ckpt `--export-only` 自动识别权重维度 |
| **空槽判别** | 与 178 类混在同一次闭集 Softmax | 独立 **64×64 轻量二分类头 `empty_slot_head.onnx`**（8,802 参数，CPU b1 `0.076ms` / b10 `0.166ms`） | `arcface_onnx.py` 检测到同目录存在 `empty_slot_head.onnx` 时自动启用；缺失时无缝回退 |
| **置信校准** | 硬编码 `[0.88, 0.995]` 分段映射 | **Open-Set 逻辑回归校准** `p_in = sigmoid(a*cos_1 + b*cos_gap + c*log(p_1) + d)` + 三级决策 `accept`/`uncertain`/`reject` | 已彻底废除硬映射；未加载校准文件时按原始 `cos_top1`/`cos_gap`/`softmax_prob` 分级决策 |
| **推理批处理** | 按槽位类型分桶最多 3 次 `session.run` | 全槽位（含 ITEM 变体）打包 **1 次 `classify_batch_mixed` Batch Forward** + GPU/DML `IOBinding` | 缺失 `classify_batch_mixed` 的测试桩自动回退 `classify()` |
| **多原型库** | 无 | 训练后导出 **k-center (`K=4`) 多原型** `arcface_prototypes.npz` | 可选产物，存在即随同晋升 |

---

## 2. 训练前素材检查（补齐其余 `specials` 图标）

当前仓库中已有 `YOLO/deep_metric/gallery/characters_low/jjwzx.png`（进阶武装箱）与 `jywzx.png`（简易武装箱），`build_taxonomy(exclude_empty_from_closed_set=True)` 实测已自动编入 `180` 类（61 角色 + 106 装备 + 11 伙伴 + 2 specials，外加 14 张空槽视角池）。

若需将星徽盲袋与 1~5 费聘用书等其余可点击物一并纳入 `specials` 闭集，请在开始重训前把对应截图裁切（命名需与 `character_alias.json` 一致）放入 **`YOLO/deep_metric/gallery/specials/`**：

- `xhmd.png`（星徽秘典/盲袋）
- `1fpys.png` ~ `5fpys.png`（1~5 费聘用书）
- `tqwzx.png`（特权武装箱）、`ahajywzx.png`（阿哈·简易武装箱）

校验账本（只写候选目录，不修改生产 `models/class_index.json`）：

```powershell
$py = "A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
cd A:\StarRailAutoChess\YOLO\deep_metric
& $py arcface_taxonomy.py --out runs\arcface_v2_candidate\class_index.json
```

---

## 3. GPU 全量重训命令（Sub-center K=3 + AdaFace + 64×64 空槽头 + K=4 多原型）

以下命令在 RTX 4070（或任意 CUDA GPU）上执行全量训练，所有产物均输出到 `YOLO/deep_metric/runs/arcface_v2_candidate/`：

```powershell
$py = "A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
cd A:\StarRailAutoChess\YOLO\deep_metric

& $py train_arcface_classifier.py `
  --backbone mobilenet_v3_large `
  --size 192 `
  --embed-dim 256 `
  --sub-centers 3 `
  --adaface `
  --exclude-empty `
  --steps 24000 `
  --batch 48 `
  --workers 8 `
  --prefetch 2 `
  --val-every 1000 `
  --val-heldout-every 2000 `
  --freeze-blocks 2 `
  --train-empty-head `
  --empty-size 64 `
  --empty-steps 2000 `
  --empty-batch 64 `
  --proto-k 4 `
  --proto-samples 24 `
  --tag arcface_v2_candidate `
  --out-dir runs\arcface_v2_candidate
```

### 仅重训 / 调试 64×64 空槽二分类头（秒级完成）

```powershell
& $py train_arcface_classifier.py `
  --empty-head-only `
  --empty-size 64 `
  --empty-steps 2000 `
  --empty-batch 64 `
  --workers 4 `
  --tag arcface_v2_candidate `
  --out-dir runs\arcface_v2_candidate
```

### 从已有 `.pt` 重新导出候选 ONNX 与 K=4 多原型

```powershell
& $py train_arcface_classifier.py `
  --export-only runs\arcface_v2_candidate\best.pt `
  --train-empty-head `
  --proto-k 4 `
  --out-dir runs\arcface_v2_candidate
```

---

## 4. 实机 Open-Set 逻辑回归校准拟合命令

准备两类实机留出切片目录（建议每类至少 100~300 张）：
- `--in-dir`：实机对局留出的真实英雄/装备/specials 槽位切片（`slot_bench` / `slot_front` / `slot_shop` / `slot_item`）；
- `--ood-dir`：非闭集弹窗/投资策略文字卡/战斗结算卡片/空白误检切片。

运行校准拟合并同步更新候选 `arcface_slot_classifier_meta.json`：

```powershell
$py = "A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
cd A:\StarRailAutoChess\YOLO\deep_metric

& $py fit_openset_calibration.py `
  --onnx runs\arcface_v2_candidate\arcface_slot_classifier.onnx `
  --meta runs\arcface_v2_candidate\arcface_slot_classifier_meta.json `
  --in-dir A:\StarRailAutoChess\autochess\captures\calib_in_domain `
  --ood-dir A:\StarRailAutoChess\autochess\captures\calib_ood_modals `
  --use-heldout `
  --out runs\arcface_v2_candidate\arcface_calibration.json `
  --update-meta
```

> 注：若 `--in-dir` 暂未准备完备，可先省略 `--in-dir` 仅加 `--use-heldout` 验证脚本跑通；**正式上线晋升前必须使用真实实机留出帧 + 真实 OOD 弹窗帧完成拟合**。

---

## 5. 上线验收指标门禁（必须全部达标方可晋升）

| 验收项 | 门禁要求 | 检验方式 |
| :--- | :--- | :--- |
| **真实留出 Top-1** | `val_heldout_top1 >= 0.99` | 查看 `runs/arcface_v2_candidate/arcface_slot_classifier_meta.json` `metrics` |
| **极端压测 Top-1** | `val_stress_top1 >= 0.985` | 同上 |
| **64×64 空槽头精度与延迟** | `val_acc >= 0.995` 且 `cpu_b1_ms <= 0.30 ms` | 查看 `empty_slot_head_meta.json` |
| **Open-Set 校准误差** | `ECE <= 0.05` 且 `AUROC >= 0.97` | 查看 `fit_openset_calibration.py` 输出与 `arcface_calibration.json` |
| **数值一致性** | `torch_vs_ort_cpu_logits < 1e-4` | 查看 `arcface_slot_classifier_meta.json` `numeric_check` |
| **specials 隔离与实机截图回归** | `jjwzx`/`jywzx` 命中 `category='specials'` 且 `is_clickable_box=True`；`shot_0020` 全对 | 用候选模型跑单测（见下） |

候选单图/目录快速冒烟自检：

```powershell
& $py -c "from arcface_onnx import ArcFaceSlotClassifier; clf = ArcFaceSlotClassifier('runs/arcface_v2_candidate/arcface_slot_classifier.onnx', 'runs/arcface_v2_candidate/arcface_slot_classifier_meta.json'); print('specials=', clf.slices.get('specials'), 'empty_head=', clf.empty_sess is not None, 'calib=', clf.calibration_params)"
```

---

## 6. 原子晋升生产与一键回滚

### 6.1 晋升生产（先自动备份原权重至 `models/backups/<YYYYMMDD_HHMMSS>/`）

```powershell
$py = "A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
cd A:\StarRailAutoChess\YOLO\deep_metric

& $py train_arcface_classifier.py --promote-only runs\arcface_v2_candidate
```

晋升后立即跑完整回归：

```powershell
cd A:\StarRailAutoChess\autochess
& $py -m pytest -q tests/unit/test_p0_arcface_v2_and_calibration.py tests/unit/test_arcface_runtime_integration.py tests/unit/test_structural_priors_and_temporal_lock.py tests/unit/test_vision_safety_fixes_20261129.py tests/unit/test_p1_vision_and_tools.py tests/contract
```

### 6.2 紧急回滚（恢复到最近一次备份）

```powershell
$bak = Get-ChildItem A:\StarRailAutoChess\YOLO\deep_metric\models\backups | Sort-Object Name -Descending | Select-Object -First 1
Copy-Item -Force "$($bak.FullName)\*" A:\StarRailAutoChess\YOLO\deep_metric\models\
# 若回滚回 v1 (无空槽头与校准文件), 需同时清理 v2 伴随文件以免误混用:
Remove-Item -ErrorAction SilentlyContinue A:\StarRailAutoChess\YOLO\deep_metric\models\empty_slot_head.onnx, A:\StarRailAutoChess\YOLO\deep_metric\models\empty_slot_head_meta.json, A:\StarRailAutoChess\YOLO\deep_metric\models\arcface_calibration.json, A:\StarRailAutoChess\YOLO\deep_metric\models\arcface_prototypes.npz
```
