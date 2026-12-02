# tests/ —— 分层测试套件

> 默认活跃套件不依赖游戏窗口、不依赖 `YOLO/` 模型权重、不访问网络；整套 `unit + contract` 用 `pytest -q` 约 4~5 分钟跑完。

## 目录结构

```text
tests/
├── support/       fakes.py（假执行器/识别器/WGC）、builders.py（数据构造）、
│                  case.py（共享基类）、reference.py（旧实现对照基线）
├── unit/          纯函数、算法与状态机/策略回归（主体套件）
├── integration/   多模块协同：状态机节点干跑、Web 与桌面端 API / 路由
├── contract/      公开符号与签名：表驱动验证对外导出，不加载模型
├── perf/          性能与资源回归：捕获生命周期、Runner 启停、取框计数、
│                  标注像素等价、Web 线程
└── slow/          真实模型冒烟：默认跳过，需环境变量 `RUN_SLOW_TESTS=1` 开启
```

## 运行方式

统一使用项目固定解释器 `A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe`（已内置 `pytest`），在**仓库根目录**执行：

```powershell
# 主套件（unit + contract）
A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m pytest autochess/tests/unit autochess/tests/contract -q

# 全部默认套件
A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m pytest autochess/tests -q

# 单个文件 / 单个用例
A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m pytest autochess/tests/unit/test_policy_shop.py -v
A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m pytest "autochess/tests/unit/test_policy_shop.py::TestPolicyShop::test_cost_to_base_score_gradient_restored" -v
```

真实模型冒烟（需要 `YOLO/` 权重，耗时数秒）：

```powershell
$env:RUN_SLOW_TESTS = "1"
A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe -m pytest autochess/tests/slow -v
```

用例标记见 [`pytest.ini`](../pytest.ini)（`unit` / `contract` / `integration` / `perf` / `slow`），`-m "not slow"` 可跳过需要真实资产的用例。

## 约定

1. **默认用例不碰真实 IO**：文件写临时目录、网络不访问、模型用 Fake 替代。
2. **等价性测试用"新旧对照"**，不写死像素/分数（见 `tests/support/reference.py`）。
3. **不写硬编码数据条数**：数据相关断言从当前 manifest 推导。
4. **假对象用最小鸭子类型**，可选参数一律 `**kwargs` 吞掉，接口演进不牵连全部用例。
5. 需要真实资产的用例放 `tests/slow/`，并用环境变量 + `skipUnless` 双重保护。
