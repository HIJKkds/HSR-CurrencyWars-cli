# tests/ —— 分层测试套件

> 默认活跃套件（96 项，另有 6 项 `tests/slow/` 默认跳过，共 102 项发现用例）不依赖游戏窗口、不依赖 A:\StarRailAutoChess\YOLO 模型权重、不需要网络，在 `unittest` 下约 6~9 秒跑完。

## 目录结构

```text
tests/
├── support/       fakes.py（假执行器/识别器/WGC）、builders.py（数据构造）、
│                  case.py（共享基类）、reference.py（旧实现对照基线）
├── unit/          纯函数与算法 (52 项)：别名/商店/装备/守卫/设置/模糊匹配/配置几何
├── integration/   多模块协同 (17 项)：状态机节点干跑、Web API 与路由、Web 并发
├── contract/      公开符号与签名 (9 项)：表驱动验证对外导出，不加载模型
├── perf/          性能与资源回归 (18 项)：捕获生命周期、Runner 启停、取框计数、
│                  标注像素等价、Web 线程
└── slow/          真实模型冒烟：默认跳过，需环境变量 `RUN_SLOW_TESTS=1` 开启
```

## 运行方式

默认（推荐，项目内置 `A:\StarRailAutoChess\YOLO\.venv` 直接支持 `unittest`）：

```powershell
python -m unittest discover -s tests -t . -p "test_*.py" -v
```

单个模块 / 单个用例：

```powershell
python -m unittest tests.unit.test_fuzzy_matcher -v
python -m unittest tests.perf.test_capture_lifecycle.TestCaptureLifecycle.test_start_stop_cycle -v
```

GUI 构建测试（需要图形显示，会短暂创建隐藏窗口）：

```powershell
$env:RUN_GUI_TESTS = "1"
python -m unittest tests.slow.test_gui_build -v
```

真实模型冒烟（需要 A:\StarRailAutoChess\YOLO 权重，耗时数秒）：

```powershell
$env:RUN_SLOW_TESTS = "1"
python -m unittest tests.slow.test_models_smoke -v
```

注：项目统一解释器 `A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe` 已内置 `pytest` 与 `PyQt6`（markers 见 [`pytest.ini`](../pytest.ini)），可直接执行以下 pytest 命令：

```powershell
pip install -r requirements-dev.txt
pytest -m "not slow and not gui"
pytest tests/perf -v
```

## 约定

1. **默认用例不碰真实 IO**：文件写临时目录、网络不访问、模型用 Fake 替代。
2. **等价性测试用"新旧对照"**，不写死像素/分数（见 tests/support/reference.py）。
3. **不写硬编码数据条数**：数据相关断言从当前 manifest 推导。
4. **假对象用最小鸭子类型**，可选参数一律 **kwargs 吞掉，接口演进不牵连全部用例。
5. 需要真实资产的用例放 tests/slow/，并用环境变量 + skipUnless 双重保护。
