# tests/ — 回归与契约测试套件

> 默认测试套件**不依赖游戏窗口、不依赖 `YOLO/` 模型权重、不访问网络**，可在 Windows 与 Linux CI 环境下数秒内跑完。

## 目录结构

```text
autochess/tests/
├── conftest.py               路径注入、pytest 标记与非 Windows 平台 ctypes 轻量桩
├── test_smoke.py             全栈契约与冒烟测试（模块导入、受保护资产、FastAPI 路由、时序校准、SHM/熔断）
├── test_match_quota.py       定量对局回归测试（白名单匹配、大厅/中途启动计数、防抖、恢复重置、Agent 拦截）
└── test_regression_fixes.py  安全 ACL、显存释放、ORT 配置、线程生命周期、插件契约与缺陷回归测试
```

其他模块测试：
- **无头模拟器测试**：`cw_sim/tests/test_cw_sim.py`
- **Rust 原生数据面测试**：`cw-core/`（`cargo test`）
- **静态护栏与发布预检**：`scripts/ast_guard.py`、`scripts/preflight_check.py`

## 运行方式

在仓库根目录执行（推荐 `pytest`，也可直接用标准库 `unittest` 运行零依赖回归套件）：

```bash
# 使用 pytest 运行全部测试（推荐）
python -m pytest autochess/tests cw_sim/tests -q

# 无 pytest 环境下用标准库 unittest 运行核心回归套件
PYTHONPATH=autochess:YOLO:. python -m unittest \
  autochess.tests.test_match_quota \
  autochess.tests.test_regression_fixes \
  cw_sim.tests.test_cw_sim -v

# 静态护栏与发布预检
python scripts/ast_guard.py
python scripts/preflight_check.py
```

## 编写约定

1. **默认用例不碰真实 IO 与硬件**：临时文件一律放 `tmp_path` / `tempfile.TemporaryDirectory`，不依赖真实窗口、显卡或网络。
2. **跨平台可运行**：涉及 `ctypes.windll` 或 Windows 命名共享内存的用例，非 Windows 平台通过轻量桩或 `skipif` 安全隔离。
3. **测试隔离**：修改 `GLOBAL_SETTINGS` 或全局状态后必须在 `finally` 中恢复原值。
