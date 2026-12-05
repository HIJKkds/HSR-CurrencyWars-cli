# 贡献指南（Contributing Guide）

感谢你关注并参与 `HSR-CurrencyWars-cli`！无论是修复 Bug、补充赛季数据、优化视觉/决策策略，还是改进桌面端体验，都非常欢迎。

## 开发环境准备

1. **Python（推荐 3.11.x）**：
   ```powershell
   python -m venv YOLO\.venv
   YOLO\.venv\Scripts\pip install -r autochess\requirements.txt -r autochess\requirements-dev.txt
   python scripts\preflight_check.py
   ```
2. **Rust（可选，用于 `cw-core` 与 Tauri 桌面端）**：Rust 1.80+（`rustup`）。
3. **Node.js（可选，用于桌面前端与 DSH 插件）**：Node 20+。

## 提交 PR 前的自检清单

在提交 Pull Request 前，请确保本地以下检查全部通过：

```bash
# 1. CJK 硬编码守卫（autochess/core/ 下新增 UI 关键词请放入 autochess/data/ui_keywords.yaml）
python scripts/ast_guard.py

# 2. 核心安全、资源与插件回归测试
PYTHONPATH=autochess:YOLO:. python -m unittest autochess.tests.test_regression_fixes -v

# 3. 独立无头仿真器测试
python -m unittest cw_sim.tests.test_cw_sim -v

# 4. DSH 插件语法校验
node --check cli_plugin/dsh/index.js
node --check cli_plugin/dsh/install_dsh_plugin.mjs

# 5. Rust 数据面单测与管道契约测试（在 cw-core/ 目录）
cargo test --lib
cargo test --test native_pipe_contract
```

如改动涉及桌面前端（`autochess/desktop/src/`），请在 `autochess/desktop/` 下额外运行：

```bash
npm test
npm run build
```

## 代码与契约规范

- **跨端契约同步**：修改 Agent Bridge 动作、查询 `kind` 或端点时，请同步更新 `contract/cw-bridge.v1.json`、`cli_plugin/dsh/index.js`、`cli_plugin/dsh/SKILL.md` 与 `autochess/core/agent_bridge/cli.py`。
- **零本机硬编码路径**：严禁在代码、脚本或文档中写入个人盘符或用户目录路径，请使用相对路径或环境变量（`CW_REPO_DIR` / `CW_APP_DIR` / `CW_PYTHON`）。
- **日志与错误文案**：在受 `scripts/ast_guard.py` 守卫的 `autochess/core/` 文件中，新增内部调试日志或错误码请优先使用英文 ASCII；业务 UI 关键词统一维护在 `autochess/data/ui_keywords.yaml`。
- **提交信息风格**：遵循 Conventional Commits（如 `feat(decision): ...`、`fix(plugin): ...`、`docs: ...`）。
