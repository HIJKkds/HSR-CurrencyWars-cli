## 变更说明

- 解决了什么问题 / 新增了什么能力：
- 关联 Issue（如有）：

## 自检清单

- [ ] 已运行 `python scripts/ast_guard.py` 并通过
- [ ] 已运行 `PYTHONPATH=autochess:YOLO:. python -m unittest autochess.tests.test_regression_fixes -v` 并通过
- [ ] 已运行 `python -m unittest cw_sim.tests.test_cw_sim -v` 并通过
- [ ] 如涉及 `cw-core/`，已运行 `cargo test --lib && cargo test --test native_pipe_contract`
- [ ] 如涉及 `cli_plugin/` 或契约，已同步更新 `contract/cw-bridge.v1.json` 与 `SKILL.md`
- [ ] 代码与文档中不包含本机硬编码路径或个人隐私信息
