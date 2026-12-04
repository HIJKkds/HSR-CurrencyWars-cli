"""main.py - 《崩坏：星穹铁道》货币战争 · 自动化与测试主控命令行入口"""
from __future__ import annotations
import sys, argparse, subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path: sys.path.insert(0, str(ROOT_DIR))
try:
    from core.infra.config import get_gallery_dir, get_venv_python, get_yolo_home, get_yolo_weights
    VENV_PYTHON, YOLO_DIR = get_venv_python(), get_yolo_home()
except Exception:
    YOLO_DIR = ROOT_DIR.parent / "YOLO"
    VENV_PYTHON = YOLO_DIR / ".venv" / "Scripts" / "python.exe"
    get_yolo_weights = None  # type: ignore[assignment]
    get_gallery_dir = None  # type: ignore[assignment]

if VENV_PYTHON.exists():
    try:
        if Path(sys.executable).resolve() != VENV_PYTHON.resolve():
            res = subprocess.run([str(VENV_PYTHON.resolve()), str(Path(__file__).resolve())] + sys.argv[1:])
            sys.exit(res.returncode)
    except Exception as e: print(f"[警告] 自动切换项目虚拟环境失败: {e}", file=sys.stderr)
# 将外部 YOLO 视觉工程路径追加到末尾，确保 ROOT_DIR (autochess) 始终处于最前，防止同名包遮蔽
if str(YOLO_DIR) not in sys.path: sys.path.append(str(YOLO_DIR))
import core


def show_status():
    """打印项目结构、模型与数据体检状态"""
    bar = "=" * 70
    print(f"\n{bar}\n srcw截图器 · 状态体检报告\n{bar}")
    print(f"核心引擎库 (core): 版本 {core.__version__}\n项目根路径: {ROOT_DIR}")
    data_dir = ROOT_DIR / "data"
    ssot_ready = (data_dir / "characters.json").exists() and (data_dir / "season_rules.yaml").exists()
    print(f"\n[数据中心 SSOT] (data/): {'[正常]' if ssot_ready else '[缺失]'}")
    if ssot_ready:
        try:
            from core.season.manager import get_season_manager
            from core.season.repository import get_data_repository
            repo, sm = get_data_repository(data_dir), get_season_manager()
            rules, ui_kw = repo.get_season_rules(), repo.get_ui_keywords()
            print(f"   ├─ 当前赛季: {sm.manifest.season_id} ({sm.manifest.season_name})"
                  f"\n   ├─ 角色数据: 已收录 {len(sm.characters)} 位"
                  f"\n   ├─ 羁绊数据: 已收录 {len(sm.bonds)} 项"
                  f"\n   ├─ 装备数据: 已收录 {len(sm.equipment)} 件"
                  f"\n   └─ 规则/词典: season_rules ({len(rules)} 节) | ui_keywords ({len(ui_kw)} 节)")
        except Exception as e: print(f"   └─ 数据解析告警: {e}")
    yolo_model = get_yolo_weights() if callable(get_yolo_weights) else (YOLO_DIR / "runs" / "my_model" / "weights" / "best.pt")
    yolo_onnx, yolo_cpu_onnx = yolo_model.with_suffix(".onnx"), yolo_model.with_name(f"{yolo_model.stem}_cpu.onnx")
    yolo_ready = yolo_model.exists() or yolo_cpu_onnx.exists() or yolo_onnx.exists()
    if yolo_model.exists(): yolo_display = yolo_model
    else: yolo_display = yolo_cpu_onnx if yolo_cpu_onnx.exists() else (yolo_onnx if yolo_onnx.exists() else yolo_model)
    metric_gallery = get_gallery_dir() if callable(get_gallery_dir) else (YOLO_DIR / "deep_metric" / "gallery")
    ocr_models = YOLO_DIR / "rapid_ocr" / "models"
    print(f"\n[感知模型套件]:"
          f"\n   ├─ YOLO 15分类定位权重: {'[就绪]' if yolo_ready else '[未找到]'} ({yolo_display})"
          f"\n   ├─ Deep Metric 图库索引: {'[就绪]' if metric_gallery.exists() else '[未找到]'} ({metric_gallery})"
          f"\n   └─ RapidOCR 轻量推理库: {'[就绪]' if ocr_models.exists() else '[未找到]'} ({ocr_models})")
    print("\n[功能分级目录]:")
    for d in ["core", "api", "desktop", "data", "web", "tools", "docs", "captures", "assets", "tests"]:
        p = ROOT_DIR / d
        exists = p.exists() and p.is_dir()
        print(f"   ├─ [{d}/]: {'[就绪]' if exists else '[缺失]'} (包含 {len(list(p.iterdir())) if exists else 0} 个项目)")
    print(bar + "\n")


def run_web(port: int = 18765):
    """启动 FastAPI 统一服务（桌面端 API + 高级调参工作台）"""
    import uvicorn
    from api.server import create_app
    print(f"\n[FastAPI] 统一服务启动：桌面端 API 与高级调参工作台共用同一进程 (http://127.0.0.1:{port}/studio)\n")
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")


def _attach_coach_log_file() -> Path:
    """将 CLI / 无头挂机模式下的主控日志同步写入 logs/api_server.log，供 cw_coach(poll) 增量清洗读取。"""
    import logging
    from logging.handlers import RotatingFileHandler
    log_dir = ROOT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "api_server.log"
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for h in root_logger.handlers:
        if isinstance(h, logging.FileHandler) and Path(getattr(h, "baseFilename", "")).resolve() == log_file.resolve():
            return log_file
    handler = RotatingFileHandler(str(log_file), maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger.addHandler(handler)
    return log_file


def _run_runner(banner: str, dry_run: bool, click_mode=None, extra: str = "") -> None:
    """启动 CurrencyWarGameRunner 并阻塞到其退出（Ctrl+C 优雅停机）。"""
    import time
    from core.state_machine.runner import CurrencyWarGameRunner
    log_file = _attach_coach_log_file()
    print(f"\n{banner} (dry_run={dry_run}{extra}, log={log_file})...")
    kwargs = {} if click_mode is None else {"click_mode": click_mode}
    runner = CurrencyWarGameRunner(
        dry_run=dry_run, on_log=lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}"), **kwargs)
    runner.start()
    try:
        while runner.is_running: time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n⏹ 用户中断 (Ctrl+C)，正在优雅停机...")
        runner.stop()


def run_pipeline(dry_run: bool = True):
    """运行全自动化流水线"""
    _run_runner("启动端到端自动化调度", dry_run)


def run_gui():
    """启动新版 Tauri v2 桌面端与本地 API 服务"""
    launcher = Path(__file__).resolve().parent / "start_desktop.bat"
    if launcher.exists() and sys.platform == "win32":
        subprocess.Popen(["cmd", "/c", str(launcher)], cwd=str(launcher.parent),
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        print("已拉起桌面客户端 (start_desktop.bat)")
        return
    import uvicorn
    from api.server import create_app
    print("正在启动桌面端本地 API 服务 (http://127.0.0.1:18765)...")
    uvicorn.run(create_app(), host="127.0.0.1", port=18765, log_level="warning")


def main():
    parser = argparse.ArgumentParser(description="崩坏星穹铁道货币战争自动化主控入口")
    parser.add_argument("--gui", action="store_true", help="启动可视化客户端界面")
    parser.add_argument("--status", action="store_true", help="打印项目架构与数据模型健康状态")
    parser.add_argument("--web", action="store_true", help="启动 FastAPI 统一服务（API + 高级调参工作台 /studio）")
    parser.add_argument("--port", type=int, default=18765, help="FastAPI 服务端口 (默认 18765)")
    parser.add_argument("--pipeline", action="store_true", help="启动全自动化流水线调度")
    parser.add_argument("--war", "--runner", action="store_true", dest="war",
                        help="启动货币战争新版星型状态机全自动化对局主控 (支持 --dry-run/--no-dry-run)")
    parser.add_argument("--mode", type=str, choices=["physical", "fast_restore"], default="physical",
                        help="点击模式: physical (物理真机平滑) 或 fast_restore (瞬时还原)")
    parser.add_argument("--reroll", action="store_true", help="启动开局与 1-3 节点投资环境/投资策略自动速刷循环")
    parser.add_argument("--env", type=str, nargs="*", default=[], help="指定目标投资环境名称列表 (支持多个，留空代表任意)")
    parser.add_argument("--strat", type=str, nargs="*", default=[], help="指定目标投资策略名称列表 (支持多个，留空代表任意)")
    parser.add_argument("--max-rounds", type=int, default=100, help="速刷最大轮数 (默认 100)")
    parser.add_argument("--pick-strategy", action="store_true", help="执行一次投资策略三步决策优选与确认")
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True,
                        help="自动化测试空跑模式 (支持 --dry-run 与 --no-dry-run)")
    parser.add_argument("--now", action="store_true", help="立即执行一次屏幕捕获与全要素识别")
    parser.add_argument("--test-image", type=str, default=None, help="离线回放评测模式：指定测试图片路径")
    parser.add_argument("--validate-season", action="store_true", help="静态校验当前赛季资产齐备性与配方闭合度")
    parser.add_argument("--diagnose", type=str, default="", help="诊断单张图片的状态机评估证据链")
    parser.add_argument("--desktop", action="store_true", help="强制抓取全屏桌面")
    args, unknown = parser.parse_known_args()

    if args.gui: return run_gui()
    if args.status: return show_status()
    if args.validate_season:
        from tools.season_harvester import SeasonHarvester
        sys.exit(0 if SeasonHarvester().validate() else 1)
    if args.diagnose:
        from tools.debug.diagnose_state_machine import diagnose_single_image
        from core.perception.recognizer import LiveGameRecognizer
        from core.state_machine.arbiter import build_currency_war_state_machine
        target = Path(args.diagnose)
        if not target.exists():
            print(f"错误: 诊断文件不存在: {target}")
            sys.exit(1)
        return diagnose_single_image(target, LiveGameRecognizer(), build_currency_war_state_machine())
    if args.reroll:
        from core.decision.reroll_policy_plugin import StrategyRerollController
        return StrategyRerollController(target_environments=args.env, target_strategies=args.strat,
                                        max_rounds=args.max_rounds, dry_run=args.dry_run).run_loop()
    if args.pick_strategy:
        from core.decision.reroll_policy_plugin import StrategyDecisionController
        return StrategyDecisionController(dry_run=args.dry_run).execute_decision_pipeline(
            prefer_game=True if not args.test_image else False, custom_image=args.test_image)
    if args.web: return run_web(port=args.port)
    if args.pipeline: return run_pipeline(dry_run=args.dry_run)
    if args.war:
        from core.infra.action import ClickMode
        mode = ClickMode.FAST_RESTORE if args.mode == "fast_restore" else ClickMode.PHYSICAL
        return _run_runner("🚀 启动货币战争全自动星型对局主控", args.dry_run, click_mode=mode, extra=f", mode={args.mode}")
    if args.now or args.test_image:
        from core.perception.recognizer import LiveGameRecognizer, print_terminal_summary
        rec = LiveGameRecognizer()
        frame, src, cost = rec.capture_frame(prefer_game=not args.desktop and not args.test_image,
                                            custom_image=args.test_image,
                                            allow_desktop_fallback=bool(args.desktop))
        if frame is None:
            print(f"❌ 捕获/读取图像失败 (来源: {src})")
            return
        print(f"📸 图像已获取 (来源: {src}, 耗时: {cost:.1f}ms, 分辨率: {frame.shape[1]}x{frame.shape[0]})，正在识别...")
        report = rec.process_and_identify(frame, source_name=src, capture_ms=cost)
        if report:
            print_terminal_summary(report)
            if "report_path" in report: print(f"📊 识别可视化报告已生成: {report['report_path']}")
        return
    parser.print_help()


if __name__ == "__main__": main()
