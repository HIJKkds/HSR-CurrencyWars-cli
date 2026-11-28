import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Cpu, FolderOpen, ImagePlus, Save, Search, ShieldAlert } from "lucide-react";
import { apiClient } from "../services/apiClient";
import { useAppStore } from "../store/appStore";
import type { LineupModelStatus } from "../types/api";
import { costBorderColor, formatError, formatSeasonName } from "../utils/format";

export function HomePage() {
  const { apiConnected, gameStatus, matchState, previewTs, seasonCatalog, recheckGame, showToast } =
    useAppStore();
  const [rosterFilter, setRosterFilter] = useState<"all" | "board" | "bench">("all");
  const [rosterQuery, setRosterQuery] = useState("");
  const [imgError, setImgError] = useState(false);
  const [lineupModel, setLineupModel] = useState<LineupModelStatus | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setImgError(false);
  }, [previewTs]);

  useEffect(() => {
    if (!apiConnected) return;
    let cancelled = false;
    const fetchLineupModel = () => {
      void apiClient
        .getLineupModelStatus()
        .then((res) => {
          if (!cancelled) setLineupModel(res);
        })
        .catch(() => {});
    };
    fetchLineupModel();
    const timer = window.setInterval(fetchLineupModel, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [apiConnected, matchState.stage, matchState.current_boss]);

  const detected = gameStatus.detected;
  const allUnits = [...matchState.field_units, ...matchState.bench_units];
  const q = rosterQuery.trim().toLowerCase();
  const visibleUnits = allUnits.filter(
    (u) =>
      (rosterFilter === "all" || u.zone === rosterFilter) &&
      (!q ||
        u.name.toLowerCase().includes(q) ||
        u.items.some((i) => i.toLowerCase().includes(q))),
  );
  const interestBars = Math.min(5, Math.max(0, matchState.interest));
  const hpPct = Math.max(0, Math.min(100, matchState.hp));

  const handleLocalImage = async (file: File | undefined) => {
    if (!file) return;
    try {
      await apiClient.testUploadedImage(file);
      setImgError(false);
      useAppStore.setState({ previewTs: Date.now() });
      showToast(`已完成本地图片识别：${file.name}`);
    } catch (e) {
      showToast(formatError(e, "本地图片识别失败"));
    }
  };

  const handleSaveSnapshot = async () => {
    try {
      const res = await apiClient.saveSnapshot();
      showToast(`已保存截图：${res.filename}`);
    } catch (e) {
      showToast(formatError(e, "保存截图失败"));
    }
  };

  const handleOpenDir = async () => {
    try {
      await apiClient.openDirectory("snapshots");
    } catch (e) {
      showToast(formatError(e, "打开目录失败"));
    }
  };

  return (
    <div className="space-y-3.5">
      {/* 4 Player-facing Metric Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="surface-card rounded-xl p-3">
          <div className="text-xs" style={{ color: "var(--text-3)" }}>当前节点</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-xl font-semibold tabular-nums">
              {detected && matchState.stage ? matchState.stage : "--"}
            </span>
            <span className="text-xs truncate" style={{ color: "var(--text-2)" }}>
              {detected ? matchState.phase || "等待进入对局" : "等待游戏启动"}
            </span>
          </div>
        </div>

        <div className="surface-card rounded-xl p-3">
          <div className="flex items-center justify-between text-xs" style={{ color: "var(--text-3)" }}>
            <span>金币</span>
            <span className="tabular-nums font-medium" style={{ color: "var(--accent)" }}>
              +{detected ? matchState.interest : 0} 利息
            </span>
          </div>
          <div className="mt-1.5 flex items-center justify-between">
            <span className="text-xl font-semibold tabular-nums">
              {detected ? matchState.gold : "--"}
            </span>
            <div className="flex gap-1">
              {[0, 1, 2, 3, 4].map((idx) => (
                <span
                  key={idx}
                  className="w-3 h-1.5 rounded-full"
                  style={{
                    background:
                      detected && idx < interestBars ? "var(--accent)" : "var(--border)",
                  }}
                />
              ))}
            </div>
          </div>
        </div>

        <div className="surface-card rounded-xl p-3">
          <div className="flex items-center justify-between text-xs" style={{ color: "var(--text-3)" }}>
            <span>生命</span>
            <span className="text-xs" style={{ color: "var(--ok)" }}>
              {detected && matchState.streak > 0 ? `${matchState.streak} 连胜` : ""}
            </span>
          </div>
          <div className="mt-1.5 flex items-center gap-3">
            <span className="text-xl font-semibold tabular-nums">
              {detected ? matchState.hp : "--"}
            </span>
            <div
              className="flex-1 h-1.5 rounded-full overflow-hidden"
              style={{ background: "var(--inset)" }}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{ width: `${detected ? hpPct : 0}%`, background: "var(--ok)" }}
              />
            </div>
          </div>
        </div>

        <div className="surface-card rounded-xl p-3">
          <div className="text-xs" style={{ color: "var(--text-3)" }}>人口 / 备战席</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-xl font-semibold tabular-nums">
              {detected ? `${matchState.board_count} / ${matchState.board_cap || "-"}` : "--"}
            </span>
            <span className="text-xs" style={{ color: "var(--text-2)" }}>
              {detected ? `备战 ${matchState.bench_count} / ${matchState.bench_cap}` : "备战 --"}
            </span>
          </div>
        </div>
      </div>

      {/* Middle: Game Preview + Current Action & Bonds */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5">
        <div className="lg:col-span-7 surface-card rounded-xl p-3 flex flex-col gap-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold">游戏画面</span>
              {detected && gameStatus.width > 0 && (
                <span className="text-[11px] font-mono-code tabular-nums" style={{ color: "var(--text-3)" }}>
                  {gameStatus.width}×{gameStatus.height}
                </span>
              )}
            </div>
            <div className="flex items-center gap-1.5 text-[11px]">
              <input
                ref={fileRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  void handleLocalImage(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />
              <button
                onClick={() => fileRef.current?.click()}
                className="px-2 py-1 rounded-md inline-flex items-center gap-1 hover:opacity-85 cursor-pointer"
                style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
              >
                <ImagePlus className="w-3 h-3" />
                <span>本地图片</span>
              </button>
              <button
                onClick={() => void handleSaveSnapshot()}
                className="px-2 py-1 rounded-md inline-flex items-center gap-1 hover:opacity-85 cursor-pointer"
                style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
              >
                <Save className="w-3 h-3" />
                <span>保存截图</span>
              </button>
              <button
                onClick={() => void handleOpenDir()}
                className="px-2 py-1 rounded-md inline-flex items-center gap-1 hover:opacity-85 cursor-pointer"
                style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
              >
                <FolderOpen className="w-3 h-3" />
                <span>目录</span>
              </button>
            </div>
          </div>

          <div
            className="relative rounded-lg overflow-hidden aspect-[16/9] flex items-center justify-center"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            {previewTs > 0 && !imgError ? (
              <img
                src={apiClient.previewUrl(previewTs)}
                alt="游戏画面"
                className="w-full h-full object-contain"
                onError={() => setImgError(true)}
              />
            ) : !apiConnected ? (
              <div className="text-center space-y-2 px-6">
                <div className="text-sm font-medium" style={{ color: "var(--text-2)" }}>
                  正在连接本地后端服务...
                </div>
                <div className="text-xs" style={{ color: "var(--text-3)" }}>
                  已自动绕过系统代理建立本地通道，也可点击下方按钮立即重连
                </div>
                <button
                  onClick={() => void recheckGame()}
                  className="mt-1 px-3 py-1 rounded-lg text-xs font-medium cursor-pointer"
                  style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                >
                  立即重连服务
                </button>
              </div>
            ) : !detected ? (
              <div className="text-center space-y-2 px-6">
                <div className="text-sm font-medium" style={{ color: "var(--text-2)" }}>
                  等待《崩坏：星穹铁道》启动
                </div>
                <div className="text-xs" style={{ color: "var(--text-3)" }}>
                  启动游戏后显示实时画面；也可点击右上角「本地图片」离线测试
                </div>
                <button
                  onClick={() => void recheckGame()}
                  className="mt-1 px-3 py-1 rounded-lg text-xs font-medium cursor-pointer"
                  style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                >
                  立即检测游戏窗口
                </button>
              </div>
            ) : (
              <div className="text-center space-y-1.5 px-6">
                <div className="text-xs font-medium" style={{ color: "var(--text-2)" }}>
                  已连接《崩坏：星穹铁道》
                </div>
                <div className="text-xs" style={{ color: "var(--text-3)" }}>
                  点击顶部「开始运行 (F7)」或「截图识别 (F8)」获取实时画面
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="lg:col-span-5 flex flex-col gap-3">
          <div className="surface-card rounded-xl p-3.5">
            <div className="text-xs font-semibold">当前操作</div>
            <p className="text-xs mt-2 leading-relaxed" style={{ color: "var(--text-2)" }}>
              {!detected
                ? "未检测到游戏窗口，暂不执行操作。"
                : matchState.action_hint || "已就绪，等待对局进入决策阶段。"}
            </p>
          </div>

          <div className="surface-card rounded-xl p-3.5 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold">奇遇伙伴与位面首领</span>
              <span className="text-[11px] font-medium truncate max-w-[160px]" style={{ color: "var(--accent)" }}>
                {matchState.partner || matchState.partner_name || "伙伴待识别"}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {(["一位面", "二位面", "三位面"] as const).map((planeLabel, idx) => {
                const boss = matchState.match_bosses?.[idx] || null;
                const isCur =
                  (matchState.stage.startsWith(`${idx + 1}-`) && Boolean(boss)) ||
                  (Boolean(boss) && boss === matchState.current_boss);
                return (
                  <div
                    key={planeLabel}
                    className="rounded-lg px-2 py-1.5 min-w-0"
                    style={{
                      background: "var(--inset)",
                      border: isCur ? "1px solid var(--accent)" : "1px solid var(--border)",
                    }}
                  >
                    <div className="text-[10px]" style={{ color: "var(--text-3)" }}>
                      {planeLabel}
                    </div>
                    <div className="mt-0.5 text-xs font-medium truncate" title={boss || "待识别"}>
                      {boss || "待识别"}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="surface-card rounded-xl p-3.5 flex-1">
            <div className="flex items-center justify-between mb-2.5">
              <span className="text-xs font-semibold">已生效羁绊</span>
              <span className="text-[11px]" style={{ color: "var(--text-3)" }}>
                {formatSeasonName(seasonCatalog?.season_name)}
              </span>
            </div>

            {matchState.active_bonds.length === 0 ? (
              <div className="py-6 text-center text-xs" style={{ color: "var(--text-3)" }}>
                {detected ? "暂无已激活羁绊" : "检测到游戏后显示当前对局羁绊"}
              </div>
            ) : (
              <div className="space-y-2.5 text-xs">
                {matchState.active_bonds.map((b) => {
                  const pct =
                    b.next_tier > 0 ? Math.min(100, Math.round((b.count / b.next_tier) * 100)) : 100;
                  return (
                    <div key={b.id}>
                      <div className="flex justify-between mb-1">
                        <span className="font-medium">
                          {b.name}
                          {b.is_single ? " · 独立" : ""}
                        </span>
                        <span className="tabular-nums font-mono-code" style={{ color: "var(--text-2)" }}>
                          {b.count} / {b.next_tier || b.count}
                        </span>
                      </div>
                      <div
                        className="h-1.5 rounded-full overflow-hidden"
                        style={{ background: "var(--inset)" }}
                      >
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${pct}%`,
                            background: b.count >= b.next_tier ? "var(--accent)" : "var(--ok)",
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Unified Lineup Inference & Boss Counter Alerts */}
      <div className="surface-card rounded-xl p-3.5 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5" style={{ color: "var(--accent)" }} />
            <span className="text-xs font-semibold">统一阵容推理 &amp; 首领预警</span>
            <span
              className="px-1.5 py-0.5 rounded text-[10px] font-medium"
              style={{
                background: lineupModel?.available ? "var(--ok-soft)" : "var(--inset)",
                color: lineupModel?.available ? "var(--ok)" : "var(--text-3)",
                border: "1px solid var(--border)",
              }}
            >
              {lineupModel
                ? lineupModel.available
                  ? "ONNX 已就绪 · " + lineupModel.guides_count + " 套攻略"
                  : "ONNX 未就绪 · " + lineupModel.guides_count + " 套攻略"
                : apiConnected
                  ? "模型状态加载中..."
                  : "等待后端连接"}
            </span>
          </div>

          {lineupModel?.val_metrics && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono-code tabular-nums" style={{ color: "var(--text-3)" }}>
              <span>
                Top-1{" "}
                <strong style={{ color: "var(--text-2)" }}>
                  {typeof lineupModel.val_metrics.top1_hit === "number"
                    ? (lineupModel.val_metrics.top1_hit * 100).toFixed(1) + "%"
                    : "--"}
                </strong>
              </span>
              <span>·</span>
              <span>
                NDCG@3{" "}
                <strong style={{ color: "var(--text-2)" }}>
                  {typeof lineupModel.val_metrics.ndcg3 === "number"
                    ? lineupModel.val_metrics.ndcg3.toFixed(3)
                    : "--"}
                </strong>
              </span>
              <span>·</span>
              <span>
                陷阱规避{" "}
                <strong style={{ color: "var(--ok)" }}>
                  {typeof lineupModel.val_metrics.trap_avoid_rate === "number"
                    ? (lineupModel.val_metrics.trap_avoid_rate * 100).toFixed(1) + "%"
                    : "--"}
                </strong>
              </span>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-2.5">
          {/* Main/Support Bonds & Active Guide */}
          <div
            className="lg:col-span-7 rounded-lg px-3 py-2 flex flex-col justify-center gap-1.5"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <span className="text-[11px]" style={{ color: "var(--text-3)" }}>主攻羁绊</span>
              <span
                className="px-2 py-0.5 rounded-md text-[11px] font-semibold"
                style={{
                  background: lineupModel?.main_bond ? "var(--accent-soft)" : "var(--card)",
                  color: lineupModel?.main_bond ? "var(--accent)" : "var(--text-3)",
                  border: "1px solid var(--border)",
                }}
              >
                {lineupModel?.main_bond || "待定阵"}
              </span>

              <span className="text-[11px] ml-1" style={{ color: "var(--text-3)" }}>辅助羁绊</span>
              {(() => {
                const supports =
                  lineupModel?.support_bonds && lineupModel.support_bonds.length > 0
                    ? lineupModel.support_bonds
                    : lineupModel?.support_bond
                      ? [lineupModel.support_bond]
                      : [];
                return supports.length > 0 ? (
                  supports.map((sb) => (
                    <span
                      key={sb}
                      className="px-1.5 py-0.5 rounded-md text-[11px]"
                      style={{
                        background: "var(--ok-soft)",
                        color: "var(--ok)",
                        border: "1px solid var(--border)",
                      }}
                    >
                      {sb}
                    </span>
                  ))
                ) : (
                  <span className="text-[11px]" style={{ color: "var(--text-3)" }}>暂无</span>
                );
              })()}
            </div>

            <div className="flex items-center gap-1.5 text-[11px] truncate" style={{ color: "var(--text-2)" }}>
              <span className="shrink-0" style={{ color: "var(--text-3)" }}>匹配攻略:</span>
              <span className="truncate font-medium">
                {lineupModel?.active_guide_summary?.guide_title ||
                  lineupModel?.active_guide_summary?.guide_id ||
                  "等待进入对局或识别场上角色后自动匹配"}
              </span>
              {typeof lineupModel?.active_guide_summary?.confidence === "number" && (
                <span className="shrink-0 font-mono-code tabular-nums" style={{ color: "var(--accent)" }}>
                  ({(lineupModel.active_guide_summary.confidence * 100).toFixed(0)}%)
                </span>
              )}
            </div>
          </div>

          {/* Boss Counter Alerts */}
          <div
            className="lg:col-span-5 rounded-lg px-3 py-2 flex flex-col justify-center gap-1"
            style={{
              background: "var(--inset)",
              border: lineupModel?.boss_counter_plan?.alerts?.length
                ? "1px solid var(--warn)"
                : "1px solid var(--border)",
            }}
          >
            <div className="flex items-center justify-between text-[11px]">
              <span
                className="inline-flex items-center gap-1 font-medium"
                style={{ color: lineupModel?.boss_counter_plan?.alerts?.length ? "var(--warn)" : "var(--text-2)" }}
              >
                {lineupModel?.boss_counter_plan?.alerts?.length ? (
                  <ShieldAlert className="w-3.5 h-3.5" />
                ) : (
                  <CheckCircle2 className="w-3.5 h-3.5" style={{ color: "var(--ok)" }} />
                )}
                <span>专怪首领预警 (亚婆离 / 死龙 / 帕姆王)</span>
              </span>
            </div>

            {lineupModel?.boss_counter_plan?.alerts && lineupModel.boss_counter_plan.alerts.length > 0 ? (
              <div className="space-y-0.5">
                {lineupModel.boss_counter_plan.alerts.map((alertText, idx) => (
                  <div
                    key={idx}
                    className="text-[11px] leading-snug truncate"
                    style={{ color: "var(--warn)" }}
                    title={alertText}
                  >
                    {alertText}
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-[11px]" style={{ color: "var(--text-3)" }}>
                无特殊首领预警
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Board & Bench with Search */}
      <div className="surface-card rounded-xl p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <span className="text-xs font-semibold">场上与备战席</span>
          <div className="flex flex-wrap items-center gap-2">
            <div
              className="flex items-center gap-1.5 px-2 py-1 rounded-lg text-xs"
              style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
            >
              <Search className="w-3 h-3" style={{ color: "var(--text-3)" }} />
              <input
                value={rosterQuery}
                onChange={(e) => setRosterQuery(e.target.value)}
                placeholder="搜索角色或装备..."
                className="w-32 bg-transparent outline-none text-xs"
                style={{ color: "var(--text)" }}
              />
            </div>
            <div
              className="inline-flex p-0.5 rounded-lg text-xs"
              style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
            >
              {(
                [
                  ["all", "全部"],
                  ["board", "场上"],
                  ["bench", "备战席"],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  onClick={() => setRosterFilter(k)}
                  className="px-2.5 py-0.5 rounded-md transition cursor-pointer"
                  style={{
                    background: rosterFilter === k ? "var(--card)" : "transparent",
                    color: rosterFilter === k ? "var(--text)" : "var(--text-3)",
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {visibleUnits.length === 0 ? (
          <div className="py-6 text-center text-xs" style={{ color: "var(--text-3)" }}>
            {detected ? "暂无匹配角色" : "等待读取对局角色数据"}
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2">
            {visibleUnits.map((u) => (
              <div
                key={u.id}
                className="rounded-lg px-2.5 py-2 flex items-center justify-between gap-2"
                style={{
                  background: "var(--inset)",
                  border: "1px solid var(--border)",
                  borderLeft: `2.5px solid ${costBorderColor(u.cost)}`,
                }}
              >
                <div className="min-w-0">
                  <div className="text-xs font-medium truncate">{u.name}</div>
                  <div
                    className="text-[11px] flex items-center gap-1.5 mt-0.5 truncate"
                    style={{ color: "var(--text-3)" }}
                  >
                    <span>{u.zone === "board" ? "场上" : "备战"}</span>
                    {u.items.length > 0 ? (
                      <span style={{ color: "var(--accent)" }}>{u.items.join("·")}</span>
                    ) : (
                      <span>{u.costs.length > 1 ? `${u.costs.join("/")}费` : `${u.cost}费`}</span>
                    )}
                  </div>
                </div>
                <div className="text-[11px] font-mono-code shrink-0" style={{ color: "var(--accent)" }}>
                  {u.star_label}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
