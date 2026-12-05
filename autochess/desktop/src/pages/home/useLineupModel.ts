import { useEffect, useState } from "react";
import { apiClient } from "../../services/apiClient";
import { useAppStore } from "../../store/appStore";
import type { LineupModelStatus } from "../../types/api";
export function useLineupModel(): LineupModelStatus | null {
  const apiConnected = useAppStore((s) => s.apiConnected);
  const stage = useAppStore((s) => s.matchState.stage);
  const phase = useAppStore((s) => s.matchState.phase);
  const currentBoss = useAppStore((s) => s.matchState.current_boss);
  const [model, setModel] = useState<LineupModelStatus | null>(null);
  useEffect(() => {
    if (!apiConnected) return;
    let cancelled = false;
    void apiClient.getLineupModelStatus().then((res) => { if (!cancelled) setModel(res); }).catch(() => {});
    return () => { cancelled = true; };
  }, [apiConnected, stage, phase, currentBoss]);
  return model;
}
