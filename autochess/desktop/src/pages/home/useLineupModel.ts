import { useEffect, useState } from "react";
import { apiClient } from "../../services/apiClient";
import { useAppStore } from "../../store/appStore";
import type { LineupModelStatus } from "../../types/api";
export function useLineupModel(): LineupModelStatus | null {
  const apiConnected = useAppStore((s) => s.apiConnected);
  const stage = useAppStore((s) => s.matchState.stage);
  const currentBoss = useAppStore((s) => s.matchState.current_boss);
  const [model, setModel] = useState<LineupModelStatus | null>(null);
  useEffect(() => {
    if (!apiConnected) return;
    let cancelled = false;
    const fetchModel = () => { void apiClient.getLineupModelStatus().then((res) => { if (!cancelled) setModel(res); }).catch(() => {}); };
    fetchModel();
    const timer = window.setInterval(fetchModel, 5000);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [apiConnected, stage, currentBoss]);
  return model;
}
