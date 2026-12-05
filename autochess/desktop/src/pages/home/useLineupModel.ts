import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient } from "../../services/apiClient";
import { useAppStore } from "../../store/appStore";
import type { LineupModelStatus } from "../../types/api";
import { formatError } from "../../utils/format";

export interface LineupModelHookState {
  model: LineupModelStatus | null;
  loading: boolean;
  error: string | null;
  refresh: () => void;
}

export function useLineupModelState(): LineupModelHookState {
  const apiConnected = useAppStore((s) => s.apiConnected);
  const stage = useAppStore((s) => s.matchState.stage);
  const phase = useAppStore((s) => s.matchState.phase);
  const currentBoss = useAppStore((s) => s.matchState.current_boss);
  const updatedAt = useAppStore((s) => s.matchState.updated_at);
  const [model, setModel] = useState<LineupModelStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);
  const hasFetchedRef = useRef(false);
  const manualRefreshRef = useRef(false);

  const refresh = useCallback(() => {
    manualRefreshRef.current = true;
    setRefreshTick((t) => t + 1);
  }, []);

  useEffect(() => {
    if (!apiConnected) {
      setLoading(false);
      return;
    }
    let cancelled = false;
    const immediate = !hasFetchedRef.current || manualRefreshRef.current;
    manualRefreshRef.current = false;

    const runFetch = () => {
      hasFetchedRef.current = true;
      setLoading(true);
      void apiClient
        .getLineupModelStatus()
        .then((res) => {
          if (cancelled) return;
          setModel(res);
          setError(null);
          setLoading(false);
        })
        .catch((e) => {
          if (cancelled) return;
          setError(formatError(e, "阵容推理获取失败"));
          setLoading(false);
        });
    };

    if (immediate) {
      runFetch();
      return () => {
        cancelled = true;
      };
    }

    const timer = window.setTimeout(runFetch, 650);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [apiConnected, stage, phase, currentBoss, updatedAt, refreshTick]);

  return { model, loading, error, refresh };
}

export function useLineupModel(): LineupModelStatus | null {
  return useLineupModelState().model;
}
