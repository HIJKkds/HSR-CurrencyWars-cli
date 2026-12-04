import { create } from "zustand";
/** 高频画面帧时间戳独立 store：engine.frame 每帧推送只重渲染 PreviewPanel，不惊动主 store 订阅者 */
export interface PreviewState {
  /** 最近一帧的时间戳（0 表示尚无画面） */
  previewTs: number;
  bump: (ts?: number) => void;
  reset: () => void;
}
export const usePreviewStore = create<PreviewState>((set) => ({
  previewTs: 0, bump: (ts) => set({ previewTs: ts ?? Date.now() }), reset: () => set({ previewTs: 0 }),
}));
