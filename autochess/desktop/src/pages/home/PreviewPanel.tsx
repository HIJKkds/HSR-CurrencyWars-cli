import { useEffect, useRef, useState, type ReactNode } from "react";
import { AlertTriangle, FolderOpen, ImagePlus, Save } from "lucide-react";
import { Button, EmptyState, Panel } from "../../components/ui";
import { apiClient } from "../../services/apiClient";
import { useAppStore } from "../../store/appStore";
import { usePreviewStore } from "../../store/previewStore";
import { formatError } from "../../utils/format";
import { isOfflineTestMode } from "../../utils/match";

const preloadImage = (src: string): Promise<boolean> =>
  new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(true);
    img.onerror = () => resolve(false);
    img.src = src;
  });

export function PreviewPanel() {
  const apiConnected = useAppStore((s) => s.apiConnected);
  const gameStatus = useAppStore((s) => s.gameStatus);
  const matchState = useAppStore((s) => s.matchState);
  const showToast = useAppStore((s) => s.showToast);
  const previewTs = usePreviewStore((s) => s.previewTs);
  const [displaySrc, setDisplaySrc] = useState<string | null>(null);
  const [frameWarning, setFrameWarning] = useState(false);
  const [uploading, setUploading] = useState(false);
  const preferDataUrlRef = useRef<boolean>(apiClient.usesNativeIpc());
  const reqSeqRef = useRef(0);
  const fileRef = useRef<HTMLInputElement>(null);
  const detected = gameStatus.detected;
  const isOffline = isOfflineTestMode(detected, matchState);

  useEffect(() => {
    if (previewTs <= 0) return;
    let cancelled = false;
    const seq = ++reqSeqRef.current;

    const loadViaDataUrl = async (): Promise<boolean> => {
      try {
        const res = await apiClient.getPreviewDataUrl();
        if (cancelled || seq !== reqSeqRef.current) return false;
        if (!res.ok || !res.data_url) return false;
        const ok = await preloadImage(res.data_url);
        if (cancelled || seq !== reqSeqRef.current) return false;
        if (!ok) return false;
        preferDataUrlRef.current = true;
        setDisplaySrc(res.data_url);
        setFrameWarning(false);
        return true;
      } catch {
        return false;
      }
    };

    const loadFrame = async () => {
      if (preferDataUrlRef.current || apiClient.usesNativeIpc()) {
        const ok = await loadViaDataUrl();
        if (!cancelled && seq === reqSeqRef.current && !ok) setFrameWarning(true);
        return;
      }
      const url = apiClient.previewUrl(previewTs);
      const ok = await preloadImage(url);
      if (cancelled || seq !== reqSeqRef.current) return;
      if (ok) {
        setDisplaySrc(url);
        setFrameWarning(false);
        return;
      }
      const fallbackOk = await loadViaDataUrl();
      if (!cancelled && seq === reqSeqRef.current && !fallbackOk) setFrameWarning(true);
    };

    void loadFrame();
    return () => {
      cancelled = true;
    };
  }, [previewTs]);

  const handleLocalImage = async (file: File | undefined) => {
    if (!file || uploading) return;
    setUploading(true);
    try {
      await apiClient.testUploadedImage(file);
      setFrameWarning(false);
      usePreviewStore.getState().bump();
      showToast(`已完成本地图片识别：${file.name}`);
    } catch (e) {
      showToast(formatError(e, "本地图片识别失败"));
    } finally {
      setUploading(false);
    }
  };

  const handleSaveSnapshot = async () => {
    if (!displaySrc) return;
    try {
      showToast(`已保存截图：${(await apiClient.saveSnapshot()).filename}`);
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

  const hasFrame = Boolean(displaySrc);
  const tools: Array<{ key: string; icon: ReactNode; title: string; label: string; disabled?: boolean; onClick: () => void }> = [
    {
      key: "image",
      icon: <ImagePlus className="w-3.5 h-3.5" />,
      title: uploading ? "正在识别本地图片…" : "用本地图片离线测试识别",
      label: "本地图片",
      disabled: uploading,
      onClick: () => fileRef.current?.click(),
    },
    {
      key: "save",
      icon: <Save className="w-3.5 h-3.5" />,
      title: hasFrame ? "保存当前画面截图" : "暂无可保存的画面帧",
      label: "保存截图",
      disabled: !hasFrame,
      onClick: () => void handleSaveSnapshot(),
    },
    {
      key: "dir",
      icon: <FolderOpen className="w-3.5 h-3.5" />,
      title: "打开截图保存目录",
      label: "打开目录",
      onClick: () => void handleOpenDir(),
    },
  ];

  return (
    <Panel
      title="游戏画面"
      meta={detected && gameStatus.width > 0 ? `${gameStatus.width}×${gameStatus.height}` : isOffline ? "离线测试画面" : undefined}
      actions={
        <>
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            disabled={uploading}
            className="hidden"
            onChange={(e) => {
              void handleLocalImage(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          {tools.map((tool) => (
            <Button
              key={tool.key}
              variant="ghost"
              icon={tool.icon}
              className="btn-icon"
              title={tool.title}
              aria-label={tool.label}
              disabled={tool.disabled}
              onClick={tool.onClick}
            />
          ))}
        </>
      }
    >
      <div className="relative rounded-md overflow-hidden aspect-video flex items-center justify-center" style={{ background: "var(--inset)", border: "1px solid var(--border)" }}>
        {hasFrame ? (
          <>
            <img src={displaySrc ?? undefined} alt="游戏画面" className="w-full h-full object-contain" />
            {frameWarning && (
              <span
                className="absolute top-2 right-2 inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium"
                style={{ background: "rgba(20, 22, 28, 0.78)", color: "var(--warn)", border: "1px solid var(--warn)" }}
                title="最新一帧加载失败，已保留上一帧画面"
              >
                <AlertTriangle className="w-3 h-3 shrink-0" />
                <span>帧刷新异常</span>
              </span>
            )}
          </>
        ) : !apiConnected ? (
          <EmptyState title="正在连接本地服务…" />
        ) : !detected && !isOffline ? (
          <div className="flex flex-col items-center gap-2.5 p-4 text-center">
            <EmptyState title="等待《崩坏：星穹铁道》启动" />
            <Button variant="primary" icon={<ImagePlus className="w-3.5 h-3.5" />} disabled={uploading} onClick={() => fileRef.current?.click()}>
              {uploading ? "正在上传识别…" : "上传本地截图测试识别"}
            </Button>
          </div>
        ) : (
          <EmptyState title="点击截图识别获取实时画面" />
        )}
      </div>
    </Panel>
  );
}
