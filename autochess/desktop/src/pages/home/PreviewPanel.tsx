import { useEffect, useRef, useState, type ReactNode } from "react";
import { FolderOpen, ImagePlus, Save } from "lucide-react";
import { Button, EmptyState, Panel } from "../../components/ui";
import { apiClient } from "../../services/apiClient";
import { useAppStore } from "../../store/appStore";
import { usePreviewStore } from "../../store/previewStore";
import { formatError } from "../../utils/format";
export function PreviewPanel() {
  const apiConnected = useAppStore((s) => s.apiConnected);
  const gameStatus = useAppStore((s) => s.gameStatus);
  const showToast = useAppStore((s) => s.showToast);
  const previewTs = usePreviewStore((s) => s.previewTs);
  const [imgError, setImgError] = useState(false);
  const [ipcDataUrl, setIpcDataUrl] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const detected = gameStatus.detected;
  useEffect(() => {
    setImgError(false);
    if (previewTs > 0 && apiClient.usesNativeIpc()) {
      void apiClient.getPreviewDataUrl().then((r) => { if (r.ok && r.data_url) setIpcDataUrl(r.data_url); }).catch(() => {});
    } else {
      setIpcDataUrl(null);
    }
  }, [previewTs]);
  const handleLocalImage = async (file: File | undefined) => {
    if (!file) return;
    try {
      await apiClient.testUploadedImage(file);
      setImgError(false);
      usePreviewStore.getState().bump();
      showToast(`已完成本地图片识别：${file.name}`);
    } catch (e) { showToast(formatError(e, "本地图片识别失败")); }
  };
  const handleSaveSnapshot = async () => {
    try { showToast(`已保存截图：${(await apiClient.saveSnapshot()).filename}`); } catch (e) { showToast(formatError(e, "保存截图失败")); }
  };
  const handleOpenDir = async () => {
    try { await apiClient.openDirectory("snapshots"); } catch (e) { showToast(formatError(e, "打开目录失败")); }
  };
  const hasFrame = previewTs > 0 && !imgError;
  const tools: Array<{ key: string; icon: ReactNode; title: string; label: string; onClick: () => void }> = [
    { key: "image", icon: <ImagePlus className="w-3.5 h-3.5" />, title: "用本地图片离线测试识别", label: "本地图片", onClick: () => fileRef.current?.click() },
    { key: "save", icon: <Save className="w-3.5 h-3.5" />, title: "保存当前画面截图", label: "保存截图", onClick: () => void handleSaveSnapshot() },
    { key: "dir", icon: <FolderOpen className="w-3.5 h-3.5" />, title: "打开截图保存目录", label: "打开目录", onClick: () => void handleOpenDir() },
  ];
  return (
    <Panel
      title="游戏画面"
      meta={detected && gameStatus.width > 0 ? `${gameStatus.width}×${gameStatus.height}` : undefined}
      actions={
        <>
          <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => { void handleLocalImage(e.target.files?.[0]); e.target.value = ""; }} />
          {tools.map((tool) => (
            <Button key={tool.key} variant="ghost" icon={tool.icon} className="btn-icon" title={tool.title} aria-label={tool.label} onClick={tool.onClick} />
          ))}
        </>
      }
    >
      <div className="relative rounded-md overflow-hidden aspect-video flex items-center justify-center" style={{ background: "var(--inset)", border: "1px solid var(--border)" }}>
        {hasFrame ? (
          <img src={ipcDataUrl || apiClient.previewUrl(previewTs)} alt="游戏画面" className="w-full h-full object-contain" onError={() => {
            if (!ipcDataUrl) {
              void apiClient.getPreviewDataUrl().then((r) => { if (r.ok && r.data_url) setIpcDataUrl(r.data_url); else setImgError(true); }).catch(() => setImgError(true));
            } else { setImgError(true); }
          }} />
        ) : !apiConnected ? (
          <EmptyState title="正在连接本地服务…" />
        ) : !detected ? (
          <div className="flex flex-col items-center gap-2.5 p-4 text-center">
            <EmptyState title="等待《崩坏：星穹铁道》启动" />
            <Button variant="primary" icon={<ImagePlus className="w-3.5 h-3.5" />} onClick={() => fileRef.current?.click()}>上传本地截图测试识别</Button>
          </div>
        ) : (
          <EmptyState title="点击截图识别获取实时画面" />
        )}
      </div>
    </Panel>
  );
}
