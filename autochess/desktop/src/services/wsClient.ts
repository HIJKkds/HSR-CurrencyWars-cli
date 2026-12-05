import type { WsEnvelope } from "../types/api";
type Listener = (env: WsEnvelope) => void;
const RECONNECT_BACKOFF_MS = [400, 800, 1200, 2000];
const WATCHDOG_TIMEOUT_MS = 18000;
export class EventStreamClient {
  private url: string;
  private ws: WebSocket | null = null;
  private timer: number | null = null;
  private watchdogTimer: number | null = null;
  private closed = false;
  private connected = false;
  private attempt = 0;
  private listeners = new Set<Listener>();
  private stateListeners = new Set<(connected: boolean) => void>();
  constructor(url: string) { this.url = url; }
  setUrl(url: string): void {
    if (this.url === url) return;
    this.url = url;
    if (!this.closed) { this.dropSocket(); this.openSocket(); }
  }
  isConnected(): boolean { return this.connected && this.ws !== null && this.ws.readyState === WebSocket.OPEN; }
  onEvent(fn: Listener): () => void { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  onConnectionChange(fn: (connected: boolean) => void): () => void { this.stateListeners.add(fn); return () => this.stateListeners.delete(fn); }
  connect(): void { this.closed = false; this.openSocket(); }
  reconnectNow(): void {
    this.closed = false; this.clearTimer(); this.attempt = 0;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) return;
    this.dropSocket(); this.openSocket();
  }
  disconnect(): void { this.closed = true; this.clearTimer(); this.clearWatchdog(); const cur = this.ws; this.ws = null; this.setConnected(false); this.closeQuietly(cur); }
  private closeQuietly(ws: WebSocket | null): void { if (!ws) return; try { ws.close(); } catch { /* 忽略关闭异常 */ } }
  private dropSocket(): void { this.clearWatchdog(); const cur = this.ws; this.ws = null; this.setConnected(false); this.closeQuietly(cur); }
  private clearTimer(): void { if (this.timer === null) return; window.clearTimeout(this.timer); this.timer = null; }
  private clearWatchdog(): void { if (this.watchdogTimer === null) return; window.clearTimeout(this.watchdogTimer); this.watchdogTimer = null; }
  private resetWatchdog(): void {
    this.clearWatchdog();
    if (this.closed) return;
    this.watchdogTimer = window.setTimeout(() => {
      this.watchdogTimer = null;
      if (this.closed || !this.ws) return;
      this.dropSocket();
      this.scheduleReconnect();
    }, WATCHDOG_TIMEOUT_MS);
  }
  private setConnected(next: boolean): void {
    if (this.connected === next) return;
    this.connected = next;
    this.stateListeners.forEach((fn) => fn(next));
  }
  private scheduleReconnect(): void {
    if (this.closed) return;
    this.clearTimer();
    const delay = RECONNECT_BACKOFF_MS[Math.min(this.attempt, RECONNECT_BACKOFF_MS.length - 1)];
    this.attempt += 1;
    this.timer = window.setTimeout(() => { this.timer = null; this.openSocket(); }, delay);
  }
  private openSocket(): void {
    if (this.closed) return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) return;
    this.clearTimer();
    try {
      const ws = new WebSocket(this.url);
      this.ws = ws;
      ws.onopen = () => { if (this.ws !== ws) return; this.attempt = 0; this.resetWatchdog(); this.setConnected(true); };
      ws.onmessage = (ev) => {
        if (this.ws !== ws) return;
        this.resetWatchdog();
        try {
          const parsed = JSON.parse(ev.data) as WsEnvelope;
          if (parsed.topic === "ping") return;
          this.listeners.forEach((fn) => fn(parsed));
        } catch { /* 忽略畸形消息 */ }
      };
      ws.onclose = () => { if (this.ws !== ws) return; this.clearWatchdog(); this.ws = null; this.setConnected(false); this.scheduleReconnect(); };
      ws.onerror = () => { if (this.ws !== ws) return; if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) this.closeQuietly(ws); };
    } catch { this.clearWatchdog(); this.ws = null; this.setConnected(false); this.scheduleReconnect(); }
  }
}
