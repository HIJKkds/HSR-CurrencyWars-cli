import type { WsEnvelope } from "../types/api";

type Listener = (env: WsEnvelope) => void;

const RECONNECT_BACKOFF_MS = [400, 800, 1200, 2000];

export class EventStreamClient {
  private url: string;
  private ws: WebSocket | null = null;
  private timer: number | null = null;
  private closed = false;
  private connected = false;
  private attempt = 0;
  private listeners = new Set<Listener>();
  private stateListeners = new Set<(connected: boolean) => void>();

  constructor(url: string) {
    this.url = url;
  }

  isConnected(): boolean {
    return this.connected && this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  onEvent(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  onConnectionChange(fn: (connected: boolean) => void): () => void {
    this.stateListeners.add(fn);
    return () => this.stateListeners.delete(fn);
  }

  connect(): void {
    this.closed = false;
    this.openSocket();
  }

  reconnectNow(): void {
    this.closed = false;
    this.clearTimer();
    this.attempt = 0;
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      return;
    }
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      try {
        old.close();
      } catch {
        // ignore
      }
    }
    this.openSocket();
  }

  disconnect(): void {
    this.closed = true;
    this.clearTimer();
    const cur = this.ws;
    this.ws = null;
    this.setConnected(false);
    if (cur) {
      try {
        cur.close();
      } catch {
        // ignore
      }
    }
  }

  private clearTimer(): void {
    if (this.timer !== null) {
      window.clearTimeout(this.timer);
      this.timer = null;
    }
  }

  private setConnected(next: boolean): void {
    if (this.connected === next) return;
    this.connected = next;
    this.stateListeners.forEach((fn) => fn(next));
  }

  private scheduleReconnect(): void {
    if (this.closed) return;
    this.clearTimer();
    const idx = Math.min(this.attempt, RECONNECT_BACKOFF_MS.length - 1);
    const delay = RECONNECT_BACKOFF_MS[idx];
    this.attempt += 1;
    this.timer = window.setTimeout(() => {
      this.timer = null;
      this.openSocket();
    }, delay);
  }

  private openSocket(): void {
    if (this.closed) return;
    if (
      this.ws &&
      (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }
    this.clearTimer();

    try {
      const ws = new WebSocket(this.url);
      this.ws = ws;

      ws.onopen = () => {
        if (this.ws !== ws) return;
        this.attempt = 0;
        this.setConnected(true);
      };

      ws.onmessage = (ev) => {
        if (this.ws !== ws) return;
        try {
          const parsed = JSON.parse(ev.data) as WsEnvelope;
          if (parsed.topic === "ping") return;
          this.listeners.forEach((fn) => fn(parsed));
        } catch {
          // ignore malformed messages
        }
      };

      ws.onclose = () => {
        if (this.ws !== ws) return;
        this.ws = null;
        this.setConnected(false);
        this.scheduleReconnect();
      };

      ws.onerror = () => {
        if (this.ws !== ws) return;
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          try {
            ws.close();
          } catch {
            // ignore
          }
        }
      };
    } catch {
      this.ws = null;
      this.setConnected(false);
      this.scheduleReconnect();
    }
  }
}
