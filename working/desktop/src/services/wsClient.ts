import type { WsEnvelope } from "../types/api";

type Listener = (env: WsEnvelope) => void;

export class EventStreamClient {
  private url: string;
  private ws: WebSocket | null = null;
  private timer: number | null = null;
  private closed = false;
  private listeners = new Set<Listener>();
  private stateListeners = new Set<(connected: boolean) => void>();

  constructor(url: string) {
    this.url = url;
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

  disconnect(): void {
    this.closed = true;
    if (this.timer !== null) {
      window.clearTimeout(this.timer);
      this.timer = null;
    }
    this.ws?.close();
    this.ws = null;
  }

  private openSocket(): void {
    if (this.closed) return;
    try {
      const ws = new WebSocket(this.url);
      this.ws = ws;

      ws.onopen = () => {
        this.stateListeners.forEach((fn) => fn(true));
      };

      ws.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data) as WsEnvelope;
          if (parsed.topic === "ping") return;
          this.listeners.forEach((fn) => fn(parsed));
        } catch {
          // ignore malformed messages
        }
      };

      ws.onclose = () => {
        this.stateListeners.forEach((fn) => fn(false));
        if (!this.closed) {
          this.timer = window.setTimeout(() => this.openSocket(), 2000);
        }
      };

      ws.onerror = () => {
        ws.close();
      };
    } catch {
      this.stateListeners.forEach((fn) => fn(false));
      if (!this.closed) {
        this.timer = window.setTimeout(() => this.openSocket(), 2500);
      }
    }
  }
}
