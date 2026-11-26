# -*- coding: utf-8 -*-
"""
api/event_bus.py - 线程安全异步主题事件总线

允许后台引擎线程（同步调用）安全广播事件给所有 WebSocket 客户端与内部插件监听器。
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set


class EventBus:
    """支持同步线程发布 + 异步 WebSocket 订阅的轻量事件总线"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queues: Set[asyncio.Queue] = set()
        self._hooks: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._loop = loop

    def subscribe(self, maxsize: int = 200) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._queues.add(q)
        return q

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._queues.discard(queue)

    def add_hook(self, topic: str, callback: Callable[[Dict[str, Any]], None]) -> None:
        """供后端插件/扩展监听特定主题事件"""
        with self._lock:
            self._hooks.setdefault(topic, []).append(callback)

    def remove_hook(self, topic: str, callback: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            hooks = self._hooks.get(topic)
            if hooks and callback in hooks:
                hooks.remove(callback)

    def publish(self, topic: str, payload: Any) -> Dict[str, Any]:
        """线程安全发布事件（可在任意工作线程或异步协程中调用）"""
        event = {
            "topic": topic,
            "ts": time.time(),
            "data": payload,
        }
        with self._lock:
            loop = self._loop
            queues = list(self._queues)
            hooks = list(self._hooks.get(topic, [])) + list(self._hooks.get("*", []))

        for cb in hooks:
            try:
                cb(event)
            except Exception:
                pass

        if loop is not None and not loop.is_closed():
            for q in queues:
                try:
                    loop.call_soon_threadsafe(self._put_nowait_drop_oldest, q, event)
                except RuntimeError:
                    pass
        return event

    @staticmethod
    def _put_nowait_drop_oldest(q: asyncio.Queue, event: Dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass
