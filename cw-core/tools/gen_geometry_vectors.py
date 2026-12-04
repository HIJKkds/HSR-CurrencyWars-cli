# -*- coding: utf-8 -*-
"""Generate the Python<->Rust geometry golden vectors consumed by tests/geometry_vectors.rs."""
from __future__ import annotations
import json
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
CW_CORE = os.path.dirname(HERE)
AUTOCHESS = os.path.join(os.path.dirname(CW_CORE), "autochess")
sys.path.insert(0, AUTOCHESS)
from core.infra.geometry import (  # noqa: E402
    CoordinateTransformer,
    WindowGeometry,
    get_anchor_pos,
    get_content_viewport,
    normalized_box_to_pixels,
)
from core.agent_bridge.protocol import round_box, round_center  # noqa: E402
def _box_iou_xyxy(a, b):
    """Verbatim copy of yolo_runtime.py::_box_iou_xyxy."""
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = float(iw * ih)
    union = float(max(1, (a[2] - a[0]) * (a[3] - a[1]))) + float(max(1, (b[2] - b[0]) * (b[3] - b[1]))) - inter
    return inter / union if union > 0.0 else 0.0
RESOLUTIONS = [
    (1920, 1080), (2560, 1440), (1280, 720), (2560, 1080), (3440, 1440),
    (3840, 1080), (1920, 1200), (2562, 1479), (1280, 961), (1600, 900),
    (1366, 768), (1024, 768), (4096, 2160), (720, 480), (1, 1),
]
ANCHORS = [
    (0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (0.0475, 0.85), (0.9525, 0.85),
    (0.02, 0.5), (0.125, 0.3333), (0.7654, 0.1234), (0.333, 0.667),
    (0.999, 0.001), (0.4999, 0.5001),
]
NORM_BOXES = [
    [0.1, 0.2, 0.3, 0.4], [0.0475, 0.85, 0.9525, 0.87], [0.0, 0.0, 1.0, 1.0],
    [0.3333, 0.4444, 0.5555, 0.6666], [0.9, 0.1, 0.2, 0.8],
]
# (hwnd, win_rect, (cli_w, cli_h), client_origin, desktop)
GEOMETRIES = [
    (1001, (100, 50, 2020, 1130), (1920, 1080), (100, 50), (1920, 1080)),
    (1002, (0, 0, 1936, 1119), (1920, 1080), (8, 31), (2560, 1440)),
    (1003, (-100, -30, 2470, 1410), (1920, 1040), (-92, 1), (2560, 1440)),
    (1004, (200, 100, 2776, 1219), (2560, 1080), (208, 131), (2560, 1080)),
    (1005, (0, 0, 1296, 759), (1280, 720), (8, 31), (1280, 720)),
    (1006, (0, 0, 1940, 1140), (1920, 1080), (10, 60), (1920, 1200)),
]
CAP_POINTS = [
    (0.0, 0.0), (1.0, 1.0), (959.5, 539.5), (1919.0, 1079.0),
    (123.4, 456.7), (0.5, 0.5), (2559.0, 1079.0), (639.25, 359.75),
]
IOU_PAIRS = [
    ((0, 0, 100, 100), (0, 0, 100, 100)), ((0, 0, 100, 100), (50, 50, 150, 150)),
    ((0, 0, 100, 100), (100, 100, 200, 200)), ((10, 10, 20, 20), (30, 30, 40, 40)),
    ((0, 0, 1, 1), (0, 0, 1, 1)), ((-50, -50, 50, 50), (0, 0, 100, 100)),
    ((100, 100, 0, 0), (0, 0, 100, 100)),
]
CENTERS = [((0, 0, 100, 50), None), ((0, 0, 101, 51), None), ((10, 20, 30, 40), (999, 999)),
            ((0, 0, 3, 3), (4, 4)), ((5, 5, 6, 6), None)]
def main() -> None:
    payload = {k: [] for k in ("viewports", "anchors", "norm_boxes", "geometries",
                              "capture_to_client", "capture_to_screen", "box_iou", "box_center")}
    payload["meta"] = {
        "generator": "cw-core/tools/gen_geometry_vectors.py",
        "python": sys.version.split()[0],
        "sources": [
            "autochess/core/infra/geometry.py",
            "autochess/core/agent_bridge/protocol.py",
            "autochess/core/perception/_recognizer/yolo_runtime.py::_box_iou_xyxy (verbatim copy)",
        ],
        "tolerance_px": 0,
    }
    for sw, sh in RESOLUTIONS:
        ox, oy, vw, vh = get_content_viewport(sw, sh)
        payload["viewports"].append(dict(screen_w=sw, screen_h=sh, offset_x=ox, offset_y=oy, vp_w=vw, vp_h=vh))
        for ax, ay in ANCHORS:
            px, py = get_anchor_pos((ax, ay), sw, sh)
            payload["anchors"].append(dict(screen_w=sw, screen_h=sh, ax=ax, ay=ay, x=px, y=py))
        for nb in NORM_BOXES:
            payload["norm_boxes"].append(dict(screen_w=sw, screen_h=sh, norm=list(nb),
                                              box=list(normalized_box_to_pixels(nb, sw, sh))))
    for hwnd, win_rect, cli, origin, desktop in GEOMETRIES:
        geom = WindowGeometry(hwnd=hwnd, win_rect=win_rect, cli_rect=(0, 0, cli[0], cli[1]),
                              client_origin=origin, desktop_size=desktop)
        payload["geometries"].append(dict(
            hwnd=hwnd, win_rect=list(win_rect), cli_w=cli[0], cli_h=cli[1],
            client_origin=list(origin), desktop=list(desktop),
            border_left=geom.border_left, title_bar_height=geom.title_bar_height,
            border_right=geom.border_right, border_bottom=geom.border_bottom,
            win_w=geom.win_width, win_h=geom.win_height,
            cli_width=geom.cli_width, cli_height=geom.cli_height,
        ))
        for cw, ch in ((geom.win_width, geom.win_height), (geom.cli_width, geom.cli_height), (0, 0)):
            for cx, cy in CAP_POINTS:
                if cw and cw < max(geom.border_left, 1) + 1:
                    continue
                rx, ry = CoordinateTransformer.capture_to_client(cx, cy, geom, cw, ch)
                payload["capture_to_client"].append(dict(hwnd=hwnd, cap_w=cw, cap_h=ch,
                                                         cap_x=cx, cap_y=cy, x=rx, y=ry))
                sx, sy = CoordinateTransformer._to_screen(geom, cx, cy, cap_w=cw or None, cap_h=ch or None)
                payload["capture_to_screen"].append(dict(hwnd=hwnd, cap_w=cw, cap_h=ch,
                                                         cap_x=cx, cap_y=cy, x=sx, y=sy))
    payload["box_iou"] = [dict(a=list(a), b=list(b), iou=_box_iou_xyxy(a, b)) for a, b in IOU_PAIRS]
    for box, center in CENTERS:
        rb = round_box(list(box))
        rc = round_center(None if center is None else list(center), box=rb)
        payload["box_center"].append(dict(box=list(box), center_in=None if center is None else list(center),
                                          rounded_box=rb, center=list(rc)))
    out_path = os.path.join(CW_CORE, "tests", "data", "geometry_vectors.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")
    total = sum(len(v) for k, v in payload.items() if k != "meta")
    print(f"wrote {out_path} ({total} vectors)")
if __name__ == "__main__":
    main()
