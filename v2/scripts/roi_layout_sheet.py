"""
배치도 + 카메라별 좌석 ROI를 한 장으로 그린다 (어느 카메라가 어디서 무엇을 보나 확인용).

왼쪽: config/<room>.json 배치도 (책상 번호, 카메라 위치·방향, 카메라마다 색)
오른쪽: 카메라 사진 위에 그 카메라의 좌석 ROI (같은 색)

roi_overlay_grid.py는 "모든 폴더 × 모든 ROI" 조합(매핑을 정할 때)이고,
이 스크립트는 매핑이 정해진 뒤 논리 카메라 이름의 사진 한 묶음만 그린다.
사진: 그림자 운영이 저장한 폴더(data/shadow/<room>/<날짜>/<시각_이유>/CCTV1.jpg …, 이미 논리 이름).
결과에 학생이 찍힐 수 있어 v2/data/에 저장한다 (커밋 안 함).

실행 (v2 폴더에서):
    uv run python -m scripts.roi_layout_sheet --room 301 --photos data/shadow/301/2026-12-11/19-38-43_조명반복
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from seat.seat_roi_loader import load_seat_image_sizes, load_seat_rois

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
CELL_W, CELL_H = 800, 450
COLORS = {"CCTV 1": (60, 60, 255), "CCTV 2": (60, 200, 60), "CCTV 3": (255, 140, 0), "CCTV 4": (0, 200, 255)}  # BGR


def draw_layout(room: str, height: int) -> np.ndarray:
    """배치도: 책상(번호), 카메라(점 + 바라보는 방향 화살표). angle은 배치도 편집기 기준 도(시계 방향, 0 = 오른쪽)."""
    plan = json.loads((CONFIG_DIR / f"{room}.json").read_text(encoding="utf-8"))
    scale = height / plan["mapH"]
    img = np.full((height, int(plan["mapW"] * scale), 3), 255, np.uint8)
    cams = {o["id"]: o for o in plan["objects"] if o["type"] == "cctv"}
    for o in plan["objects"]:
        x, y, w, h = (int(o[k] * scale) for k in ("x", "y", "w", "h"))
        if o["type"] == "desk":
            # 책상은 그 좌석을 보는 첫 카메라 색으로 옅게 칠한다
            owner = cams.get((o.get("cctvIds") or [None])[0])
            color = COLORS.get(owner["label"], (200, 200, 200)) if owner else (200, 200, 200)
            light = tuple(int(255 - (255 - c) * 0.35) for c in color)
            cv2.rectangle(img, (x, y), (x + w, y + h), light, -1)
            cv2.rectangle(img, (x, y), (x + w, y + h), (90, 90, 90), 1)
            cv2.putText(img, o["label"], (x + w // 2 - 12, y + h // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        elif o["type"] == "chair":
            cv2.circle(img, (x + w // 2, y + h // 2), max(4, w // 4), (190, 190, 190), 1)
    for o in cams.values():
        cx, cy = int((o["x"] + o["w"] / 2) * scale), int((o["y"] + o["h"] / 2) * scale)
        color = COLORS.get(o["label"], (0, 0, 0))
        a = math.radians(o.get("angle", 0))
        tip = (int(cx + 90 * math.cos(a)), int(cy + 90 * math.sin(a)))
        cv2.arrowedLine(img, (cx, cy), tip, color, 4, tipLength=0.3)
        cv2.circle(img, (cx, cy), 14, color, -1)
        cv2.putText(img, o["label"], (max(5, cx - 50), cy + (40 if cy < height / 2 else -25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
    cv2.putText(img, f"{room} layout (config/{room}.json)", (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return img


def draw_camera(room: str, camera: str, photo: Path, rois: dict, sizes: dict) -> np.ndarray:
    """사진 위에 좌석 ROI 다각형과 좌석 번호. ROI는 원본 해상도 좌표라 사진 크기에 맞춰 줄인다."""
    img = cv2.imread(str(photo)) if photo.exists() else None
    if img is None:
        img = np.zeros((CELL_H, CELL_W, 3), np.uint8)
    sw, sh = sizes.get(camera, (img.shape[1], img.shape[0]))
    fx, fy = img.shape[1] / sw, img.shape[0] / sh
    color = COLORS.get(camera, (255, 255, 255))
    overlay = img.copy()
    for seat_id, poly in rois.get(camera, {}).items():
        pts = np.array([[int(px * fx), int(py * fy)] for px, py in poly], np.int32)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img, [pts], True, color, 2)
    img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)   # 반투명 채우기 (책상이 비쳐 보이게)
    for seat_id, poly in rois.get(camera, {}).items():
        mx, my = np.mean(poly, axis=0)
        cv2.putText(img, seat_id, (int(mx * fx) - 10, int(my * fy) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
        cv2.putText(img, seat_id, (int(mx * fx) - 10, int(my * fy) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    img = cv2.resize(img, (CELL_W, CELL_H))
    cv2.rectangle(img, (0, 0), (260, 40), (0, 0, 0), -1)
    cv2.putText(img, camera, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--room", default="301")
    parser.add_argument("--photos", required=True, type=Path, help="CCTV1.jpg … 가 있는 폴더 (논리 카메라 이름)")
    parser.add_argument("--out", type=Path, help="기본: <photos>/roi_layout.jpg")
    args = parser.parse_args()

    rois, sizes = load_seat_rois(args.room), load_seat_image_sizes(args.room)
    cameras = sorted(rois)
    cells = [draw_camera(args.room, cam, args.photos / f"{cam.replace(' ', '')}.jpg", rois, sizes) for cam in cameras]
    while len(cells) % 2:
        cells.append(np.zeros_like(cells[0]))
    grid = np.vstack([np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)])
    layout = draw_layout(args.room, grid.shape[0])
    sheet = np.hstack([layout, np.full((grid.shape[0], 10, 3), 255, np.uint8), grid])

    out = args.out or args.photos / "roi_layout.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out.resolve())


if __name__ == "__main__":
    main()
