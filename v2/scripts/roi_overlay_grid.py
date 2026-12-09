"""
좌석 ROI(논리 카메라) × 스냅샷 폴더 격자 그리기 (카메라 번호 매핑 확인용).

행 = 좌석 ROI를 가진 논리 카메라(CCTV 1, 2 ...), 열 = 스냅샷 폴더(cam1, cam2 ...).
칸마다 "그 폴더 사진 위에 그 카메라의 좌석 ROI"를 그린다.
ROI가 의자·책상 위에 딱 맞는 칸이 올바른 짝이다.

contact_sheet.py는 "언제 바뀌었나"를 보고, 이 스크립트는 "무엇이 무엇으로 바뀌었나"를 본다.
매핑을 정하려는 도구라서 cameras.json을 쓰지 않고 모든 조합을 다 그린다 (정답을 가정하지 않기 위함).
사람이 적은 시각(예: 새벽 07시)이 책상 모양이 잘 보인다. 결과에는 학생이 찍힐 수 있어 v2/data/에 저장한다.

실행 (v2 폴더에서):
    uv run python -m scripts.roi_overlay_grid --room 301 --day 2026-12-04 --at 07:00
"""

import argparse
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np

from scripts.contact_sheet import nearest_photo
from scripts.data_root import resolve_data_root
from seat.seat_roi_loader import load_seat_rois

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "roi_overlay"
CELL_W, CELL_H = 640, 360   # 칸 크기. 좌석 번호를 읽으려면 이 정도는 필요하다


def draw_cell(image: np.ndarray, seats: dict[str, list[list[int]]], title: str) -> np.ndarray:
    """원본 크기(1920x1080, ROI 좌표 기준)에서 그린 뒤 줄인다. 줄인 뒤 그리면 좌표를 다시 계산해야 한다."""
    canvas = image.copy()
    for seat_id, polygon in seats.items():
        points = np.array(polygon, np.int32)
        cv2.polylines(canvas, [points], True, (0, 0, 255), 6)
        center = tuple(int(v) for v in points.mean(axis=0))
        cv2.putText(canvas, seat_id, center, cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    # cv2.putText는 한글을 못 그려서 영문 라벨만 쓴다
    cv2.putText(canvas, title, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 6)
    return cv2.resize(canvas, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)


def main() -> None:
    parser = argparse.ArgumentParser(description="좌석 ROI × 스냅샷 폴더 격자")
    parser.add_argument("--root", help="스냅샷 최상위 폴더. 없으면 .env의 DATA_ROOT")
    parser.add_argument("--room", default="301")
    parser.add_argument("--day", required=True, help="사진 날짜 (YYYY-MM-DD)")
    parser.add_argument("--at", default="07:00", help="이 시각에 가장 가까운 사진 (HH:MM)")
    parser.add_argument("--out", help="저장 경로. 없으면 v2/data/roi_overlay/<room>_<day>_<at>.jpg")
    args = parser.parse_args()

    room_dir = resolve_data_root(args.root) / args.room
    date.fromisoformat(args.day)  # 날짜 형식이 틀리면 여기서 바로 멈춘다
    target = datetime.strptime(args.at, "%H:%M").time()
    seat_rois = load_seat_rois(args.room)  # 광각처럼 좌석이 없는 카메라는 이미 빠져 있다

    # 좌석 카메라 사진(1920x1080)만 비교한다. 광각 폴더는 크기가 달라 ROI가 맞을 수 없다
    folders = []
    for folder in sorted(p for p in room_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        found = nearest_photo(folder / args.day, target) if (folder / args.day).is_dir() else None
        image = cv2.imread(str(found[0])) if found else None
        if image is not None and image.shape[:2] == (1080, 1920):
            folders.append((folder.name, image))
    if not folders:
        raise SystemExit(f"{args.day}에 1920x1080 사진이 있는 폴더가 없습니다.")

    rows = []
    for camera_name, seats in sorted(seat_rois.items()):
        label = camera_name.replace(" ", "")
        rows.append(np.hstack([draw_cell(img, seats, f"ROI {label} / {name}") for name, img in folders]))

    out = Path(args.out) if args.out else OUT_DIR / f"{args.room}_{args.day}_{args.at.replace(':', '')}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(rows)}개 카메라 ROI × {len(folders)}개 폴더 → {out}")


if __name__ == "__main__":
    main()
