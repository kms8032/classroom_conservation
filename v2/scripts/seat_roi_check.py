"""
폴더별 원본 크기 ROI 겹친 사진 (feat/person-count: 좌석 경계가 지금 카메라 각도에 맞는지 확인).

roi_overlay_grid.py와 다른 점
- grid: 매핑을 "정하려고" 모든 ROI × 모든 폴더를 작게 그린다
- 이 스크립트: 매핑(cameras.json)대로 맞는 짝만, 원본 크기로 그린다. 경계가 몇 픽셀까지 맞는지,
  앉은 사람의 bbox 중심이 ROI 안에 들어올 만한지를 보기 위함이다

폴더마다 한 장씩: cam1~4는 그 카메라의 좌석 ROI, cam5(광각)는 config/zones_<room>.json의 구역(교탁·복도).
구역을 아직 안 그렸으면 사진에 그렇게 적는다.
ROI 선은 얇게, 안쪽은 반투명으로 칠한다. 사람이 가려지지 않게 하기 위함이다.

시각은 두 개를 권장한다: 사람이 없는 이른 아침(책상 모양이 잘 보임) + 사람이 앉아 있는 낮.
결과에는 학생이 찍혀 있으므로 v2/data/roi_overlay/(jpg는 커밋 안 됨)에 저장한다.

실행 (v2 폴더에서):
    uv run python -m scripts.seat_roi_check --day 2026-12-04 --at 07:00 14:00
"""

import argparse
import json
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np

from frames.camera_mapping import CameraMapping
from scripts.contact_sheet import nearest_photo
from scripts.data_root import resolve_data_root
from seat.seat_roi_loader import load_seat_rois

V2 = Path(__file__).resolve().parent.parent
OUT_DIR = V2 / "data" / "roi_overlay"
SEAT_COLOR = (0, 0, 255)     # 빨강 (BGR)
ZONE_COLOR = (255, 160, 0)   # 파랑 계열
FILL_ALPHA = 0.15            # 안쪽 칠하기 투명도. 높이면 경계는 잘 보이지만 사람이 가려진다
LINE_PX = 3


def load_zones(room: str, camera: str) -> dict[str, list[list[int]]]:
    """config/zones_<room>.json의 그 카메라 구역. 파일이나 카메라가 없으면 빈 dict."""
    path = V2 / "config" / f"zones_{room}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(camera, {}).get("zones", {})


def draw_polygons(image: np.ndarray, polygons: dict[str, list[list[int]]], color) -> np.ndarray:
    """반투명 채우기 + 얇은 테두리 + 이름. 좌표는 원본 픽셀 기준이라 원본 위에 그린다."""
    fill = image.copy()
    for polygon in polygons.values():
        cv2.fillPoly(fill, [np.array(polygon, np.int32)], color)
    canvas = cv2.addWeighted(fill, FILL_ALPHA, image, 1 - FILL_ALPHA, 0)
    for name, polygon in polygons.items():
        points = np.array(polygon, np.int32)
        cv2.polylines(canvas, [points], True, color, LINE_PX, cv2.LINE_AA)
        x, y = (int(v) for v in points.mean(axis=0))
        # cv2.putText는 한글을 못 그린다. 구역 이름이 한글이면 번호로 대신 적는다
        label = name if name.isascii() else f"Z{list(polygons).index(name) + 1}"
        cv2.putText(canvas, label, (x - 20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(canvas, label, (x - 20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 2, cv2.LINE_AA)
    return canvas


def put_title(image: np.ndarray, text: str, y: int = 50) -> None:
    cv2.putText(image, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 7, cv2.LINE_AA)
    cv2.putText(image, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="매핑대로 맞는 짝만 원본 크기로 ROI 겹친 사진")
    parser.add_argument("--root", help="스냅샷 최상위 폴더. 없으면 .env의 DATA_ROOT")
    parser.add_argument("--room", default="301")
    parser.add_argument("--day", required=True, help="사진 날짜 (YYYY-MM-DD)")
    parser.add_argument("--at", nargs="+", default=["07:00", "14:00"], help="시각 여러 개 (HH:MM)")
    args = parser.parse_args()

    room_dir = resolve_data_root(args.root) / args.room
    day = date.fromisoformat(args.day)
    folders = CameraMapping.from_file().folders_on(args.room, day)   # 폴더 → 카메라 ID
    seat_rois = load_seat_rois(args.room)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for at in args.at:
        target = datetime.strptime(at, "%H:%M").time()
        for folder, camera in sorted(folders.items()):
            found = nearest_photo(room_dir / folder / args.day, target) if (room_dir / folder / args.day).is_dir() else None
            if not found:
                print(f"{folder} ({camera}) {at}: 사진 없음")
                continue
            path, captured_at = found
            image = cv2.imread(str(path))

            if camera in seat_rois:
                canvas = draw_polygons(image, seat_rois[camera], SEAT_COLOR)
                note = f"seats {len(seat_rois[camera])}"
            else:
                zones = load_zones(args.room, camera)
                canvas = draw_polygons(image, zones, ZONE_COLOR) if zones else image.copy()
                note = (f"zones: " + ", ".join(f"Z{i + 1}={n}" for i, n in enumerate(zones))) if zones \
                    else "no seat ROI / zones not drawn yet"
            # 사진 제목은 영문만 (cv2 한계). 구역 이름(한글)과 Z번호 대응은 터미널 출력에 남긴다
            title_note = note if note.isascii() else f"zones Z1~Z{len(zones)}"
            put_title(canvas, f"{folder} = {camera.replace(' ', '')}  {captured_at:%Y-%m-%d %H:%M:%S}  ({title_note})")

            out = OUT_DIR / f"check_{args.room}_{args.day}_{at.replace(':', '')}_{folder}.jpg"
            cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"{folder} ({camera}) {captured_at:%H:%M:%S} {note} → {out.name}")


if __name__ == "__main__":
    main()
