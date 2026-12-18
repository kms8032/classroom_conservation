"""
재실 인원 정답지 만들기 (feat/person-count, 기능 4).

같은 시각 묶음마다 확인용 이미지 1장 = 위: 좌석 카메라를 2열 격자로 합침, 아래: 광각(있는 강의실만).
  301호: CCTV 1~4 2x2 + 광각 CCTV 5 / 304호: CCTV 1~3 (광각 없음, 넷째 칸은 비움)
엑셀에는 날짜·시각·사진 링크와 빈 "인원" 칸을 만든다. 사람이 원본 사진만 보고 센다.
"인원" = 좌석 ROI 안 사람 수 (2026-12-08 301호 정답지를 실제로 이렇게 셌다 → 채점 스크립트 기본값 COUNT_MEANS="seat"와 같다).

YOLO 상자를 보며 센다 (2026-12-09 변경, 사용자 결정. --no-detections로 끌 수 있음)
- 처음엔 정답이 탐지에 끌려가지 않게 상자를 그리지 않았다. 그런데 사람도 직접 세면 놓친다
  (301호 12-01 20:00: 처음 0명으로 셌지만 3명). YOLO와 사람은 서로 다른 것을 놓치므로 상자를 보며 세는 편이 빠르고 정확하다.
  CLAUDE.md 라벨링 규칙("자동 라벨을 먼저 달고 사람은 검토하고 고친다")과도 같다.
- 끌려가는 것을 막는 장치:
  - 상자는 conf 0.1 이상 모두 그린다. 초록 = 평가 설정(conf ≥ 0.25)으로 세는 것, 주황 = 0.1~0.25 (놓치기 쉬운 후보)
  - "인원" 칸은 비워 두고 YOLO 수는 옆 "YOLO" 칸에만 적는다 (숫자를 그대로 옮겨 적지 않게)
  - 기준 시트 첫 줄: "상자 없는 사람을 먼저 찾는다" (301호에서 남은 오차는 거의 다 YOLO가 놓친 사람)
  - --blind-every N: N묶음마다 1묶음은 상자 없이 만든다 ("상자" 칸 = 없음). 상자 있음/없음의 정답-YOLO 차이를 비교해
    정답이 YOLO에 끌려갔는지 숫자로 확인한다

일부러 하지 않는 것
- 사람이 있을 것 같은 시각만 고르지 않는다. 탐지로 고르면 탐지가 놓친 사례가 정답지에서 빠지기 때문.
  대신 시간대(--time-range)로만 거른다.
- 빠진 카메라를 다른 시각 사진으로 채우지 않는다. "빠짐"으로 표시하고 엑셀에도 적는다.

일부러 하는 것
- 광각 사진에 구역(config/zones_<room>.json의 교탁 Z1·복도 Z2) 경계선만 얇게 그린다.
  "교탁"·"복도" 칸을 판정과 같은 구역 기준으로 세기 위함이다. 탐지 결과가 아니라서 정답을 끌어당기지 않는다.
- 좌석 카메라 사진에 좌석 ROI 경계선(빨강)과 번호도 얇게 그린다 (2026-12-09 추가). 정답을 "좌석 ROI 안"으로 세므로
  세는 사람이 ROI를 따로 찾아보지 않아도 되게 하기 위함이다. 역시 탐지 결과는 그리지 않는다.

결과 (학생이 찍혀 있으므로 v2/data/ 아래, 커밋 안 됨):
  data/labels/count_<room>_<시작>_<끝>/
    인원정답지.xlsx
    images/<날짜>_<HH-MM>.jpg

그림자 운영 검증 (--shadow, 2026-12-18 추가)
- 그림자 운영이 5분마다 저장한 사진(판정에 쓴 바로 그 화면)으로 만든다. 인원 외에 "ROI 밖 사람", "조명" 칸을 더한다
  → 재실(사람 있음/없음)·조명 정답도 같은 묶음에서 매긴다. 채점은 scripts/shadow_verify_eval.py가 DB 기록과 맞춰 한다
- "촬영시각" 칸(초까지)을 남긴다. DB observations.at과 같은 값이라 그 판정을 정확히 찾을 수 있다
- 그림자 운영의 판정 결과(인원·조명·재실)는 정답지에 넣지 않는다 (정답이 판정에 끌려가지 않게)

실행 (v2 폴더에서):
    uv run python -m scripts.make_count_sheet --room 301 --start 2026-11-30 --end 2026-12-04
    uv run python -m scripts.make_count_sheet --room 304 --start 2026-12-15T20:00 --end 2026-12-18 --every-minutes 20 --time-range 00:00-23:59 --shadow
    uv run python -m scripts.make_count_sheet --room 301 --start 2026-11-30 --end 2026-12-04 --every-minutes 60 --time-range 07:00-23:00
"""

import argparse
from datetime import datetime, time
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from detect.person_detector import PersonDetector
from detect.tiling import detect_wide
from frames.camera_mapping import CameraMapping
from frames.snapshot_source import SnapshotSource
from presence.zone_loader import load_zones
from scripts.data_root import resolve_data_root
from presence.person_count import count_people
from seat.seat_roi_loader import load_seat_image_sizes, load_seat_rois

OUT_ROOT = Path(__file__).resolve().parent.parent / "data" / "labels"
WIDE_CAMERA = "CCTV 5"         # 구역(zones_<room>.json)이 있는 강의실에서만 광각으로 다룬다 (301호)
TILE_W, TILE_H = 960, 540      # 2열로 합치면 가로 1920 (304호 2688x1520도 16:9라 같은 칸에 맞는다)
SHEET_W = TILE_W * 2
JPEG_QUALITY = 85              # 맥북으로 옮길 용량과 사람이 세기에 충분한 화질 사이
MISSING_COLOR = 40             # 빠진 카메라 칸 색 (어두운 회색)

ZONE_COLOR = (255, 160, 0)    # 구역 경계선 (파랑 계열, BGR)
SEAT_COLOR = (60, 60, 255)    # 좌석 ROI 경계선 (빨강 계열)

# YOLO 상자 (평가 설정과 같게: person_count_eval에서 301호 145묶음으로 고른 조합)
MODEL = "yolo26x-pose.pt"
SEAT_IMGSZ = 1280
WIDE_TILES = 3                 # 광각은 3분할
SHOW_CONF = 0.1                # 이 이상은 모두 그린다 (놓치기 쉬운 후보까지 보이게)
COUNT_CONF = 0.25              # 이 이상이 "YOLO" 칸 수에 들어간다 (초록)
SURE_COLOR = (0, 200, 0)
WEAK_COLOR = (0, 165, 255)

RULES = [
    ("먼저", "상자 없는 사람을 먼저 찾는다. 그다음 초록·주황 상자가 정말 사람인지 본다 (YOLO가 놓친 사람이 가장 흔한 오차)"),
    ("상자", "초록 = YOLO가 사람으로 센 것(가운데 점이 기준점), 주황 = 자신 없는 후보. 상자는 참고일 뿐 정답이 아니다"),
    ("", "'YOLO' 칸은 YOLO가 센 좌석 인원이다. '인원' 칸에 그대로 옮겨 적지 말고 사진을 보고 센다"),
    ("", "'상자' 칸이 '없음'인 묶음은 일부러 상자 없이 만든 것이다 (정답이 YOLO에 끌려가는지 확인용). 똑같이 센다"),
    ("인원", "빨간 선 좌석 ROI 안에 있는 사람 수 (앉은 사람, 서 있는 사람 모두). 사람의 몸 가운데(상자 가운데쯤)가 선 안에 있으면 센다. 모니터 위로 머리만 보여도 1명"),
    ("", "한 좌석 ROI 안에 두 사람이 있으면 2명. ROI 밖(통로, 벽 쪽, 출입구)의 사람은 세지 않는다"),
    ("", "여러 카메라에 같은 사람이 보이면 한 번만 센다 (사람 기준으로 센다, 카메라 기준이 아님)"),
    ("", "의자에 걸린 옷, 가방, 인형, 모니터 화면 속 사람, 유리 밖 복도의 사람은 세지 않는다"),
    ("교탁", "광각 사진의 파란 선 Z1 안에 있는 사람 수. 사람의 몸 가운데(상자 가운데쯤)가 선 안에 있으면 센다"),
    ("복도", "광각 사진의 파란 선 Z2(가운데 통로) 안에 있는 사람 수. 기준은 교탁과 같다. 양쪽 벽 통로·출입구는 세지 않는다"),
    ("", "교탁·복도는 '인원'(좌석)과 따로 센다: 좌석 ROI 안 사람은 '인원'에만, 구역 안 사람은 그 구역 칸에만. 0명이어도 0을 적는다"),
    ("", "교탁·복도 칸은 광각이 있는 강의실(301호)에만 있다"),
    ("애매", "확실하지 않은 사람이 있으면 확실한 수만 적고 메모에 '+1 애매'처럼 남긴다"),
    ("빠짐", "'빠진 카메라' 칸에 적힌 카메라는 사진이 없다. 보이는 카메라로만 세고 메모에 '빠짐 때문에 불확실' 등을 남긴다"),
]
# --shadow일 때만 더하는 기준 (재실·조명 정답)
SHADOW_RULES = [
    ("ROI 밖", "좌석 ROI 밖(통로, 벽 쪽, 출입구, 교탁 앞)에 있는 강의실 안 사람 수. '인원'과 겹치지 않게 센다. 0명이어도 0을 적는다"),
    ("", "인원 + ROI 밖 = 강의실 안 사람 수 → 1 이상이면 '사람 있음' 정답이 된다. 유리 밖 복도·모니터 화면 속 사람은 세지 않는다"),
    ("조명", "강의실 천장 조명: 켜짐 / 꺼짐 / 모름 중 고른다. 흑백(적외선) 사진이면 꺼짐. 창밖 햇빛·복도 불빛만 있으면 꺼짐"),
    ("", "모니터·프로젝터 빛만 있고 천장 조명이 꺼져 있으면 꺼짐. 카메라가 모두 빠졌거나 판단이 안 되면 모름"),
]


def parse_time_range(text: str) -> tuple[time, time]:
    """'07:00-23:00' → (time(7), time(23))."""
    start, end = text.split("-")
    return time.fromisoformat(start), time.fromisoformat(end)


def put_label(image: np.ndarray, text: str, x: int, y: int, scale: float = 1.0) -> None:
    """검은 테두리 + 노란 글자 (밝은 사진과 어두운 적외선 사진 모두에서 읽히게)."""
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 2, cv2.LINE_AA)


def fit(image: np.ndarray | None, width: int, height: int, name: str) -> np.ndarray:
    """칸 크기에 맞춘다. 사진이 없으면 회색 칸에 '빠짐'."""
    if image is None:
        cell = np.full((height, width, 3), MISSING_COLOR, dtype=np.uint8)
        put_label(cell, f"{name}  (missing)", 20, height // 2)
        return cell
    cell = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    put_label(cell, name.replace("CCTV ", "CCTV"), 15, 40)
    return cell


def draw_zones(image: np.ndarray, zones) -> np.ndarray:
    """구역 경계선만 얇게 (안을 칠하지 않는다: 사람이 가려지지 않게). 좌표는 원본 픽셀 기준이라 줄이기 전에 그린다."""
    out = image.copy()
    for i, polygon in enumerate(zones.polygons.values()):
        points = np.array(polygon, np.int32)
        cv2.polylines(out, [points], True, ZONE_COLOR, 4, cv2.LINE_AA)
        x, y = points.mean(axis=0)   # 구역 한가운데에 이름 (꼭짓점 기준이면 기운 구역에서 글자가 밖으로 나감)
        put_label(out, f"Z{i + 1}", int(x) - 30, int(y), 1.6)
    return out


def draw_seats(image: np.ndarray, seats: dict) -> np.ndarray:
    """좌석 ROI 경계선과 번호만 얇게 (draw_zones와 같은 이유로 안을 칠하지 않는다)."""
    out = image.copy()
    for seat_id, polygon in seats.items():
        points = np.array(polygon, np.int32)
        cv2.polylines(out, [points], True, SEAT_COLOR, 3, cv2.LINE_AA)
        x, y = points.mean(axis=0)
        put_label(out, seat_id, int(x) - 15, int(y), 1.2)
    return out


def draw_detections(image: np.ndarray, detections) -> np.ndarray:
    """YOLO 상자 (초록 = 세는 것 + 기준점, 주황 = 약한 후보)."""
    out = image.copy()
    for d in detections:
        sure = d.conf >= COUNT_CONF
        color = SURE_COLOR if sure else WEAK_COLOR
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 4 if sure else 3)
        if sure:   # 좌석 판정 기준점(bbox 중심): ROI 경계에 걸친 사람을 셀 때 기준
            cv2.circle(out, (int((d.x1 + d.x2) / 2), int((d.y1 + d.y2) / 2)), 9, color, -1)
    return out


def detect_bundle(detectors: dict, bundle, grid_cameras, wide_camera) -> dict:
    """{카메라: [Detection]} — 평가 설정과 같은 방식 (좌석 imgsz 1280, 광각 3분할)."""
    found = {}
    for camera, frame in bundle.frames.items():
        if camera == wide_camera:
            found[camera] = detect_wide(detectors["wide"], frame.image, tiles=WIDE_TILES)
        elif camera in grid_cameras:
            found[camera] = detectors["seat"].detect(frame.image)
    return found


def room_cameras(room: str) -> tuple[list[str], str | None]:
    """(좌석 카메라 목록, 광각 카메라 또는 None). 강의실마다 카메라 수·광각 유무가 달라서 설정에서 구한다."""
    wide = WIDE_CAMERA if WIDE_CAMERA in load_zones(room) else None
    return [c for c in CameraMapping.from_file().camera_ids(room) if c != wide], wide


def build_sheet_image(bundle, grid_cameras, wide_camera=None, wide_zones=None, seat_rois=None,
                      detections=None) -> np.ndarray:
    """위: 좌석 카메라 2열 격자 / 아래: 광각(있으면, 가로 1920에 맞춰 비율 유지). detections를 주면 상자도 그린다."""
    def image_of(camera: str) -> np.ndarray | None:
        frame = bundle.frames.get(camera)
        if frame is None:
            return None
        seats = (seat_rois or {}).get(camera)
        image = draw_seats(frame.image, seats) if seats else frame.image
        if detections and camera in detections:
            image = draw_detections(image, detections[camera])
        return image

    tiles = [fit(image_of(c), TILE_W, TILE_H, c) for c in grid_cameras]
    if len(tiles) % 2:   # 홀수(304호 3대)면 빈 칸 하나를 채워 2열을 맞춘다
        tiles.append(np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8))
    parts = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]

    if wide_camera:
        wide = image_of(wide_camera)
        if wide is not None and wide_zones is not None:
            wide = draw_zones(wide, wide_zones)
        wide_h = int(SHEET_W * 1632 / 3632) if wide is None else int(SHEET_W * wide.shape[0] / wide.shape[1])
        parts.append(fit(wide, SHEET_W, wide_h, wide_camera))

    sheet = np.vstack(parts)
    put_label(sheet, f"{bundle.room}  {bundle.captured_at:%Y-%m-%d %H:%M}", SHEET_W - 520, 40)
    return sheet


def write_workbook(rows: list[dict], path: Path, zone_names: list[str], shadow: bool = False) -> None:
    """zone_names: 구역 칸 (301호 ["교탁", "복도"], 광각이 없는 304호는 []).
    shadow: 그림자 운영 검증용 칸(ROI 밖, 조명, 촬영시각)을 더한다."""
    wb = Workbook()
    ws = wb.active
    ws.title = "정답"
    extra = ["ROI 밖", "조명"] if shadow else []
    head = ["날짜", "시각", "사진", "인원", *zone_names, *extra, "YOLO", "상자", "빠진 카메라", "메모",
            *(["촬영시각"] if shadow else [])]
    missing_col = head.index("빠진 카메라") + 1
    ws.append(head)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
    for r in rows:
        ws.append([r["date"], r["time"], r["image"], None, *([None] * len(zone_names)), *([None] * len(extra)),
                   r["yolo"], r["boxes"], r["missing"], None, *([r["captured_at"]] if shadow else [])])
        link = ws.cell(row=ws.max_row, column=3)
        link.hyperlink = f"images/{r['image']}"   # 상대 경로라 폴더째 맥북으로 옮겨도 열린다
        link.font = Font(color="0563C1", underline="single")
        if r["missing"]:
            ws.cell(row=ws.max_row, column=missing_col).fill = PatternFill("solid", fgColor="FCE4D6")

    # 인원·교탁·복도 칸은 0 이상의 정수만 받는다 (오타로 분모가 틀어지는 것을 막기 위함)
    count_rule = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="0",
                                showErrorMessage=True, error="0 이상의 정수를 적어 주세요")
    ws.add_data_validation(count_rule)
    last_count_col = get_column_letter(4 + len(zone_names) + (1 if shadow else 0))   # 인원(D) + 구역 칸 (+ ROI 밖)
    count_rule.add(f"D2:{last_count_col}{len(rows) + 1}")
    if shadow:
        # 조명은 세 값 중 하나만 (오타·"on" 같은 다른 표기로 채점이 틀어지지 않게)
        light_col = get_column_letter(head.index("조명") + 1)
        light_rule = DataValidation(type="list", formula1='"켜짐,꺼짐,모름"', showErrorMessage=True,
                                    error="켜짐 / 꺼짐 / 모름 중에서 골라 주세요")
        ws.add_data_validation(light_rule)
        light_rule.add(f"{light_col}2:{light_col}{len(rows) + 1}")

    widths = (12, 8, 22, 8, *([8] * len(zone_names)), *([8] * len(extra)), 7, 7, 16, 30, *([20] if shadow else []))
    for i, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = "A2"

    rules = wb.create_sheet("기준")
    for row in RULES + (SHADOW_RULES if shadow else []):
        if zone_names or not any(z in row[0] + row[1] for z in ("교탁", "복도")):   # 광각이 없으면 구역 규칙은 뺀다
            rules.append(row)
    rules.column_dimensions["A"].width = 12
    rules.column_dimensions["B"].width = 110
    for row in rules.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="재실 인원 정답지(좌석 카메라 격자 + 광각 이미지, 엑셀) 만들기")
    parser.add_argument("--room", default="301")
    parser.add_argument("--root", help="스냅샷 최상위 폴더 (안 주면 .env의 DATA_ROOT)")
    parser.add_argument("--start", required=True, type=datetime.fromisoformat, help="YYYY-MM-DD 또는 YYYY-MM-DDTHH:MM")
    parser.add_argument("--end", required=True, type=datetime.fromisoformat, help="YYYY-MM-DD (그날 포함)")
    parser.add_argument("--every-minutes", type=int, default=30, help="몇 분 간격의 기준 시각마다 한 묶음 (기본 30)")
    parser.add_argument("--time-range", default="07:00-23:00", type=parse_time_range,
                        help="하루 중 이 시간대만 (기본 07:00-23:00, 새벽 0명 사진이 분모를 채우지 않게)")
    parser.add_argument("--no-detections", action="store_true", help="YOLO 상자를 그리지 않는다 (예전 방식)")
    parser.add_argument("--blind-every", type=int, default=30,
                        help="N묶음마다 1묶음은 상자 없이 (끌려감 확인용, 0이면 안 함)")
    parser.add_argument("--shadow", action="store_true",
                        help="그림자 운영 검증용: ROI 밖·조명·촬영시각 칸 추가 (채점은 scripts.shadow_verify_eval)")
    args = parser.parse_args()

    root = resolve_data_root(args.root)
    end = args.end.replace(hour=23, minute=59, second=59)
    grid_cameras, wide_camera = room_cameras(args.room)
    seat_rois = load_seat_rois(args.room)
    no_roi = [c for c in grid_cameras if not seat_rois.get(c)]
    if no_roi:
        print(f"경고: 좌석 ROI가 없는 카메라 {no_roi} — 정답을 'ROI 안'으로 세려면 먼저 roi_draw_pack --seats로 그리세요")
    source = SnapshotSource(root, args.room, grid_cameras + ([wide_camera] if wide_camera else []), start=args.start,
                            end=end, time_range=args.time_range, every_minutes=args.every_minutes)

    out_dir = OUT_ROOT / f"{'shadow' if args.shadow else 'count'}_{args.room}_{args.start:%Y-%m-%d}_{args.end:%Y-%m-%d}"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    wide_zones = load_zones(args.room).get(wide_camera) if wide_camera else None
    zone_names = list(wide_zones.polygons) if wide_zones else []
    detectors = None
    if not args.no_detections:
        detectors = {"seat": PersonDetector(MODEL, imgsz=SEAT_IMGSZ, conf_min=SHOW_CONF),
                     "wide": PersonDetector(MODEL, imgsz=SEAT_IMGSZ, conf_min=SHOW_CONF)}
    zones_by_camera = {wide_camera: wide_zones} if wide_zones else {}
    sizes = load_seat_image_sizes(args.room)
    rows = []
    for i, bundle in enumerate(source):
        name = f"{bundle.captured_at:%Y-%m-%d_%H-%M}.jpg"
        found, yolo = None, None
        if detectors:
            found = detect_bundle(detectors, bundle, grid_cameras, wide_camera)
            yolo = count_people(found, seat_rois, zones_by_camera, conf_sure=COUNT_CONF,
                                seat_image_sizes=sizes).seated
        # 끌려감 확인용: 일정 간격으로 상자 없이 (시각 순서라 하루 중 여러 시간대에 고르게 퍼진다)
        blind = bool(detectors) and args.blind_every > 0 and i % args.blind_every == args.blind_every // 2
        image = build_sheet_image(bundle, grid_cameras, wide_camera, wide_zones, seat_rois,
                                  None if blind else found)
        cv2.imwrite(str(out_dir / "images" / name), image,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        rows.append({"date": f"{bundle.captured_at:%Y-%m-%d}", "time": f"{bundle.captured_at:%H:%M}",
                     "image": name, "missing": ", ".join(bundle.missing),
                     # 기준 시각(묶음 시각)이 아니라 실제 사진 시각. 그림자 운영 사진은 카메라마다 1~2초 다르므로 가장 늦은 것
                     # (DB 판정 시각은 묶음을 받은 시각이라 사진 시각과 같거나 조금 늦다 → 채점에서 ±10초 안 판정을 찾는다)
                     "captured_at": f"{max((f.captured_at for f in bundle.frames.values()), default=bundle.captured_at):%Y-%m-%d %H:%M:%S}",
                     "yolo": None if blind else yolo,
                     "boxes": "-" if not detectors else ("없음" if blind else "있음")})
        print(f"\r묶음 {len(rows)}", end="", flush=True)
    print()
    source.close()

    write_workbook(rows, out_dir / ("검증정답지.xlsx" if args.shadow else "인원정답지.xlsx"), zone_names, args.shadow)
    n_missing = sum(bool(r["missing"]) for r in rows)
    print(f"묶음 {len(rows)}개 (빠진 카메라가 있는 묶음 {n_missing}개) → {out_dir}")
    print(f"맥북으로 옮기기: rsync -av <이 PC>:{out_dir}/ ~/Desktop/{out_dir.name}/")


if __name__ == "__main__":
    main()
