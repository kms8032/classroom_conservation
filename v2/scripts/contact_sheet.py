"""
날짜 × 카메라 폴더 축소 사진 한 장 만들기 (카메라 번호가 바뀐 날짜 찾기용).

행 = 날짜, 열 = 카메라 폴더(cam1, cam2 ...). 칸마다 그날 --at 시각에 가장 가까운 사진을 넣는다.
카메라마다 구도가 다르므로, 번호가 바뀐 날부터 같은 열의 구도가 갑자기 달라진다.
그 날짜와 "어느 구도가 어느 열로 갔는지"를 보고 config/cameras.json을 채운다.

일부러 매핑을 쓰지 않고 폴더 이름 그대로 보여 준다. 매핑을 정하려고 보는 화면이기 때문이다.
결과 사진에는 학생이 찍혀 있을 수 있어 v2/data/(커밋 안 됨)에 저장한다.

실행 (v2 폴더에서):
    uv run python -m scripts.contact_sheet --room 301
    uv run python -m scripts.contact_sheet --room 301 --start 2026-11-01 --end 2026-11-30 --at 13:00
"""

import argparse
from datetime import date, datetime, time
from pathlib import Path

import cv2
import numpy as np

from frames.snapshot_source import parse_capture_time
from scripts.data_root import resolve_data_root

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "contact_sheets"
LABEL_WIDTH = 130     # 왼쪽 날짜 칸 폭 (px)
HEADER_HEIGHT = 30    # 위쪽 폴더 이름 칸 높이 (px)
BACKGROUND = 40       # 사진이 없는 칸 색 (어두운 회색)


def nearest_photo(day_dir: Path, target: time) -> tuple[Path, datetime] | None:
    """그날 폴더에서 target 시각에 가장 가까운 사진. 없으면 None."""
    target_at = datetime.combine(date.fromisoformat(day_dir.name), target)
    best = None
    for path in day_dir.iterdir():
        if path.name.startswith("._") or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        captured_at = parse_capture_time(day_dir.name, path.stem)
        if captured_at is None:
            continue
        gap = abs(captured_at - target_at)
        if best is None or gap < best[0]:
            best = (gap, path, captured_at)
    return (best[1], best[2]) if best else None


def fit_cell(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """비율을 지켜 칸 안에 맞추고 남는 곳은 검게 채운다 (광각 3632x1632와 일반 1920x1080이 섞이므로)."""
    cell = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                         interpolation=cv2.INTER_AREA)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    cell[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return cell


def put_text(canvas: np.ndarray, text: str, x: int, y: int, scale: float = 0.5) -> None:
    # cv2.putText는 한글을 못 그리므로 라벨은 숫자·영문만 쓴다
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="날짜 × 카메라 폴더 축소 사진")
    parser.add_argument("--root", help="스냅샷 최상위 폴더. 없으면 .env의 DATA_ROOT")
    parser.add_argument("--room", default="301")
    parser.add_argument("--start", help="이 날짜부터 (YYYY-MM-DD)")
    parser.add_argument("--end", help="이 날짜까지 (YYYY-MM-DD)")
    parser.add_argument("--at", default="12:00", help="날마다 이 시각에 가까운 사진 (HH:MM). 낮 시간이 구도 보기 좋다")
    parser.add_argument("--cell-width", type=int, default=240)
    parser.add_argument("--out", help="저장 경로. 없으면 v2/data/contact_sheets/<room>_<at>.jpg")
    args = parser.parse_args()

    root = resolve_data_root(args.root)
    room_dir = root / args.room
    if not room_dir.is_dir():
        raise SystemExit(f"강의실 폴더가 없습니다: {room_dir}")
    target = datetime.strptime(args.at, "%H:%M").time()
    start = date.fromisoformat(args.start) if args.start else date.min
    end = date.fromisoformat(args.end) if args.end else date.max

    folders = sorted(p for p in room_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    days = sorted({
        d.name for folder in folders for d in folder.iterdir()
        if d.is_dir() and _is_day(d.name) and start <= date.fromisoformat(d.name) <= end
    })
    if not days:
        raise SystemExit("범위 안에 날짜 폴더가 없습니다.")

    cell_w = args.cell_width
    cell_h = cell_w * 9 // 16
    canvas = np.zeros((HEADER_HEIGHT + cell_h * len(days), LABEL_WIDTH + cell_w * len(folders), 3), np.uint8)
    for col, folder in enumerate(folders):
        put_text(canvas, folder.name, LABEL_WIDTH + col * cell_w + 8, 20)

    for row, day in enumerate(days):
        top = HEADER_HEIGHT + row * cell_h
        put_text(canvas, day, 8, top + cell_h // 2)
        for col, folder in enumerate(folders):
            left = LABEL_WIDTH + col * cell_w
            found = nearest_photo(folder / day, target) if (folder / day).is_dir() else None
            image = cv2.imread(str(found[0])) if found else None
            if image is None:
                canvas[top:top + cell_h, left:left + cell_w] = BACKGROUND
                put_text(canvas, "no photo", left + 8, top + 20, 0.45)
                continue
            canvas[top:top + cell_h, left:left + cell_w] = fit_cell(image, cell_w, cell_h)
            # 실제로 쓴 사진의 시각을 적는다. --at과 많이 다르면 그날 수집이 끊겼다는 뜻
            put_text(canvas, f"{found[1]:%H:%M}", left + 6, top + cell_h - 8, 0.45)
        # 날짜 사이 구분선
        cv2.line(canvas, (0, top), (canvas.shape[1], top), (90, 90, 90), 1)

    out = Path(args.out) if args.out else OUT_DIR / f"{args.room}_{args.at.replace(':', '')}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(days)}일 × {len(folders)}개 폴더 → {out}")


def _is_day(name: str) -> bool:
    try:
        date.fromisoformat(name)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    main()
