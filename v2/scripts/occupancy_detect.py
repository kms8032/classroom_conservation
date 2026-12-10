"""
재생 시험(occupancy_replay.py)의 1단계: 스냅샷 묶음마다 YOLO 검출과 조명 판정을 한 번만 돌려 캐시에 저장한다.

왜 두 단계로 나누나
- YOLO는 묶음 수천 개에 수십 분 걸린다. 재생(RoomWatcher)은 몇 초면 끝난다.
- 재생에서는 "폐쇄 보고를 하나씩 지우기"(가짜 누락)처럼 같은 검출로 수십 번 다시 돌려야 한다.
- 그래서 검출은 캐시에 두고, 사람 수 세는 방식(ROI 안만 / 어디든)·conf는 재생 단계에서 고른다
  (person_count_eval.py와 같은 생각: 검출 뒤의 판정은 YOLO를 다시 돌릴 필요가 없다).

검출 설정은 feat/person-count에서 고른 조합(CHOSEN): 좌석 카메라 1280, 광각 3분할-1280, conf_min 0.25.
조명은 feat/light의 judge_light (판정용 CCTV 4 → 예비 CCTV 1). 둘 다 빠진 날(301호 10·11월)은 "알 수 없음".

캐시: data/occupancy/detect_<room>_<시작>_<끝>.pkl (커밋 안 함, 사진 경로 없이 숫자만)
    {"room", "every_minutes", "items": {시각: {"missing": [...], "sizes": {카메라: (w, h)},
                                              "detections": {카메라: [Detection]}, "light": LightReading}}}
중간에 멈춰도 이어서 돈다 (이미 있는 시각은 건너뜀, 100묶음마다 저장).

실행 (v2 폴더에서, 3050에서 수십 분 → 백그라운드 권장):
    uv run python -m scripts.occupancy_detect --room 301 --start 2026-10-22 --end 2026-12-04
"""

import argparse
import os
import pickle
from datetime import date, datetime, time
from pathlib import Path

from detect.person_detector import PersonDetector
from detect.tiling import detect_wide
from frames import SnapshotSource
from light import judge_light, load_light_config
from scripts.data_root import resolve_data_root
from scripts.person_count_eval import CHOSEN, MODEL, WIDE_METHODS, room_cameras

V2 = Path(__file__).resolve().parent.parent
OUT_DIR = V2 / "data" / "occupancy"
EVERY_MINUTES = 10   # 수집 기본 간격 (CLAUDE.md 데이터 규칙)
SAVE_EVERY = 100


def cache_path(room: str, start: date, end: date) -> Path:
    return OUT_DIR / f"detect_{room}_{start}_{end}.pkl"


def load_cache(path: Path, room: str) -> dict:
    if path.exists():
        cache = pickle.loads(path.read_bytes())
        if cache["room"] == room and cache["every_minutes"] == EVERY_MINUTES:
            return cache
    return {"room": room, "every_minutes": EVERY_MINUTES, "items": {}}


def save(cache: dict, path: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(cache))
    os.replace(tmp, path)   # 쓰는 도중 멈춰도 캐시가 깨지지 않게 다 쓴 뒤 바꿔치기


def main() -> None:
    parser = argparse.ArgumentParser(description="재생 시험용 검출·조명 캐시 만들기")
    parser.add_argument("--room", default="301")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--root", help="스냅샷 최상위 폴더 (없으면 .env의 DATA_ROOT)")
    args = parser.parse_args()

    seat_imgsz, wide_method, _, _ = CHOSEN
    tiles, wide_imgsz = WIDE_METHODS[wide_method]
    seat_cameras, wide_camera = room_cameras(args.room)
    cameras = seat_cameras + ([wide_camera] if wide_camera else [])

    path = cache_path(args.room, args.start, args.end)
    cache = load_cache(path, args.room)
    items = cache["items"]

    source = SnapshotSource(resolve_data_root(args.root), args.room, cameras,
                            start=datetime.combine(args.start, time(0)), end=datetime.combine(args.end, time(23, 59, 59)),
                            every_minutes=EVERY_MINUTES)
    total = len(source)
    print(f"{args.room}호 {args.start}~{args.end}: 묶음 {total}개, 이미 캐시에 {len(items)}개 → {path}")

    detectors = {size: PersonDetector(MODEL, imgsz=size) for size in {seat_imgsz, wide_imgsz}}
    light_config = load_light_config(args.room)
    done_since_save = 0
    for i, bundle in enumerate(source, 1):
        key = bundle.captured_at.replace(second=0, microsecond=0)
        if key in items:
            continue
        entry = {"missing": list(bundle.missing), "sizes": {}, "detections": {},
                 "light": judge_light(bundle, light_config)}
        for camera, frame in bundle.frames.items():
            image = frame.image
            entry["sizes"][camera] = (image.shape[1], image.shape[0])
            if camera == wide_camera:
                entry["detections"][camera] = detect_wide(detectors[wide_imgsz], image, tiles=tiles)
            else:
                entry["detections"][camera] = detectors[seat_imgsz].detect(image)
        items[key] = entry
        done_since_save += 1
        if done_since_save >= SAVE_EVERY:
            save(cache, path)
            done_since_save = 0
        print(f"\r검출 {i}/{total} ({key:%m-%d %H:%M})", end="", flush=True)
    source.close()
    save(cache, path)
    print(f"\n완료: {len(items)}묶음 → {path}")


if __name__ == "__main__":
    main()
