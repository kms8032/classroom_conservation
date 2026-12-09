"""
광각 천장 자르기 비율(CROP_TOP) 비교 — 교탁 인원 확인용 (feat/person-count).

왜: 광각 사진 위쪽 35%(y < 571)를 천장으로 보고 잘라 왔는데, 교탁 구역 Z1은 y 512~689라서
잘리는 선이 교탁을 가로지른다. 교탁에 선 사람의 상체가 잘려 검출이 약해지는지 확인한다.
(정답지 수정 후 메모: 교탁 사람 미인식 11묶음)

방법: person_count_eval.py와 같은 정답·묶음으로, 광각(CCTV 5)만 자르기 비율을 바꿔 다시 검출한다.
좌석 카메라 검출은 person_count_eval의 캐시를 그대로 쓴다 (좌석 쪽 결과는 바뀌지 않는다).
광각 검출은 data/person/cache_wide_crop_<정답지 폴더>.pkl에 저장해 두 번째부터는 YOLO를 돌리지 않는다.

실행 (v2 폴더에서, person_count_eval.py를 먼저 한 번 돌려 캐시가 있어야 한다):
    uv run python -m scripts.wide_crop_compare data/labels/count_301_2026-11-30_2026-12-04
"""

import argparse
import pickle
from pathlib import Path

from detect.person_detector import PersonDetector
from detect.tiling import detect_wide
from frames.snapshot_source import SnapshotSource
from presence.zone_loader import load_zones
from scripts.data_root import resolve_data_root
from scripts.person_count_eval import (EVERY_MINUTES, MODEL, OUT_DIR, TIME_RANGE, WIDE_CAMERA, WIDE_METHODS,
                                       predict, read_truth)
from seat.seat_roi_loader import load_seat_rois

CROPS = [0.35, 0.30, 0.25, 0.20]     # 0.35 = 지금 값. Z1 위쪽 끝(y 512)은 비율로 0.314
METHODS = ["원본-1280", "3분할-1280"]
CONFS = [0.25, 0.3, 0.4, 0.5]


def run_wide(root: Path, room: str, keys: set) -> dict:
    """{시각: {(자르기, 방식): [Detection]}}"""
    start, end = min(keys), max(keys)
    source = SnapshotSource(root, room, [WIDE_CAMERA], start=start.replace(hour=0, minute=0),
                            end=end.replace(hour=23, minute=59), time_range=TIME_RANGE, every_minutes=EVERY_MINUTES)
    detectors = {size: PersonDetector(MODEL, imgsz=size) for size in {WIDE_METHODS[m][1] for m in METHODS}}
    out = {}
    for bundle in source:
        key = bundle.captured_at.replace(second=0, microsecond=0)
        if key not in keys or WIDE_CAMERA not in bundle.frames:
            continue
        image = bundle.frames[WIDE_CAMERA].image
        out[key] = {(crop, m): detect_wide(detectors[WIDE_METHODS[m][1]], image, tiles=WIDE_METHODS[m][0], crop_top=crop)
                    for crop in CROPS for m in METHODS}
        print(f"\r광각 검출 {len(out)}/{len(keys)}", end="", flush=True)
    source.close()
    print()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="광각 천장 자르기 비율 비교 (교탁 인원)")
    parser.add_argument("labels", type=Path)
    parser.add_argument("--room", default="301")
    parser.add_argument("--root")
    args = parser.parse_args()

    truth = read_truth(args.labels)
    cache = pickle.loads((OUT_DIR / f"cache_{args.labels.name}.pkl").read_bytes())
    keys = [k for k in sorted(truth) if k in cache and not cache[k]["missing"]]
    wide_path = OUT_DIR / f"cache_wide_crop_{args.labels.name}.pkl"
    if wide_path.exists():
        wide = pickle.loads(wide_path.read_bytes())
    else:
        wide = run_wide(resolve_data_root(args.root), args.room, set(keys))
        wide_path.write_bytes(pickle.dumps(wide))

    seat_rois, zones = load_seat_rois(args.room), load_zones(args.room)
    desk_people = [k for k in keys if truth[k]["교탁"] > 0]
    print(f"145묶음 중 교탁에 사람 있음 {len(desk_people)}묶음 (정답 교탁 인원 합 {sum(truth[k]['교탁'] for k in keys)}명)")
    print("교탁 정확 = 교탁 인원이 정답과 같은 묶음 / 교탁 놓침·더 셈 = 사람 수 합\n")
    for m in METHODS:
        for conf in CONFS:
            print(f"[{m} · conf {conf}]")
            for crop in CROPS:
                desk_ok = aisle_ok = total_ok = within1 = 0
                miss = extra = 0
                for k in keys:
                    entry = dict(cache[k])
                    entry["wide"] = {m: wide[k][(crop, m)]}
                    p = predict(entry, seat_rois, zones, 1280, m, conf, "bbox_center")
                    t = truth[k]
                    d = p.zone_counts.get("교탁", 0) - t["교탁"]
                    desk_ok += d == 0
                    miss += max(0, -d)
                    extra += max(0, d)
                    aisle_ok += p.zone_counts.get("복도", 0) == t["복도"]
                    total_ok += p.total == t["total"]
                    within1 += abs(p.total - t["total"]) <= 1
                n = len(keys)
                print(f"  자르기 {crop:.2f}: 교탁 정확 {desk_ok}/{n} (놓침 {miss}명, 더 셈 {extra}명) · 복도 정확 {aisle_ok}/{n}"
                      f" · 전체 정확 {total_ok}/{n} ({total_ok / n:.1%}) ±1 {within1}/{n} ({within1 / n:.1%})")


if __name__ == "__main__":
    main()
