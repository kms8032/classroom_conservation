"""
인원 오차 사례 확인용 이미지 (feat/person-count 오차 원인 분류).

person_count_eval.py의 검출 캐시와 정답으로, 한 조합(기본: 1280 / 원본-1280 / conf 0.5 / bbox_center)에서
좌석 인원이 틀린 묶음마다 이미지 1장을 만든다.
  - CCTV 1~4 2x2 + 광각: 좌석 ROI(빨강), 구역(파랑), 확정 검출(초록 상자), 애매 검출(주황 상자),
    기준점(점)과 배정된 좌석 번호(흰 글자). 어느 좌석에도 안 들어간 확정 검출은 점이 노랑
  - 위쪽 글자: 정답(좌석/교탁/복도) vs 예측
이 이미지는 정답을 만든 뒤 "왜 틀렸나"를 보려는 것이라 탐지 결과를 그려도 된다 (정답지와 반대).
학생이 찍혀 있으므로 data/person/errors/(jpg 커밋 안 됨)에 저장한다.

실행 (v2 폴더에서, person_count_eval.py를 먼저 한 번 돌려 캐시가 있어야 한다):
    uv run python -m scripts.person_error_review data/labels/count_301_2026-11-30_2026-12-04
    uv run python -m scripts.person_error_review data/labels/count_304_2026-10-13_2026-10-19 --room 304 --every-minutes 40 --combo chosen
결과: data/person/errors/<정답지 폴더>/ (강의실·정답지가 섞이지 않게 폴더를 나눈다)
"""

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

from frames.snapshot_source import SnapshotSource
from geometry.roi import is_point_in_polygon
from presence.person_count import anchor_point
from presence.zone_loader import load_zones
from scripts.data_root import resolve_data_root
from scripts.person_count_eval import (BASELINE, CHOSEN, EVERY_MINUTES, OUT_DIR, predict, read_truth,
                                       room_cameras)
from seat.seat_roi_loader import load_seat_image_sizes, load_seat_rois

TILE_W, TILE_H = 960, 540


def text(img, s, x, y, scale=1.0, color=(255, 255, 255)):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_camera(image, detections, polygons, poly_color, conf, anchor):
    out = image.copy()
    for name, poly in polygons.items():
        pts = np.array(poly, np.int32)
        cv2.polylines(out, [pts], True, poly_color, 2, cv2.LINE_AA)
        cx, cy = pts.mean(axis=0).astype(int)
        text(out, name if name.isascii() else "Z", int(cx) - 15, int(cy), 0.9, poly_color)
    for d in detections:
        sure = d.conf >= conf
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (0, 200, 0) if sure else (0, 165, 255), 3)
        text(out, f"{d.conf:.2f}", int(d.x1), max(25, int(d.y1) - 6), 0.8)
        if not sure:
            continue
        x, y = anchor_point(d, anchor)
        hit = next((n for n, p in polygons.items() if is_point_in_polygon(x, y, p)), None)
        cv2.circle(out, (int(x), int(y)), 10, (255, 255, 255) if hit else (0, 255, 255), -1)
        if hit and hit.isascii():
            text(out, hit, int(x) + 12, int(y) + 10, 1.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="인원 오차 사례 확인 이미지")
    parser.add_argument("labels", type=Path)
    parser.add_argument("--room", default="301")
    parser.add_argument("--root")
    parser.add_argument("--every-minutes", type=int, default=EVERY_MINUTES, help="정답지를 만들 때 쓴 간격")
    parser.add_argument("--combo", choices=["baseline", "chosen"], default="baseline",
                        help="baseline: 10월 기본값(conf 0.5) / chosen: 301호에서 고른 조합(conf 0.25, 검증용)")
    args = parser.parse_args()

    truth = read_truth(args.labels)
    cache = pickle.loads((OUT_DIR / f"cache_{args.labels.name}.pkl").read_bytes())
    seat_rois, zones = load_seat_rois(args.room), load_zones(args.room)
    combo = CHOSEN if args.combo == "chosen" else BASELINE
    seat_imgsz, wide_method, conf, anchor = combo
    sizes = load_seat_image_sizes(args.room)
    seat_cameras, wide_camera = room_cameras(args.room)   # 304호: CCTV 1~3, 광각 없음

    wrong = {}
    for k in sorted(truth):
        entry = cache.get(k)
        if entry is None or entry["missing"]:
            continue
        p = predict(entry, seat_rois, zones, *combo, sizes)
        t = truth[k]
        seat_truth = t["seat"]
        if p.seated != seat_truth:
            wrong[k] = (t, p, seat_truth)
    print(f"좌석 인원이 틀린 묶음 {len(wrong)}개")

    out_dir = OUT_DIR / "errors" / args.labels.name
    out_dir.mkdir(parents=True, exist_ok=True)
    source = SnapshotSource(resolve_data_root(args.root), args.room, seat_cameras + ([wide_camera] if wide_camera else []),
                            start=min(wrong), end=max(wrong), every_minutes=args.every_minutes)
    for bundle in source:
        k = bundle.captured_at.replace(second=0, microsecond=0)
        if k not in wrong:
            continue
        t, p, seat_truth = wrong[k]
        entry = cache[k]
        tiles = []
        # 그 날짜에 없던 카메라(304호 10월의 CCTV 4)는 캐시에도 없으므로 캐시에 있는 카메라만 그린다
        for cam in [c for c in seat_cameras if c in entry["seat"][seat_imgsz]]:
            img = draw_camera(bundle.frames[cam].image, entry["seat"][seat_imgsz][cam], seat_rois[cam], (0, 0, 255), conf, anchor)
            text(img, cam, 20, 60, 1.8, (0, 255, 0))
            tiles.append(cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA))
        if len(tiles) % 2:   # 304호처럼 카메라가 홀수면 빈 칸을 채워 2열 격자를 맞춘다
            tiles.append(np.zeros((TILE_H, TILE_W, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
        if wide_camera:
            wide = draw_camera(bundle.frames[wide_camera].image, entry["wide"][wide_method],
                               zones[wide_camera].polygons, (255, 160, 0), conf, anchor)
            rows.append(cv2.resize(wide, (TILE_W * 2, int(TILE_W * 2 * wide.shape[0] / wide.shape[1])),
                                   interpolation=cv2.INTER_AREA))
        sheet = np.vstack(rows)
        text(sheet, f"{k:%m-%d %H:%M}  truth total {t['total']} = seat {seat_truth} / desk {t['교탁']} / aisle {t['복도']}   "
                    f"pred total {p.total} = seat {p.seated} / desk {p.zone_counts.get('교탁', 0)} / aisle {p.zone_counts.get('복도', 0)}   "
                    f"seats({p.seat_count}) {' '.join(sorted(p.occupied_seats, key=int))}", 20, TILE_H * 2 - 20, 1.0, (0, 255, 255))
        name = f"{k:%Y-%m-%d_%H-%M}_seat{seat_truth}_pred{p.seated}.jpg"
        cv2.imwrite(str(out_dir / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    source.close()
    print(f"→ {out_dir}")


if __name__ == "__main__":
    main()
