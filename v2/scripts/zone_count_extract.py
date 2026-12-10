"""
정답이 있는 광각 사진에서 교탁·복도 구역 안 사람 수를 YOLO로 센다 (기능 7 하이브리드의 "교탁에 사람 있음" 힌트·규칙용).

왜 따로 뽑아 두나
- 규칙 채점(class_rule_zone_eval)과 파인튜닝 데이터 만들기가 같은 값을 써야 한다. YOLO를 매번 돌리지 않고 CSV 하나를 같이 쓴다.
- 설정은 재실 인원(기능 4) 평가에서 고른 값과 같다 (scripts/person_count_eval.py CHOSEN):
  광각 3분할 imgsz 1280, 기준점 bbox 중심. conf는 0.25(애매 포함)와 0.5(확정) 두 가지를 모두 적는다.

실행 (v2 폴더에서):
    uv run python -m scripts.zone_count_extract data/labels/state_301_*.csv
결과:
    data/zones/zone_counts_301.csv   날짜,시각,교탁,복도,교탁_애매포함,복도_애매포함,광각_전체 (사진 경로·검출 좌표는 적지 않음)
"""

import argparse
import csv
import time
from pathlib import Path

import cv2

from detect.person_detector import PersonDetector
from detect.tiling import detect_wide
from presence.person_count import CONF_SURE, anchor_point, count_in_zones
from presence.zone_loader import load_zones

WIDE_CAMERA = "CCTV 5"
OUT = Path(__file__).resolve().parent.parent / "data" / "zones"


def main() -> None:
    parser = argparse.ArgumentParser(description="광각 교탁·복도 인원 뽑기")
    parser.add_argument("labels", nargs="+", type=Path)
    parser.add_argument("--room", default="301")
    parser.add_argument("--states", nargs="+", default=["수업", "자습"],
                        help="셀 정답 상태 (기본: 수업 자습). 파인튜닝 데이터의 unknown 예시용으로 모름도 셀 수 있다")
    parser.add_argument("--out", type=Path, help="결과 CSV (기본: data/zones/zone_counts_<room>.csv)")
    args = parser.parse_args()

    zones = load_zones(args.room)[WIDE_CAMERA]
    rows = []
    for path in args.labels:
        with open(path, encoding="utf-8-sig") as f:
            rows += [r for r in csv.DictReader(f) if r["상태"] in args.states]
    detector = PersonDetector("yolo26x-pose.pt", imgsz=1280)

    OUT.mkdir(parents=True, exist_ok=True)
    out = args.out or OUT / f"zone_counts_{args.room}.csv"
    start = time.perf_counter()
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["날짜", "시각", "교탁", "복도", "교탁_애매포함", "복도_애매포함", "광각_전체"])
        for i, r in enumerate(rows, 1):
            image = cv2.imread(r["파일"])
            if image is None:
                raise SystemExit(f"사진을 열 수 없습니다: {r['파일']}")
            if (image.shape[1], image.shape[0]) != zones.image_size:
                raise SystemExit(f"사진 크기 {image.shape[1]}x{image.shape[0]} ≠ 구역 기준 {zones.image_size}")
            dets = detect_wide(detector, image, tiles=3)
            sure = count_in_zones([anchor_point(d) for d in dets if d.conf >= CONF_SURE], zones.polygons)
            loose = count_in_zones([anchor_point(d) for d in dets], zones.polygons)
            writer.writerow([r["날짜"], r["시각"], sure["교탁"], sure["복도"], loose["교탁"], loose["복도"],
                             sum(d.conf >= CONF_SURE for d in dets)])
            print(f"\r{i}/{len(rows)} ({time.perf_counter() - start:.0f}초)", end="", flush=True)
    print(f"\n{out}")


if __name__ == "__main__":
    main()
