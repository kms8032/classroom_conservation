"""
재실 인원 채점과 조합 비교 (feat/person-count, 기능 4: 정확히 일치 85%, ±1명 95%).

정답: scripts/make_count_sheet.py로 만들고 사람이 센 엑셀 (인원 / 교탁 / 복도).
      2026-12-08 정답은 "ROI 기준"이다: 좌석 ROI(CCTV 1~4) + 교탁·복도 구역(CCTV 5) 안의 사람만 셌다.
      → 이 채점은 "검출 + 기준점 판정"의 정확도이고, ROI 밖 사람을 놓치는 오차는 재지 않는다.
      "인원" 칸의 뜻 (--count-means):
        total: 좌석 + 교탁 + 복도 총합 (정답지 "기준" 시트의 규칙)
        seat : 좌석만 (2026-12-08 정답지는 이렇게 적었다 → 총합 = 인원 + 교탁 + 복도)

조합 (조합 수 = 좌석 imgsz × 광각 방식 × conf × 기준점):
  좌석 카메라 imgsz : 640, 1280
  광각 방식         : 원본-1280, 3분할-1280, 확대-2560
  conf(확정 기준)   : 0.25, 0.3, 0.4, 0.5, 0.6
  기준점            : bbox_center, hip

시간을 줄이는 방법: YOLO는 (카메라, imgsz/광각 방식)마다 한 번만 돌려 conf_min 0.25 이상을 모두 캐시에 저장하고,
conf·기준점 조합은 캐시로 다시 센다 (conf·기준점은 검출 뒤의 판정이라 YOLO를 다시 돌릴 필요가 없다).

묶음은 정답지를 만들 때와 같은 SnapshotSource 설정(30분 간격, 07~23시)으로 다시 만든다.
카메라가 빠진 묶음은 주 분모에서 빼고 따로 보고한다 (빠진 카메라가 보던 사람은 셀 수 없으므로).

맥 엑셀이 저장한 파일은 파일·시트 이름이 NFD(자모 분리)라서 이름을 NFC로 맞춰 찾는다.

결과:
  data/person/count_eval_<정답지 폴더>.csv   조합별 요약 (정확도, ±1, 교탁·복도 정확도)
  data/person/count_detail_<정답지 폴더>.csv  기본 조합의 묶음별 정답·예측 (오차 분석용)
  data/person/cache_<정답지 폴더>.pkl        검출 캐시 (다시 돌릴 때 YOLO 생략, --no-cache로 무시)

실행 (v2 폴더에서):
    uv run python -m scripts.person_count_eval data/labels/count_301_2026-11-30_2026-12-04
    uv run python -m scripts.person_count_eval data/labels/count_304_2026-10-13_2026-10-19 --room 304 --every-minutes 40 --validate
"""

import argparse
import csv
import itertools
import pickle
import unicodedata
from datetime import datetime, time
from pathlib import Path

from openpyxl import load_workbook

from detect.person_detector import PersonDetector
from detect.tiling import detect_wide
from frames.camera_mapping import CameraMapping
from frames.snapshot_source import SnapshotSource
from presence.person_count import count_people
from presence.zone_loader import load_zones
from scripts.data_root import resolve_data_root
from seat.seat_roi_loader import load_seat_image_sizes, load_seat_rois

V2 = Path(__file__).resolve().parent.parent
OUT_DIR = V2 / "data" / "person"
MODEL = "yolo26x-pose.pt"
SEAT_CAMERAS = ["CCTV 1", "CCTV 2", "CCTV 3", "CCTV 4"]   # 301호 (다른 강의실은 room_cameras로 구한다)
WIDE_CAMERA = "CCTV 5"                                      # 301호 광각. 구역(zones_<room>.json)이 있는 카메라만 광각으로 다룬다

SEAT_IMGSZ = [640, 1280]
WIDE_METHODS = {"원본-1280": (1, 1280), "3분할-1280": (3, 1280), "확대-2560": (1, 2560)}
CONFS = [0.25, 0.3, 0.4, 0.5, 0.6]   # 0.25·0.3은 12-09 정답 수정 후 추가 (놓침이 대부분이라)
ANCHORS = ["bbox_center", "hip"]
BASELINE = (1280, "원본-1280", 0.5, "bbox_center")   # 10월 실험·CLAUDE.md 기본값
# 2026-12-09 301호 145묶음(정답 수정 후)에서 고른 조합. 다른 강의실·날짜에서는 이 값을 바꾸지 않고 그대로 잰다.
# 시험 데이터를 보고 conf를 다시 고르면 그 숫자는 "검증"이 아니라 또 한 번의 튜닝이 되기 때문이다.
CHOSEN = (1280, "3분할-1280", 0.25, "bbox_center")

# 정답지와 같은 묶음 설정 (scripts/make_count_sheet.py 기본값). 정답지를 다른 간격으로 만들었으면 --every-minutes로 맞춘다
EVERY_MINUTES = 30
TIME_RANGE = (time(7), time(23))


def nfc(value):
    return unicodedata.normalize("NFC", value) if isinstance(value, str) else value


COUNT_MEANS = "seat"   # 2026-12-08 정답지: "인원"에 좌석 인원만 적음 (사용자 확인)


def read_truth(folder: Path, count_means: str = COUNT_MEANS) -> dict[datetime, dict]:
    """정답지 폴더의 xlsx → {묶음 시각: {"total", "seat", "교탁", "복도", "memo"}}. 빈 '인원'은 뺀다.
    count_means: "인원" 칸이 총합("total")인지 좌석만("seat")인지. 둘을 섞으면 교탁·복도 사람만큼 정답이 틀어진다."""
    if count_means not in ("total", "seat"):
        raise ValueError(f"count_means는 total/seat 중 하나: {count_means}")
    # 맥에서 올린 파일은 이름이 NFD라 원본과 다른 파일로 같이 생길 수 있다 → 엑셀이 둘 이상이면 어느 쪽인지 모르므로 멈춘다
    books = [p for p in folder.iterdir() if p.suffix == ".xlsx" and not p.name.startswith("~$")]
    if len(books) != 1:
        raise SystemExit(f"정답지 폴더에 엑셀이 {len(books)}개: {[p.name for p in books]} → 하나만 남기세요")
    path = books[0]
    wb = load_workbook(path, data_only=True)
    ws = next((wb[n] for n in wb.sheetnames if nfc(n) == "정답"), wb.worksheets[0])   # 맥에서 다시 저장하면 "시트1"
    head = [nfc(c.value) for c in ws[1]]
    col = {name: head.index(name) for name in ("날짜", "시각", "인원", "메모")}
    zone_col = {name: head.index(name) for name in ("교탁", "복도") if name in head}   # 광각 없는 강의실(304호)은 없음
    truth = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[col["인원"]] is None:
            continue
        day, at = row[col["날짜"]], row[col["시각"]]
        day = day.date() if isinstance(day, datetime) else datetime.fromisoformat(str(day)).date()
        at = at if isinstance(at, time) else time.fromisoformat(str(at)[:5])
        count = int(row[col["인원"]])
        desk, aisle = (int(row[zone_col[z]] or 0) if z in zone_col else 0 for z in ("교탁", "복도"))
        seat = count if count_means == "seat" else count - desk - aisle
        truth[datetime.combine(day, at)] = {
            "total": seat + desk + aisle, "seat": seat, "교탁": desk, "복도": aisle,
            "memo": nfc(row[col["메모"]]) or "",
        }
    return truth


def room_cameras(room: str) -> tuple[list[str], str | None]:
    """(좌석 카메라 목록, 광각 카메라 또는 None). 304호처럼 광각이 없는 강의실도 같은 코드로 채점하기 위함."""
    wide = WIDE_CAMERA if WIDE_CAMERA in load_zones(room) else None
    seat = [c for c in CameraMapping.from_file().camera_ids(room) if c != wide]
    return seat, wide


def run_detection(root: Path, room: str, truth: dict, every_minutes: int = EVERY_MINUTES) -> dict:
    """{시각: {"missing": [...], "sizes": {...}, "seat": {imgsz: {카메라: [Detection]}}, "wide": {방식: [Detection]}}}"""
    start, end = min(truth), max(truth).replace(hour=23, minute=59)
    seat_cameras, wide_camera = room_cameras(room)
    source = SnapshotSource(root, room, seat_cameras + ([wide_camera] if wide_camera else []), start=start.replace(hour=0, minute=0),
                            end=end, time_range=TIME_RANGE, every_minutes=every_minutes)
    detectors = {size: PersonDetector(MODEL, imgsz=size) for size in sorted(set(SEAT_IMGSZ) | {s for _, s in WIDE_METHODS.values()})}
    cache = {}
    for bundle in source:
        key = bundle.captured_at.replace(second=0, microsecond=0)
        if key not in truth:
            continue
        entry = {"missing": list(bundle.missing), "sizes": {}, "seat": {s: {} for s in SEAT_IMGSZ}, "wide": {}}
        for camera, frame in bundle.frames.items():
            image = frame.image
            entry["sizes"][camera] = (image.shape[1], image.shape[0])
            if camera == wide_camera:
                for method, (tiles, size) in WIDE_METHODS.items():
                    entry["wide"][method] = detect_wide(detectors[size], image, tiles=tiles)
            else:
                for size in SEAT_IMGSZ:
                    entry["seat"][size][camera] = detectors[size].detect(image)
        cache[key] = entry
        print(f"\r검출 {len(cache)}/{len(truth)}", end="", flush=True)
    source.close()
    print()
    return cache


def predict(entry: dict, seat_rois, zones, seat_imgsz, wide_method, conf, anchor, seat_image_sizes=None):
    detections = dict(entry["seat"][seat_imgsz])
    if wide_method in entry["wide"]:
        detections[WIDE_CAMERA] = entry["wide"][wide_method]
    return count_people(detections, seat_rois, zones, image_sizes=entry["sizes"], missing=entry["missing"],
                        anchor=anchor, conf_sure=conf, seat_image_sizes=seat_image_sizes)


def rate(hits: int, n: int) -> str:
    return f"{hits / n:.1%} ({hits}/{n})" if n else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description="재실 인원 채점과 조합 비교")
    parser.add_argument("labels", type=Path, help="정답지 폴더 (make_count_sheet 결과)")
    parser.add_argument("--room", default="301")
    parser.add_argument("--root", help="스냅샷 최상위 폴더 (안 주면 .env의 DATA_ROOT)")
    parser.add_argument("--count-means", choices=["total", "seat"], default=COUNT_MEANS,
                        help="정답지 '인원' 칸이 총합인지 좌석만인지")
    parser.add_argument("--no-cache", action="store_true", help="검출 캐시를 무시하고 YOLO를 다시 돌린다")
    parser.add_argument("--every-minutes", type=int, default=EVERY_MINUTES,
                        help="정답지를 만들 때 쓴 간격 (make_count_sheet의 --every-minutes와 같게)")
    parser.add_argument("--validate", action="store_true",
                        help="검증 모드: 301호에서 고른 조합(CHOSEN)을 주 결과로 내고 묶음별 CSV도 그 조합으로 쓴다. "
                             "조합 비교표는 참고로만 남긴다")
    args = parser.parse_args()

    truth = read_truth(args.labels, args.count_means)
    print(f"정답지 '인원' 칸 = {args.count_means}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.labels.name
    cache_path = OUT_DIR / f"cache_{tag}.pkl"
    if cache_path.exists() and not args.no_cache:
        cache = pickle.loads(cache_path.read_bytes())
    else:
        cache = run_detection(resolve_data_root(args.root), args.room, truth, args.every_minutes)
        cache_path.write_bytes(pickle.dumps(cache))

    seat_rois, zones = load_seat_rois(args.room), load_zones(args.room)
    sizes = load_seat_image_sizes(args.room)
    keys = sorted(k for k in truth if k in cache)
    complete = [k for k in keys if not cache[k]["missing"]]
    with_people = [k for k in complete if truth[k]["total"] > 0]
    print(f"정답 {len(truth)}묶음 · 사진 있음 {len(keys)} · 카메라 다 있음 {len(complete)} "
          f"(1명 이상 {len(with_people)}, 0명 {len(complete) - len(with_people)}) · 빠진 묶음 {len(keys) - len(complete)}")

    summary = []
    _, wide_camera = room_cameras(args.room)
    wide_options = list(WIDE_METHODS) if wide_camera else ["없음"]   # 광각이 없는 강의실은 광각 방식 비교를 건너뛴다
    detail_combo = CHOSEN if args.validate else BASELINE   # 묶음별 CSV를 어느 조합으로 쓸지
    missing_keys = [k for k in keys if k not in complete]
    if len(keys) < len(truth):
        print(f"주의: 정답 {len(truth) - len(keys)}묶음의 사진을 못 찾음 (--every-minutes {args.every_minutes}가 정답지 간격과 같은지 확인)")
    for seat_imgsz, wide_method, conf, anchor in itertools.product(SEAT_IMGSZ, wide_options, CONFS, ANCHORS):
        preds = {k: predict(cache[k], seat_rois, zones, seat_imgsz, wide_method, conf, anchor, sizes) for k in complete}
        diff = {k: preds[k].total - truth[k]["total"] for k in complete}
        row = {"좌석 imgsz": seat_imgsz, "광각": wide_method, "conf": conf, "기준점": anchor}
        for name, part in (("전체", complete), ("1명 이상", with_people)):
            row[f"{name} 정확"] = rate(sum(diff[k] == 0 for k in part), len(part))
            row[f"{name} ±1"] = rate(sum(abs(diff[k]) <= 1 for k in part), len(part))
        row["좌석 정확"] = rate(sum(preds[k].seated == truth[k]["seat"] for k in complete), len(complete))
        row["많게 셈"] = sum(d > 0 for d in diff.values())
        row["적게 셈"] = sum(d < 0 for d in diff.values())
        for zone in ("교탁", "복도"):
            row[f"{zone} 정확"] = rate(sum(preds[k].zone_counts.get(zone, 0) == truth[k][zone] for k in complete), len(complete))
        summary.append(row)

        if (seat_imgsz, conf, anchor) == (detail_combo[0], detail_combo[2], detail_combo[3]) and wide_method in (detail_combo[1], "없음"):
            with open(OUT_DIR / f"count_detail_{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["시각", "정답", "예측", "차이", "정답 교탁", "예측 교탁", "정답 복도", "예측 복도",
                            "좌석", "애매 수", "메모"])
                for k in keys:
                    p = predict(cache[k], seat_rois, zones, seat_imgsz, wide_method, conf, anchor, sizes)
                    t = truth[k]
                    w.writerow([f"{k:%Y-%m-%d %H:%M}", t["total"], p.total, p.total - t["total"], t["교탁"],
                                p.zone_counts.get("교탁", 0), t["복도"], p.zone_counts.get("복도", 0),
                                " ".join(sorted(p.occupied_seats, key=int)),
                                sum(len(v) for v in p.ambiguous.values()),
                                ("빠짐: " + ", ".join(p.missing) + " " if p.missing else "") + t["memo"]])

    with open(OUT_DIR / f"count_eval_{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    def find(combo):   # 광각이 없는 강의실은 광각 방식을 "없음"으로 찾는다
        return next(r for r in summary if (r["좌석 imgsz"], r["conf"], r["기준점"]) == (combo[0], combo[2], combo[3])
                    and r["광각"] in (combo[1], "없음"))

    if args.validate:
        chosen = find(CHOSEN)
        print(f"\n[검증] 301호에서 고른 조합 그대로 {CHOSEN} — 목표: 정확 85% · ±1 95%")
        for name in ("전체", "1명 이상"):
            print(f"  {name}: 정확 {chosen[f'{name} 정확']} · ±1 {chosen[f'{name} ±1']}")
        zero = [k for k in complete if truth[k]["total"] == 0]
        zero_hits = sum(predict(cache[k], seat_rois, zones, *CHOSEN, sizes).total == 0 for k in zero)
        print(f"  0명: 정확 {rate(zero_hits, len(zero))}")
        print(f"  많게 셈 {chosen['많게 셈']} / 적게 셈 {chosen['적게 셈']} · 빠진 묶음 {len(missing_keys)}개는 분모에서 뺌")
        print("  (아래 조합 비교는 참고용이다. 여기서 더 좋은 조합을 골라 쓰면 검증이 아니다)")

    def score_of(row):   # 1명 이상 정확 → 전체 정확 순으로 정렬
        return tuple(float(row[k].split("%")[0]) if row[k] != "-" else -1.0   # 분모 0이면 "-"
                     for k in ("1명 이상 정확", "전체 정확"))
    print(f"\n{'[참고] ' if args.validate else ''}조합 {len(summary)}개 중 상위 8개 (1명 이상 정확 순), 목표: 정확 85% · ±1 95%")
    for row in sorted(summary, key=score_of, reverse=True)[:8]:
        print("  " + " | ".join(f"{k} {v}" for k, v in row.items()))
    base = next((r for r in summary if (r["좌석 imgsz"], r["광각"], r["conf"], r["기준점"]) == BASELINE),
                next(r for r in summary if (r["좌석 imgsz"], r["conf"], r["기준점"]) == (BASELINE[0], BASELINE[2], BASELINE[3])))
    print("\n기본 조합: " + " | ".join(f"{k} {v}" for k, v in base.items()))
    print(f"→ {OUT_DIR / f'count_eval_{tag}.csv'}")


if __name__ == "__main__":
    main()
