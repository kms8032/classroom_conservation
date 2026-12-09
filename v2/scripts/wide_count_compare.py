"""
광각 탐지 방식 비교 (feat/person-count): 원본 / 3분할 타일링 / imgsz 확대.

정답: 사진에 보이는 사람 전부를 센 엑셀 (기본: experiments/labels/인원정답지_301.xlsx, 10월 cam5 98장).
      "날짜, 시각, 사진(파일 이름), 인원" 칸을 읽는다.
예측: conf ≥ 0.5(확정) 검출 수. 0.25~0.5(애매)는 세지 않고 따로 적는다.
시간: 사진 한 장 처리 시간(첫 장은 모델 준비 시간이 섞여 빼고 평균). 장비를 함께 적는다.

정확도는 0명 사진과 1명 이상 사진을 나눠 보고한다 (CLAUDE.md: 0명 사진이 많으면 나눠서 보고).

결과: data/person/wide_compare_<정답지 이름>.csv (사진 × 방식마다 한 줄)

실행 (v2 폴더에서):
    uv run python -m scripts.wide_count_compare
    uv run python -m scripts.wide_count_compare --methods 원본-1280 3분할-1280
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
from openpyxl import load_workbook

from detect.person_detector import PersonDetector
from detect.tiling import detect_wide
from presence.person_count import CONF_SURE
from scripts.data_root import resolve_data_root

V2 = Path(__file__).resolve().parent.parent
REPO = V2.parent
DEFAULT_TRUTH = REPO / "experiments" / "labels" / "인원정답지_301.xlsx"
OUT_DIR = V2 / "data" / "person"
MODEL = "yolo26x-pose.pt"   # 10월 실험과 같은 모델

# 방식 이름 → (조각 수, imgsz). 조각 수가 늘면 YOLO를 그만큼 더 돌린다
METHODS = {
    "원본-1280": (1, 1280),
    "3분할-1280": (3, 1280),
    "확대-1920": (1, 1920),
    "확대-2560": (1, 2560),
}


def read_truth(path: Path) -> list[dict]:
    ws = load_workbook(path, data_only=True)["정답"]
    head = [c.value for c in ws[1]]
    i_d, i_t, i_p, i_n = (head.index(k) for k in ("날짜", "시각", "사진", "인원"))
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[i_d] and r[i_n] is not None:
            rows.append({"date": str(r[i_d])[:10], "time": str(r[i_t])[:5], "photo": r[i_p], "truth": int(r[i_n])})
    return rows


def summarize(rows: list[dict]) -> str:
    if not rows:
        return "-"
    exact = sum(r["pred"] == r["truth"] for r in rows)
    within1 = sum(abs(r["pred"] - r["truth"]) <= 1 for r in rows)
    return f"정확 {exact}/{len(rows)} ({exact / len(rows):.0%}), ±1 {within1}/{len(rows)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="광각 탐지 방식 비교")
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--room", default="301")
    parser.add_argument("--folder", default="cam5", help="광각 사진 폴더 (10월은 매핑 이전이라 폴더 이름 그대로)")
    parser.add_argument("--root", help="스냅샷 최상위 폴더 (안 주면 .env의 DATA_ROOT)")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    args = parser.parse_args()

    root = resolve_data_root(args.root)
    truth = read_truth(args.truth)
    images = {}
    for t in truth:
        path = root / args.room / args.folder / t["date"] / t["photo"]
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"사진을 못 읽음: {path}")
        images[(t["date"], t["time"])] = image
    n_people = sum(t["truth"] > 0 for t in truth)
    print(f"정답 {len(truth)}장 (1명 이상 {n_people}장, 0명 {len(truth) - n_people}장) · {args.truth.name}")

    # imgsz마다 PersonDetector를 따로 둔다 (같은 가중치라 GPU 메모리는 모델 수만큼만 늘어난다)
    detectors: dict[int, PersonDetector] = {}
    results = []
    for method in args.methods:
        tiles, imgsz = METHODS[method]
        detector = detectors.setdefault(imgsz, PersonDetector(MODEL, imgsz=imgsz))
        times = []
        for t in truth:
            start = time.perf_counter()
            dets = detect_wide(detector, images[(t["date"], t["time"])], tiles=tiles)
            times.append(time.perf_counter() - start)
            sure = sum(d.conf >= CONF_SURE for d in dets)
            results.append({**t, "method": method, "pred": sure, "ambiguous": len(dets) - sure,
                            "sec": round(times[-1], 3)})
        rows = [r for r in results if r["method"] == method]
        sec = statistics.mean(times[1:]) if len(times) > 1 else times[0]
        print(f"\n[{method}] 조각 {tiles}, imgsz {imgsz} · 한 장 평균 {sec:.2f}초")
        print(f"  전체      {summarize(rows)}")
        print(f"  1명 이상  {summarize([r for r in rows if r['truth'] > 0])}")
        print(f"  0명       {summarize([r for r in rows if r['truth'] == 0])}")
        wrong = [f"{r['date'][5:]} {r['time']} 정답{r['truth']}/예측{r['pred']}" for r in rows if r["pred"] != r["truth"]]
        print(f"  틀린 것   {', '.join(wrong) or '없음'}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"wide_compare_{args.truth.stem}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
