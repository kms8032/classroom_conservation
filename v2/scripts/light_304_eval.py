"""
304호 조명 기준을 정하는 3단계: 사람이 검토한 정답으로 카메라별 규칙을 채점하고 기준값을 정한다.

규칙 (301호와 같은 모양, light/light_judge.py): 그 카메라가 적외선이면 꺼짐, 아니면 dark_pct < 기준값이면 켜짐.
기준값 정하기: 그 날짜들의 컬러 사진에서 켜짐 최댓값과 꺼짐 최솟값 사이 가운데 (겹치면 틀린 수가 가장 적은 값).
검증: 하루 빼고 검증 (하루를 빼고 나머지로 기준값 → 뺀 날 채점, 모든 날짜 반복). 301호 최종 결정과 같은 방식.

--exclude: 정답이 의심스러운 시각을 뺀 결과도 함께 낸다 (예: 앞뒤 사진과 같은데 다르게 표시된 것).

실행 (v2 폴더에서):
    uv run python -m scripts.light_304_eval data/light/light_304_reviewed.csv
    uv run python -m scripts.light_304_eval data/light/light_304_reviewed.csv --exclude "2026-10-15 06:41" "2026-10-15 07:00" "2026-10-15 07:20"
"""

import argparse
import csv
from pathlib import Path

from scripts.light_304_measure import OUT as MEASURE_CSV

CAMERAS = ["CCTV 1", "CCTV 2", "CCTV 3"]


def load(review_csv: Path, exclude: set[str]) -> list[dict]:
    with open(MEASURE_CSV, encoding="utf-8-sig") as f:
        measures = {r["시각"]: r for r in csv.DictReader(f)}
    rows = []
    with open(review_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            at = f"{r['날짜']} {r['시각'][:5]}"
            if r["정답"] not in ("켜짐", "꺼짐") or at in exclude:
                continue
            rows.append({"at": at, "day": r["날짜"], "truth": r["정답"], **measures[at]})
    return rows


def fit(rows: list[dict], cam: str) -> float | None:
    """컬러 사진의 dark_pct로 기준값. 꺼진 컬러 사진이 없으면 켜짐 최댓값 + 여유."""
    color = [(float(r[f"{cam}_dark_pct"]), r["truth"]) for r in rows if r[f"{cam}_ir"] == "0"]
    on = sorted(v for v, t in color if t == "켜짐")
    off = sorted(v for v, t in color if t == "꺼짐")
    if not on:
        return None
    if not off:
        return round(on[-1] + 5, 2)   # 꺼진 컬러 사진이 없음 → 켜짐 쪽 끝에서 조금 띄운다 (근거 약함, 결과에 표시)
    if on[-1] < off[0]:
        return round((on[-1] + off[0]) / 2, 2)
    candidates = sorted(set(on + off))
    best = min(candidates, key=lambda t: sum(v >= t for v in on) + sum(v < t for v in off))
    return round(best, 2)


def judge(r: dict, cam: str, threshold: float | None) -> str | None:
    if r[f"{cam}_ir"] == "":
        return None   # 그 카메라 사진 없음
    if r[f"{cam}_ir"] == "1":
        return "꺼짐"
    if threshold is None:
        return None
    return "켜짐" if float(r[f"{cam}_dark_pct"]) < threshold else "꺼짐"


def evaluate(rows: list[dict], cam: str) -> tuple[int, int, list[str], float | None]:
    days = sorted({r["day"] for r in rows})
    ok = total = 0
    wrong = []
    for day in days:
        threshold = fit([r for r in rows if r["day"] != day], cam)
        for r in rows:
            if r["day"] != day:
                continue
            got = judge(r, cam, threshold)
            if got is None:
                continue
            total += 1
            if got == r["truth"]:
                ok += 1
            else:
                wrong.append(f"{r['at']} 정답 {r['truth']} 판정 {got} (적외선 {r[f'{cam}_ir']}, dark {r[f'{cam}_dark_pct']})")
    return ok, total, wrong, fit(rows, cam)


def main() -> None:
    parser = argparse.ArgumentParser(description="304호 조명 규칙 채점 (하루 빼고 검증)")
    parser.add_argument("review_csv", type=Path)
    parser.add_argument("--exclude", nargs="*", default=[], help='뺄 시각 "YYYY-MM-DD HH:MM"')
    args = parser.parse_args()

    for label, exclude in [("전체 정답", set()), ("의심 정답 뺌", set(args.exclude))] if args.exclude else [("전체 정답", set())]:
        rows = load(args.review_csv, exclude)
        on = sum(r["truth"] == "켜짐" for r in rows)
        print(f"== {label}: {len(rows)}장 (켜짐 {on}, 꺼짐 {len(rows) - on}), 날짜 {len({r['day'] for r in rows})}일")
        for cam in CAMERAS:
            ok, total, wrong, final = evaluate(rows, cam)
            color_off = sum(r[f"{cam}_ir"] == "0" and r["truth"] == "꺼짐" for r in rows)
            print(f"  {cam}: {ok}/{total} = {ok / total:.1%} · 운영용 기준값 dark_pct < {final} · 꺼진 컬러 사진 {color_off}장")
            for w in wrong[:8]:
                print(f"      틀림 {w}")
            if len(wrong) > 8:
                print(f"      ... 외 {len(wrong) - 8}장")


if __name__ == "__main__":
    main()
