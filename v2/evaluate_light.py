"""
check_light.py 가 만든 CSV에서 사람이 고친 "정답"으로 조명 판정 정확도를 잰다.

분모를 함께 보여준다 (CLAUDE.md "정확도를 보고할 때는 분모를 함께 적는다"):
  - 전체, 주간·야간, 적외선/컬러로 나눠서 보여준다. 야간 적외선 사진은 거의 항상 맞으므로,
    전체 정확도만 보면 어려운 경우(낮에 불 꺼진 강의실)의 성능이 가려지기 때문이다.
  - 정답이 "모름"이거나 비어 있는 행은 분모에서 뺀다.

실행 (v2 폴더에서):
    uv run python evaluate_light.py data/light/light_301_2026-12-01_2026-12-02.csv
    uv run python evaluate_light.py data/light/a.csv data/light/b.csv   (여러 파일 합쳐서)
"""

import argparse
import csv
from collections import Counter

DAY_HOURS = range(8, 20)   # 08~19시를 "주간"으로 본다 (창문 햇빛이 들어오는 시간)
TARGET = 0.99              # 기능 2 목표 정확도
TARGET_COUNT = 500         # 기능 2 목표 사진 수


def load_rows(paths: list[str]) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:
            rows.extend(csv.DictReader(f))
    return [r for r in rows if r["정답"] in ("켜짐", "꺼짐") and r["판정"] in ("켜짐", "꺼짐")]


def report(name: str, rows: list[dict]) -> None:
    if not rows:
        print(f"  {name:<14} -")
        return
    hit = sum(r["판정"] == r["정답"] for r in rows)
    print(f"  {name:<14} {hit / len(rows) * 100:6.2f}%  ({hit}/{len(rows)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="조명 판정 정확도")
    parser.add_argument("csv", nargs="+", help="check_light.py 결과 CSV (정답을 검토한 것)")
    args = parser.parse_args()

    rows = load_rows(args.csv)
    print(f"채점 대상: {len(rows)}장 (정답 '모름'·빈칸, 판정 '알 수 없음' 제외)")
    if not rows:
        return

    print("정확도:")
    report("전체", rows)
    report("주간 08~19시", [r for r in rows if int(r["시각"][:2]) in DAY_HOURS])
    report("야간", [r for r in rows if int(r["시각"][:2]) not in DAY_HOURS])
    report("적외선", [r for r in rows if r["적외선"] == "예"])
    report("컬러", [r for r in rows if r["적외선"] != "예"])
    report("컬러·정답 꺼짐", [r for r in rows if r["적외선"] != "예" and r["정답"] == "꺼짐"])

    # 틀린 방향별 개수: "꺼졌는데 켜짐"은 잘못된 알림, "켜졌는데 꺼짐"은 놓친 알림이 된다
    wrong = [r for r in rows if r["판정"] != r["정답"]]
    kinds = Counter(f"정답 {r['정답']} → 판정 {r['판정']}" for r in wrong)
    print(f"틀린 사진: {len(wrong)}장 " + (", ".join(f"{k} {v}" for k, v in kinds.items()) if wrong else ""))
    for r in wrong:
        print(f"  {r['날짜']} {r['시각']}  정답 {r['정답']}, 판정 {r['판정']}  "
              f"{r['지표']} {r['값']} (기준 {r['기준값']})  {r['파일']}")

    hit = len(rows) - len(wrong)
    ok_acc = hit / len(rows) >= TARGET
    ok_count = len(rows) >= TARGET_COUNT
    print(f"목표 (정확도 {TARGET:.0%} 이상, {TARGET_COUNT}장 이상): "
          f"정확도 {'달성' if ok_acc else '미달'}, 사진 수 {'달성' if ok_count else f'미달 ({len(rows)}/{TARGET_COUNT})'}")


if __name__ == "__main__":
    main()
