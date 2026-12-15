"""
기능 7(수업 중 여부, 목표 90%) 시간표 규칙 채점 — VLM보다 먼저 재는 기준선 (진행 원칙 2번).

규칙: 사람이 있는 사진에서, 시간표상 수업 시간이면 "수업", 아니면 "자습".
      (사람 0명 → "빈 강의실"은 YOLO가 맡으므로 여기서는 정답이 수업·자습인 사진만 잰다 = VLM 측정과 같은 분모)

보고
- 정확도와 균형 정확도(수업·자습 정확도의 평균). 자습 사진이 훨씬 많아 일반 정확도가 부풀려지기 때문
- margin(수업 시작 전·끝난 뒤 몇 분까지 수업으로 볼지) 0·10·20분. margin은 고르지 말고 0분을 주 결과로 쓴다
  (정답을 보고 margin을 고르면 시험 데이터로 튜닝한 것이 된다)
- 정답 정의: "지금 강의를 하고 있는 순간" (시간표상 수업 시간이 아님, 2026-12-10 결정). 그래서 시간표 규칙이 틀릴 수 있다
- 시간표의 exams 기간(기말고사)은 뺀다. 시험은 강의도 자습도 아니고 사진으로 자습과 구분하기 어렵다
- 시간표의 uncertain 기간(보강 주간 등, 시간표대로 했는지 모름)은 따로 나눠 보고한다. 섞으면 규칙 탓인지 시간표가 바뀐 탓인지 구분이 안 된다
- 틀린 사진 목록: 시간표와 실제가 다른 경우(보강·휴강, 모니터 안 쓰는 수업)를 찾는 데 쓴다

정답 CSV: make_state_labels.py 결과 (날짜,시각,상태,인원,메모,파일). "모름"·빈 칸은 뺀다.

실행 (v2 폴더에서):
    uv run python -m scripts.class_rule_eval data/labels/state_301_2026-12-01.csv --room 301
"""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

from presence.timetable import load_timetable

MARGINS = (0, 10, 20)
TARGETS = ("수업", "자습")


def read_states(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["상태"] in TARGETS:
                    r["at"] = datetime.fromisoformat(f"{r['날짜']} {r['시각']}")
                    rows.append(r)
    return rows


def score(rows: list[dict], predicted: list[str]) -> dict:
    per = {}
    for state in TARGETS:
        idx = [i for i, r in enumerate(rows) if r["상태"] == state]
        per[state] = (sum(predicted[i] == state for i in idx), len(idx))
    hits = sum(h for h, _ in per.values())
    n = sum(m for _, m in per.values())
    balanced = sum(h / m for h, m in per.values() if m) / sum(1 for _, m in per.values() if m)
    return {"정확도": f"{hits / n:.1%} ({hits}/{n})", "균형 정확도": f"{balanced:.1%}",
            **{s: f"{h}/{m}" for s, (h, m) in per.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description="수업 중 여부 시간표 규칙 채점")
    parser.add_argument("labels", nargs="+", type=Path)
    parser.add_argument("--room", default="301")
    args = parser.parse_args()

    timetable = load_timetable(args.room)
    rows = read_states(args.labels)
    exam_rows = [r for r in rows if timetable.is_exam(r["at"].date())]
    rows = [r for r in rows if not timetable.is_exam(r["at"].date())]
    if exam_rows:
        print(f"시험 기간 사진 {len(exam_rows)}장은 뺐습니다")
    if not rows:
        print("시험 기간을 빼고 나니 채점할 사진이 없습니다")
        return
    days = sorted({r["at"].date() for r in rows})
    print(f"사람 있는 사진 {len(rows)}장 (수업 {sum(r['상태'] == '수업' for r in rows)}, "
          f"자습 {sum(r['상태'] == '자습' for r in rows)}) · 날짜 {len(days)}일 {days[0]}~{days[-1]} · 목표 90%")

    groups = {"시간표 기간": [r for r in rows if not timetable.is_uncertain(r["at"].date())],
              "보강 등 불확실 기간": [r for r in rows if timetable.is_uncertain(r["at"].date())]}
    wrong = []
    for name, group in groups.items():
        if not group:
            continue
        group_days = sorted({r["at"].date() for r in group})
        print(f"\n[{name}] {len(group)}장 · {len(group_days)}일 ({', '.join(f'{d:%m-%d}' for d in group_days)})")
        for margin in MARGINS:
            predicted = ["수업" if timetable.in_class(r["at"], timedelta(minutes=margin)) else "자습" for r in group]
            tag = " (주 결과)" if margin == 0 else " (참고)"
            print(f"  margin {margin:2d}분{tag}: " + " | ".join(f"{k} {v}" for k, v in score(group, predicted).items()))
            if margin == 0:
                wrong += [(r, p) for r, p in zip(group, predicted) if p != r["상태"]]

    print(f"\n틀린 사진 {len(wrong)}장 (margin 0분)")
    for r, p in wrong:
        print(f"  {r['at']:%m-%d %H:%M} 정답 {r['상태']} 규칙 {p}  {r.get('메모') or ''}")


if __name__ == "__main__":
    main()
