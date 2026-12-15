"""
기능 7(수업 중 여부) 1단계: 시간표 + 모니터 상태(기능 6 규칙) 조합 규칙 채점.

왜: 시간표 규칙(91.4%, 5일)이 틀리는 곳은 수업 취소·늦은 시작·늦은 종료다. 수업 중에는 앞쪽 대형 모니터에
    판서·자료를 띄우므로(CLAUDE.md "VLM 2단 구조"), 모니터 상태로 시간표의 예외를 잡을 수 있는지 VLM 전에 잰다 (진행 원칙 2번).

규칙 (주 결과는 결과를 보기 전에 정했다, 2026-12-10. 나머지는 참고 — 결과를 보고 고르면 시험 데이터로 튜닝한 것이 된다)
  T    시간표만 (기준선)
  T±M  [주 결과] 시간표 안: 모니터 꺼짐이면 자습, 아니면 수업 / 시간표 밖: 모니터에 수업 자료면 수업, 아니면 자습
  T|on  시간표 안이거나 모니터 켜짐(바탕화면·자료)이면 수업
  T&on  시간표 안이고 모니터 켜짐이면 수업
  M     모니터에 수업 자료면 수업 (시간표 없이)
  on    모니터 켜짐이면 수업 (시간표 없이)
  T±M+Z  [--zones를 줄 때의 주 결과, 2026-12-10 학습 후보 날짜만 보고 정함] T±M에 더해, 교탁·복도(광각 구역)에
         확정 검출(conf ≥ 0.5)이 1명이라도 있으면 수업
         근거(학습 후보 448장): 자습 263장 중 교탁·복도에 사람이 있던 사진 1장, 수업 185장 중 교탁 27장·복도 52장
         → 정밀도는 높지만 수업 중에도 대개 비어 있어(강사가 자기 자리에 앉아 있음) 놓치는 수업은 못 잡는다

보고
- 전체 균형 정확도 (class_rule_eval과 같은 분모: 사람 있는 사진, 시험 기간 제외)
- "시간표와 실제가 다른 사진"만의 정확도: 조합 규칙이 시간표에 무엇을 보탰는지 보여 주는 숫자
- 한계: 모니터 규칙 기준값은 10-22~12-04 모니터 정답(1시간 간격)으로 정했고, 여기 5일 중 일부 시각이 그 정답에 들어 있다

모니터 상태 CSV: 날짜,시각,모니터(OFF/DESKTOP/CONTENT/UNKNOWN),적외선 — feat/screen-rule의 screen_judge로 뽑음

실행 (v2 폴더에서):
    uv run python -m scripts.class_rule_monitor_eval data/screen/monitor_pred_301.csv data/labels/state_301_2026-11-*.csv data/labels/state_301_2026-12-01.csv
"""

import argparse
import csv
from pathlib import Path

from presence.timetable import load_timetable
from scripts.class_rule_eval import TARGETS, read_states, score

ON = {"DESKTOP", "CONTENT"}


def rules(in_tt: bool, monitor: str, front_people: int | None = None) -> dict[str, bool]:
    """규칙 이름 → 수업이라고 보는가. front_people: 교탁+복도 확정 인원 (None이면 구역 규칙을 만들지 않음)."""
    base = {
        "T": in_tt,
        "T±M": (monitor != "OFF") if in_tt else (monitor == "CONTENT"),
        "T|on": in_tt or monitor in ON,
        "T&on": in_tt and monitor in ON,
        "M": monitor == "CONTENT",
        "on": monitor in ON,
    }
    if front_people is not None:
        base["T±M+Z"] = base["T±M"] or front_people >= 1
    return base


def read_monitor(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8-sig") as f:
        return {f"{r['날짜']} {r['시각']}": r["모니터"] for r in csv.DictReader(f)}


def main() -> None:
    parser = argparse.ArgumentParser(description="시간표 + 모니터 조합 규칙 채점")
    parser.add_argument("monitor", type=Path)
    parser.add_argument("labels", nargs="+", type=Path)
    parser.add_argument("--room", default="301")
    parser.add_argument("--zones", type=Path, help="scripts/zone_count_extract.py 결과 (교탁·복도 인원). 주면 T±M+Z도 잰다")
    args = parser.parse_args()

    timetable = load_timetable(args.room)
    monitor = read_monitor(args.monitor)
    zones = None
    if args.zones:
        with open(args.zones, encoding="utf-8") as f:
            zones = {f"{r['날짜']} {r['시각']}": int(r["교탁"]) + int(r["복도"]) for r in csv.DictReader(f)}
    rows = [r for r in read_states(args.labels) if not timetable.is_exam(r["at"].date())]
    missing = [r for r in rows if f"{r['at']:%Y-%m-%d %H:%M:%S}" not in monitor]
    if missing:
        raise SystemExit(f"모니터 상태가 없는 사진 {len(missing)}장 (예: {missing[0]['at']}) — 모니터 CSV를 다시 뽑아 주세요")

    for r in rows:
        r["monitor"] = monitor[f"{r['at']:%Y-%m-%d %H:%M:%S}"]
        r["in_tt"] = timetable.in_class(r["at"])
        front = zones[f"{r['at']:%Y-%m-%d %H:%M:%S}"] if zones is not None else None
        r["pred"] = {k: ("수업" if v else "자습") for k, v in rules(r["in_tt"], r["monitor"], front).items()}
    disagree = [r for r in rows if r["pred"]["T"] != r["상태"]]   # 시간표와 실제가 다른 사진

    days = sorted({r["at"].date() for r in rows})
    print(f"사람 있는 사진 {len(rows)}장 (수업 {sum(r['상태'] == '수업' for r in rows)}, 자습 {sum(r['상태'] == '자습' for r in rows)}) "
          f"· {len(days)}일 · 시간표와 실제가 다른 사진 {len(disagree)}장 · 목표 90%")
    print("\n정답별 모니터 상태 (사진 수)")
    for state in TARGETS:
        for where, flag in (("시간표 안", True), ("시간표 밖", False)):
            sub = [r for r in rows if r["상태"] == state and r["in_tt"] == flag]
            counts = {m: sum(r["monitor"] == m for r in sub) for m in ("OFF", "DESKTOP", "CONTENT", "UNKNOWN")}
            print(f"  정답 {state} · {where} {len(sub):3d}장: " + ", ".join(f"{m} {c}" for m, c in counts.items() if c))

    print("\n규칙별 결과")
    main_rule = "T±M+Z" if zones is not None else "T±M"
    for name in rules(True, "OFF", 0 if zones is not None else None):
        s = score(rows, [r["pred"][name] for r in rows])
        fixed = sum(r["pred"][name] == r["상태"] for r in disagree)
        broken = sum(r["pred"][name] != r["상태"] for r in rows if r not in disagree)
        tag = " [주 결과]" if name == main_rule else ""
        print(f"  {name:5s}{tag}: 균형 {s['균형 정확도']} | 정확도 {s['정확도']} | 수업 {s['수업']} | 자습 {s['자습']} "
              f"| 시간표 오답 고침 {fixed}/{len(disagree)} | 시간표 정답 망침 {broken}")

    print(f"\n주 결과({main_rule}) 틀린 사진")
    for r in rows:
        if r["pred"][main_rule] != r["상태"]:
            print(f"  {r['at']:%m-%d %H:%M} 정답 {r['상태']} 시간표 {'안' if r['in_tt'] else '밖'} 모니터 {r['monitor']}  {r.get('메모') or ''}")


if __name__ == "__main__":
    main()
