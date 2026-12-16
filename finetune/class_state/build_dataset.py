"""
기능 7 파인튜닝 데이터 만들기: "이미지 + 질문 + 정답 JSON" (JSONL, 한 줄 = 한 쌍).

날짜 나누기 (branch_notes/finetune-target-evidence.md, 결과 보기 전에 고정)
- test : 10-23, 11-19, 11-25, 12-02 — 학습·튜닝·프롬프트 수정에 쓰지 않는다
- val  : 11-26 — 학습 중 체크포인트 고르기용 (test를 보고 고르지 않기 위해 따로 둔다)
- train: 11-17, 11-18, 11-20, 11-23, 11-24, 12-01 (+ 12-03, 12-04, 11-27 오전, 2026-12-16 추가)

train 한 장 → 4쌍 (prompt.py 설명 참고)
- 시간표 힌트: 실제 값 / 뒤집은 값  ×  교탁·복도 힌트: YOLO 실제 값 / 뺌
- 정답은 네 쌍 모두 사람이 매긴 정답 (사진 기준)
- 정답 "모름"도 UNKNOWN 예시로 넣는다 (CLAUDE.md: unknown 예시 포함)
val·test 한 장 → 1쌍: 운영과 같은 조건 (힌트 모두 실제 값). "모름"은 채점하지 않으므로 뺀다

주의: train 1,600여 쌍이어도 서로 다른 장면은 약 430장이다 (같은 사진에 힌트만 바꾼 것)

실행 (저장소 루트에서):
    uv run python -m finetune.class_state.build_dataset
결과 (커밋하지 않음, 사진 경로가 들어 있다):
    finetune/data/class_state/{train,val,test}.jsonl, summary.json
"""

import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "v2"
sys.path.insert(0, str(V2))   # 시간표는 운영 코드(v2/presence)의 것을 그대로 쓴다 — 평가와 같은 판정이어야 해서

from presence.timetable import load_timetable  # noqa: E402

from .prompt import answer_json, build_prompt  # noqa: E402

ROOM = "301"
SPLITS = {
    # 12-03·12-04·11-27(오전만 사진 있음)은 첫 학습(r16_lr1e-4)이 과적합된 뒤 장면을 늘리려고 더한 날짜 (2026-12-16). val·test는 그대로 둔다
    "train": ["2026-11-17", "2026-11-18", "2026-11-20", "2026-11-23", "2026-11-24", "2026-12-01", "2026-12-03", "2026-12-04", "2026-11-27"],
    "val": ["2026-11-26"],
    "test": ["2026-10-23", "2026-11-19", "2026-11-25", "2026-12-02"],
}
OUT = ROOT / "finetune" / "data" / "class_state"


def read_keyed(path: Path, value) -> dict[str, object]:
    with open(path, encoding="utf-8-sig") as f:
        return {f"{r['날짜']} {r['시각']}": value(r) for r in csv.DictReader(f)}


def record(label: dict, scheduled: bool, monitor: str, front: int | None, variant: str) -> dict:
    return {
        "id": f"{label['날짜']}_{label['시각'].replace(':', '')}_{variant}",
        "image": label["파일"],
        "date": label["날짜"], "time": label["시각"], "label": label["상태"],
        "hints": {"scheduled": scheduled, "monitor": monitor, "front": front},
        "messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_prompt(scheduled, monitor, front)}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer_json(label["상태"])}]},
        ],
    }


def main() -> None:
    timetable = load_timetable(ROOM)
    monitor = read_keyed(V2 / "data" / "screen" / f"monitor_pred_{ROOM}.csv", lambda r: r["모니터"])
    front = {}
    for name in (f"zone_counts_{ROOM}.csv", f"zone_counts_{ROOM}_unknown.csv"):
        front |= read_keyed(V2 / "data" / "zones" / name, lambda r: int(r["교탁"]) + int(r["복도"]))

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, days in SPLITS.items():
        records = []
        for day in days:
            with open(V2 / "data" / "labels" / f"state_{ROOM}_{day}.csv", encoding="utf-8-sig") as f:
                labels = list(csv.DictReader(f))
            keep = ("수업", "자습", "모름") if split == "train" else ("수업", "자습")
            for label in (r for r in labels if r["상태"] in keep):
                key = f"{label['날짜']} {label['시각']}"
                scheduled = timetable.in_class(datetime.fromisoformat(key))
                if split == "train":
                    for sched, s_tag in ((scheduled, "tt"), (not scheduled, "ttflip")):
                        for fr, f_tag in ((front[key], "front"), (None, "nofront")):
                            records.append(record(label, sched, monitor[key], fr, f"{s_tag}_{f_tag}"))
                else:
                    records.append(record(label, scheduled, monitor[key], front[key], "real"))
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        photos = {(r["date"], r["time"]) for r in records}
        # 시간표 힌트와 정답이 같은 쌍의 비율: train은 뒤집기 덕분에 50% 근처여야 시간표만 따라 하는 지름길이 막힌다
        agree = sum((r["hints"]["scheduled"] and r["label"] == "수업") or (not r["hints"]["scheduled"] and r["label"] == "자습")
                    for r in records if r["label"] != "모름")
        n_scored = sum(r["label"] != "모름" for r in records)
        summary[split] = {"days": days, "pairs": len(records), "photos": len(photos),
                          "labels": dict(Counter(r["label"] for r in records)),
                          "timetable_hint_matches_label": f"{agree}/{n_scored} ({agree / n_scored:.1%})"}
        print(f"{split:5s} {len(records):5d}쌍 · 사진 {len(photos)}장 · {dict(Counter(r['label'] for r in records))} "
              f"· 시간표 힌트 = 정답 {summary[split]['timetable_hint_matches_label']}")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
