"""
기능 7 모델 평가: test(또는 val) JSONL의 질문을 그대로 넣고 정답과 비교한다. 범용 모델과 파인튜닝 모델을 같은 코드로 잰다.

보고 (분모 함께)
- 균형 정확도 (수업·자습 정확도의 평균), 클래스별, UNKNOWN 답 수
- 시간표 힌트와 실제가 다른 사진: 몇 장 고쳤나 / 시간표가 맞던 사진을 몇 장 망쳤나  ← 하이브리드가 보탠 것
- 시간표 힌트를 그대로 따라 말한 비율 (높을수록 사진을 안 보고 힌트를 베낀 것)
- JSON 준수율, 평균 시간, 최대 GPU 메모리

추론은 v2/check_vlm_state.py의 load_model·ask·parse_json을 그대로 쓴다 (greedy, 생각 모드 끔, 최대 64토큰).
범용 모델 측정(2단계)과 추론 방식이 같아야 숫자를 비교할 수 있기 때문이다.

실행 (저장소 루트에서):
    uv run python -m finetune.class_state.evaluate --model Qwen/Qwen3.5-2B --quant 4bit
    uv run python -m finetune.class_state.evaluate --model Qwen/Qwen3.5-2B --quant 4bit --adapter finetune/runs/<이름>   (파인튜닝 후)
결과: finetune/results/class_state/<모델>_<정밀도>[_<어댑터>]_<split>.csv (커밋함: 사진 없이 시각·정답·예측만)
"""

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2"))
from check_vlm_state import ask, load_model, parse_json, pick_device  # noqa: E402
from scripts.class_rule_monitor_eval import rules  # noqa: E402  (규칙 채점과 같은 계산)

from .prompt import CODES, LONG_EDGE  # noqa: E402

DATA = ROOT / "finetune" / "data" / "class_state"
RESULTS = ROOT / "finetune" / "results" / "class_state"


def load_image(path: str) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((LONG_EDGE, LONG_EDGE))   # 학습 때와 같은 크기
    return image


def balanced(rows: list[dict], key: str) -> float:
    recalls = []
    for state in ("수업", "자습"):
        group = [r for r in rows if r["정답"] == state]
        if group:
            recalls.append(sum(r[key] == state for r in group) / len(group))
    return sum(recalls) / len(recalls)


def rule_answer(r: dict) -> str:
    """운영 규칙(시간표 ± 모니터 + 교탁·복도)의 답. 모델이 "모름"일 때 대신 쓴다."""
    in_tt = r["시간표힌트"] is True or r["시간표힌트"] == "True"
    return "수업" if rules(in_tt, r["모니터힌트"], int(r["교탁복도"]))["T±M+Z"] else "자습"


def unknown_report(rows: list[dict]) -> dict:
    """모델이 "모름"이라고 답할 수 있을 때의 숫자 세 개 (2026-12-17 사용자와 정함).

    ① 답한 비율: 수업/자습으로 답한 사진 / 전체
    ② 답한 것 중 균형 정확도: 모델이 자신 있게 답했을 때 얼마나 맞나
    ③ 시스템 균형 정확도 (주 결과): "모름"(또는 JSON 실패)이면 규칙의 답으로 바꿔 전체를 채점 → 규칙과 같은 분모로 비교
    ①이 낮으면 ③이 규칙과 같아져도 모델은 하는 일이 없다 → ①을 같이 본다
    """
    answered = [r for r in rows if r["예측"] in ("수업", "자습")]
    for r in rows:
        r["시스템"] = r["예측"] if r["예측"] in ("수업", "자습") else rule_answer(r)
    out = {
        "① 답한 비율": f"{len(answered)}/{len(rows)} ({len(answered) / len(rows):.1%})",
        "② 답한 것 중 균형 정확도": f"{balanced(answered, '예측'):.1%}" if answered else "-",
        "③ 시스템 균형 정확도 (모름 → 규칙)": f"{balanced(rows, '시스템'):.1%}",
        "③ 시스템 오답": sum(r["시스템"] != r["정답"] for r in rows),
    }
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


def report(rows: list[dict]) -> dict:
    per = {}
    for state in ("수업", "자습"):
        group = [r for r in rows if r["정답"] == state]
        per[state] = (sum(r["예측"] == state for r in group), len(group))
    balanced = sum(h / n for h, n in per.values()) / len(per)
    tt = lambda r: "수업" if r["시간표힌트"] == "True" or r["시간표힌트"] is True else "자습"
    disagree = [r for r in rows if tt(r) != r["정답"]]
    agree = [r for r in rows if tt(r) == r["정답"]]
    out = {
        "사진": len(rows),
        "균형 정확도": f"{balanced:.1%}",
        "정확도": f"{sum(r['예측'] == r['정답'] for r in rows) / len(rows):.1%}",
        "수업": f"{per['수업'][0]}/{per['수업'][1]}", "자습": f"{per['자습'][0]}/{per['자습'][1]}",
        "UNKNOWN 답": sum(r["예측"] == "모름" for r in rows),
        "시간표 오답 고침": f"{sum(r['예측'] == r['정답'] for r in disagree)}/{len(disagree)}",
        "시간표 정답 망침": sum(r["예측"] != r["정답"] for r in agree),
        "시간표 힌트 따라 말함": f"{sum(r['예측'] == tt(r) for r in rows) / len(rows):.1%}",
        "JSON 준수율": f"{sum(r['예측'] is not None for r in rows) / len(rows):.1%}",
        "평균 초/장": round(sum(r["초"] for r in rows) / len(rows), 2),
    }
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="기능 7 VLM 평가 (범용·파인튜닝 공통)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--quant", choices=["none", "8bit", "4bit"], default="4bit")
    parser.add_argument("--adapter", type=Path, help="LoRA 어댑터 폴더 (파인튜닝 모델)")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    records = [json.loads(line) for line in open(DATA / f"{args.split}.jsonl", encoding="utf-8")]
    if args.limit:
        records = records[: args.limit]
    device = pick_device()
    processor, model = load_model(args.model, device, args.quant)
    if args.adapter:
        from peft import PeftModel   # finetune 그룹 패키지 (uv sync --group finetune)
        model = PeftModel.from_pretrained(model, str(args.adapter))
        model.eval()
    print(f"모델 {args.model} / {args.quant} / 어댑터 {args.adapter or '없음'} / {args.split} {len(records)}장 / {device} ({platform.node()})")

    rows = []
    for i, rec in enumerate(records, 1):
        prompt = rec["messages"][0]["content"][1]["text"]
        start = time.perf_counter()
        text = ask(processor, model, load_image(rec["image"]), prompt)
        seconds = time.perf_counter() - start
        data = parse_json(text)
        pred = CODES.get(str(data.get("state", "")).upper()) if data else None
        rows.append({"날짜": rec["date"], "시각": rec["time"], "정답": rec["label"], "예측": pred,
                     "시간표힌트": rec["hints"]["scheduled"], "모니터힌트": rec["hints"]["monitor"],
                     "교탁복도": rec["hints"]["front"], "원문": text, "초": round(seconds, 2)})
        print(f"\r{i}/{len(records)}", end="", flush=True)
    print()
    summary = report(rows)
    summary |= unknown_report(rows)
    if device == "cuda":
        summary["최대 GPU 메모리 GB"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        print(f"  최대 GPU 메모리: {summary['최대 GPU 메모리 GB']} GB")

    RESULTS.mkdir(parents=True, exist_ok=True)
    # 어댑터 폴더 이름(best, step_125)만 쓰면 학습끼리 파일이 겹친다 → 학습 이름(runs/<run>)을 앞에 붙인다
    tag = f"_{args.adapter.parent.name}_{args.adapter.name}" if args.adapter else ""
    name = f"{args.model.replace('/', '_')}_{args.quant}{tag}_{args.split}"
    with open(RESULTS / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {RESULTS / name}.csv")


if __name__ == "__main__":
    main()
