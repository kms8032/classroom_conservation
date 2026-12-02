"""
범용 VLM이 광각 사진만 보고 강의실 상태(수업 / 자습 / 빈 강의실)를 얼마나 맞히는지 잰다.

- 정답: make_state_labels.py 로 사람이 매긴 CSV ("모름"은 채점에서 뺀다)
- 프롬프트는 일부러 단순하게 둔다. 이번 측정은 "아무것도 고치지 않았을 때"의 기준 정확도이기 때문이다.
  나중에 프롬프트를 고치거나 파인튜닝한 결과를 이 숫자와 비교한다.
- 사진은 장비 밖으로 보내지 않는다. 모델을 내려받아 이 컴퓨터 안에서만 돌린다.

실행 (v2 폴더에서):
    uv run python check_vlm_state.py --labels data/labels/state_301_2026-12-01.csv --model Qwen/Qwen3.5-2B
    uv run python check_vlm_state.py --labels ... --model Qwen/Qwen3.5-4B --quant 4bit   (3050·5060, CUDA에서만)

결과:
    data/vlm/<모델>_<정밀도>_<장비>.csv   사진마다 정답, 예측, 모델 원문, 걸린 시간
    화면 출력: 정확도(분모 포함), 상태별 결과, JSON 준수율, 평균 시간, 최대 메모리
"""

import argparse
import csv
import json
import platform
import re
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent / "data" / "vlm"
LONG_EDGE = 1280   # 광각 원본(3632x1632)을 이 길이로 줄여 넣는다. 이미지 토큰 수(=메모리·시간)를 모델마다 같게 맞추기 위함

# 모델은 영어 코드로 답하게 하고, 여기서 한국어 정답 이름으로 바꾼다.
# 한국어로 직접 답하게 하면 띄어쓰기·동의어("공부 중", "빈방") 때문에 채점이 흔들리기 때문이다.
CODE_TO_STATE = {"CLASS": "수업", "SELF_STUDY": "자습", "EMPTY": "빈 강의실", "UNKNOWN": "모름"}
STATES = ["수업", "자습", "빈 강의실"]   # 채점 대상

PROMPT = """This is a photo from a wide-angle CCTV camera at the back of a university classroom.
The front of the room has a large monitor used instead of a whiteboard.

Classify the current state of the classroom:
- CLASS: a lesson is in progress. Several people face the same direction (the instructor or the front monitor).
- SELF_STUDY: people are present but each is doing their own work (not a lesson).
- EMPTY: no people are visible. Bags, clothes or dolls on seats do not count as people.
- UNKNOWN: you cannot decide from this photo.

Answer with JSON only, no other text:
{"state": "CLASS" | "SELF_STUDY" | "EMPTY" | "UNKNOWN", "people": <number of visible people>}"""


# ──────────────────────────────────────────────
# 모델 불러오기
# ──────────────────────────────────────────────
def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_id: str, device: str, quant: str):
    """양자화(quant)는 CUDA에서만 된다 (bitsandbytes가 CUDA 전용). 맥북은 bf16 그대로 올린다."""
    from transformers import AutoProcessor
    try:   # 최신 transformers의 이름. 예전 버전이면 아래 이름을 쓴다
        from transformers import AutoModelForMultimodalLM as AutoVLM
    except ImportError:
        from transformers import AutoModelForImageTextToText as AutoVLM

    processor = AutoProcessor.from_pretrained(model_id)
    kwargs = {"dtype": torch.bfloat16}
    if quant != "none":
        if device != "cuda":
            raise SystemExit("--quant 은 CUDA(3050·5060)에서만 쓸 수 있습니다. 맥북에서는 --quant none 으로 실행하세요.")
        from transformers import BitsAndBytesConfig   # bitsandbytes 패키지가 필요하다
        if quant == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = "auto"
        model = AutoVLM.from_pretrained(model_id, **kwargs)
    else:
        model = AutoVLM.from_pretrained(model_id, **kwargs).to(device)
    model.eval()
    return processor, model


# ──────────────────────────────────────────────
# 한 장 판정
# ──────────────────────────────────────────────
def load_image(path: str) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((LONG_EDGE, LONG_EDGE))
    return image


@torch.inference_mode()
def ask(processor, model, image: Image.Image) -> str:
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device)
    # 분류라서 매번 같은 답이 나오게 무작위 샘플링을 끈다 (greedy). 같은 사진 → 같은 답이어야 비교가 된다
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    return processor.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def parse_answer(text: str) -> tuple[str | None, int | None]:
    """모델 원문 → (상태, 인원). JSON을 지키지 않았으면 상태 None."""
    match = re.search(r"\{.*?\}", text, re.S)   # 앞뒤에 다른 글이나 ```json 이 붙어도 중괄호 부분만 꺼낸다
    if not match:
        return None, None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, None
    state = CODE_TO_STATE.get(str(data.get("state", "")).upper())
    people = data.get("people")
    return state, people if isinstance(people, int) else None


# ──────────────────────────────────────────────
# 채점
# ──────────────────────────────────────────────
def report(rows: list[dict]) -> None:
    scored = [r for r in rows if r["정답"] in STATES]
    if not scored:
        print("채점할 사진이 없습니다 (정답이 모두 '모름'이거나 비어 있음).")
        return

    hit = sum(r["예측"] == r["정답"] for r in scored)
    print(f"\n정확도: {hit / len(scored) * 100:.1f}%  ({hit}/{len(scored)}, 정답 '모름' {len(rows) - len(scored)}장 제외)")

    # 기준선: 가장 많은 정답 하나만 계속 말해도 나오는 정확도. 이것보다 높아야 의미가 있다
    most, most_n = Counter(r["정답"] for r in scored).most_common(1)[0]
    print(f"기준선 (항상 '{most}'라고 답하기): {most_n / len(scored) * 100:.1f}%")

    print("\n정답별 (맞힘 / 전체) 와 틀린 예측:")
    for state in STATES:
        group = [r for r in scored if r["정답"] == state]
        if not group:
            print(f"  {state:<6} 사진 없음")
            continue
        ok = sum(r["예측"] == state for r in group)
        wrong = Counter(r["예측"] or "JSON 실패" for r in group if r["예측"] != state)
        print(f"  {state:<6} {ok}/{len(group)}  " + ", ".join(f"→{k} {v}" for k, v in wrong.items()))

    parsed = sum(r["예측"] is not None for r in rows)
    print(f"\nJSON 준수율: {parsed / len(rows) * 100:.1f}% ({parsed}/{len(rows)})")
    print(f"평균 시간: {sum(r['초'] for r in rows) / len(rows):.2f}초/장")

    unknown_rows = [r for r in rows if r["정답"] == "모름"]
    if unknown_rows:
        print("\n정답 '모름' 사진에 대한 모델 답 (참고): "
              + ", ".join(f"{r['시각']}→{r['예측'] or 'JSON 실패'}" for r in unknown_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="범용 VLM 강의실 상태 판정 정확도")
    parser.add_argument("--labels", required=True, help="make_state_labels.py 로 만든 정답 CSV")
    parser.add_argument("--model", required=True, help="Hugging Face 모델 ID (예: Qwen/Qwen3.5-2B)")
    parser.add_argument("--quant", choices=["none", "8bit", "4bit"], default="none")
    parser.add_argument("--limit", type=int, help="앞에서부터 이 장수만 (처음 돌려볼 때 확인용)")
    args = parser.parse_args()

    with open(args.labels, encoding="utf-8-sig") as f:
        labels = [r for r in csv.DictReader(f) if r["상태"]]
    if args.limit:
        labels = labels[: args.limit]

    device = pick_device()
    print(f"모델 {args.model} / 정밀도 {args.quant if args.quant != 'none' else 'bf16'} / 장비 {device} ({platform.node()})")
    print(f"사진 {len(labels)}장, 입력 긴 변 {LONG_EDGE}px")
    if device == "mps":
        print("※ 맥북 결과: 정확도만 참고. 속도·메모리는 3050·5060에서 다시 잰다")

    load_start = time.perf_counter()
    processor, model = load_model(args.model, device, args.quant)
    print(f"모델 불러오기 {time.perf_counter() - load_start:.1f}초")

    rows = []
    for i, label in enumerate(labels, start=1):
        image = load_image(label["파일"])
        start = time.perf_counter()
        text = ask(processor, model, image)
        seconds = time.perf_counter() - start
        state, people = parse_answer(text)
        rows.append({"시각": label["시각"], "정답": label["상태"], "예측": state, "모델인원": people,
                     "정답인원": label.get("인원", ""), "원문": text, "초": round(seconds, 2), "파일": label["파일"]})
        mark = "" if state == label["상태"] or label["상태"] == "모름" else "  ✗"
        print(f"[{i}/{len(labels)}] {label['시각']} 정답 {label['상태']:<5} 예측 {state or 'JSON 실패':<5} {seconds:.1f}초{mark}")

    report(rows)
    if device == "cuda":
        print(f"최대 GPU 메모리: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    precision = args.quant if args.quant != "none" else "bf16"
    out = OUT_DIR / f"{args.model.replace('/', '_')}_{precision}_{device}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
