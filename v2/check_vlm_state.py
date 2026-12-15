"""
범용 VLM이 광각 사진만 보고 강의실 상태(수업 / 자습 / 빈 강의실)를 얼마나 맞히는지 잰다.

- 정답: make_state_labels.py 로 사람이 매긴 CSV ("모름"은 채점에서 뺀다)
- 프롬프트는 일부러 단순하게 둔다. 이번 측정은 "아무것도 고치지 않았을 때"의 기준 정확도이기 때문이다.
  나중에 프롬프트를 고치거나 파인튜닝한 결과를 이 숫자와 비교한다.
- 사진은 장비 밖으로 보내지 않는다. 모델을 내려받아 이 컴퓨터 안에서만 돌린다.

실행 (v2 폴더에서):
    uv run python check_vlm_state.py --labels data/labels/state_301_2026-12-01.csv --model Qwen/Qwen3.5-2B
    uv run python check_vlm_state.py --labels ... --model Qwen/Qwen3.5-4B --quant 4bit   (3050·5060, CUDA에서만)
    uv run python check_vlm_state.py --labels ... --model Qwen/Qwen3.5-4B --quant 4bit --only-people --prompt v2
    uv run python check_vlm_state.py --labels ... --model Qwen/Qwen3.5-2B --quant none --only-people --prompt v4

프롬프트 버전:
    v1  VLM에게 결론(수업/자습/빈 강의실)을 직접 묻는다
    v2  VLM에게는 사진에 보이는 사실(중앙 모니터 화면, 인원)만 묻고, 결론은 규칙으로 낸다
        규칙: 인원 0 → 빈 강의실 / 중앙 모니터에 수업 자료·프로그램 → 수업 / 그 밖(바탕화면·꺼짐) → 자습
        (정답을 매긴 사람의 기준: "중앙 모니터에 바탕화면이 아닌 수업 자료가 떠 있으면 수업")
    v3  v2와 같은 질문이지만, 사진 전체 대신 미러링 모니터가 있는 띠(MONITOR_BAND)만 원본 해상도로 잘라서 보여준다
        v2에서 모니터가 너무 작게 보여 UNKNOWN이 18/57장 나왔기 때문. 인원은 이 띠로 셀 수 없어서 --only-people 과 함께 쓴다
    v4  v3와 같은 사진(모니터 띠)·같은 선택지·같은 규칙. 답변 양식만 바꿨다
        2B 모델이 v3 양식 {"front_monitor": "CONTENT" | "DESKTOP" | ...}을 그대로 베껴 써서 JSON 실패(Qwen3.5-2B 42/57)가 났기 때문
    v5  하이브리드 2단계 (2026-12-10). 사진 전체 + 힌트 두 개(시간표상 수업 시간인지, 모니터 규칙 결과)를 주고 결론(수업/자습)을 묻는다
        "수업 중" = 지금 강의를 하고 있는 순간 (기능정의서 기능 7). 시간표는 대개 맞지만 취소·늦은 시작·연장이 있어
        사진에서 강사가 앞에 있는지, 여러 명이 같은 곳을 보는지로 판단하게 한다. --room, --monitor-csv 가 필요하다

v5 실행 예 (정답 여러 날):
    uv run python check_vlm_state.py --labels data/labels/state_301_2026-11-*.csv data/labels/state_301_2026-12-01.csv \
        --model Qwen/Qwen3.5-4B --quant 4bit --only-people --prompt v5 --monitor-csv data/screen/monitor_pred_301.csv

결과:
    data/vlm/<모델>_<정밀도>_<장비>_<프롬프트>.csv   사진마다 정답, 예측, 모델 원문, 걸린 시간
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

PROMPT_V1 = """This is a photo from a wide-angle CCTV camera at the back of a university classroom.
The front of the room has a large monitor used instead of a whiteboard.

Classify the current state of the classroom:
- CLASS: a lesson is in progress. Several people face the same direction (the instructor or the front monitor).
- SELF_STUDY: people are present but each is doing their own work (not a lesson).
- EMPTY: no people are visible. Bags, clothes or dolls on seats do not count as people.
- UNKNOWN: you cannot decide from this photo.

Answer with JSON only, no other text:
{"state": "CLASS" | "SELF_STUDY" | "EMPTY" | "UNKNOWN", "people": <number of visible people>}"""

# v2: 결론 대신 "보이는 사실"만 묻는다.
# 수업 여부는 시간표처럼 사진 밖의 정보에도 달려 있어서, 사진만 보는 VLM에게 결론을 맡기면 근거 없이 찍게 된다.
# 중앙 모니터 화면이 바탕화면인지 수업 자료인지는 사진에 보이고, 규칙으로는 구분하기 어려워 VLM이 맡기 좋다.
PROMPT_V2 = """This is a photo from a wide-angle CCTV camera at the back of a university computer lab.
In the middle of the room, there are monitors mounted high above the students' heads, facing each other.
These raised monitors mirror the instructor's computer, so they all show the same screen.
They are NOT the students' own desk monitors.

Look ONLY at those raised mirroring monitors above the students and report what they show:
- CONTENT: lecture material, slides, code, a document or a running program
- DESKTOP: a computer desktop screen (wallpaper with icons), a login or lock screen
- OFF: the screens are black or turned off
- UNKNOWN: you cannot see them clearly

Also count the people visible in the room.

Answer with JSON only, no other text:
{"front_monitor": "CONTENT" | "DESKTOP" | "OFF" | "UNKNOWN", "people": <number of visible people>}"""

# v3: 미러링 모니터가 있는 띠만 잘라서 보여준다. 사람 수는 셀 수 없으므로 묻지 않는다
PROMPT_V3 = """This image is a horizontal strip cropped from a CCTV photo of a university computer lab.
It shows several monitors mounted above the students' heads. They usually mirror the instructor's computer,
but different monitors may show different screens. Check EVERY monitor in the image.

Report what the monitors show:
- CONTENT: at least one monitor shows lecture material, slides, code, a document, a running program,
  or handwriting / drawings (digital whiteboard notes)
- DESKTOP: every visible monitor shows only a computer desktop (wallpaper with icons), a login or lock screen
- OFF: every monitor is black or turned off
- UNKNOWN: you cannot see the screens clearly

If even one monitor shows CONTENT, answer CONTENT.

Answer with JSON only, no other text:
{"front_monitor": "CONTENT" | "DESKTOP" | "OFF" | "UNKNOWN"}"""

# v4: v3와 같은 사진(모니터 띠)·같은 선택지 정의. 답변 양식만 바꿨다
# 2B 모델이 v3의 양식 {"front_monitor": "CONTENT" | "DESKTOP" | ...}를 그대로 베껴 써서
# JSON 실패(Qwen3.5-2B 42/57)가 났기 때문. 한 칸에 여러 값을 나열하지 않고, 고를 값을 자리표시자로 둔다
PROMPT_V4 = """This image is a horizontal strip cropped from a CCTV photo of a university computer lab.
It shows several monitors mounted above the students' heads. They usually mirror the instructor's computer,
but different monitors may show different screens. Check EVERY monitor in the image.

Decide which ONE of these codes describes the monitors:
- CONTENT: at least one monitor shows lecture material, slides, code, a document, a running program,
  or handwriting / drawings (digital whiteboard notes)
- DESKTOP: every visible monitor shows only a computer desktop (wallpaper with icons), a login or lock screen
- OFF: every monitor is black or turned off
- UNKNOWN: you cannot see the screens clearly

If even one monitor shows CONTENT, choose CONTENT.

Reply with one JSON object and nothing else.
Replace <CODE> with exactly one of the four codes above. Do not list several codes.
{"front_monitor": "<CODE>"}"""

# v5: 하이브리드. 시간표·모니터 힌트를 주되 "사진이 우선"이라고 알린다.
# 힌트만 따라 말하면 시간표 규칙(91.4%)과 같은 결과가 나오므로, 채점에서 "시간표와 실제가 다른 사진"을 따로 본다
# "설명하지 말라"를 넣은 이유: 처음 문장에서는 4B가 근거를 길게 쓰다 64토큰에서 잘려 JSON 실패 5/5가 났다
PROMPT_V5 = """This is a photo from a wide-angle CCTV camera at the back of a university computer lab.
The instructor teaches from the front of the room. Monitors mounted above the students' heads mirror the instructor's screen.

Decide whether a lesson is being taught RIGHT NOW:
- CLASS: an instructor is teaching now. Typical signs: a person standing or sitting at the front facing the students,
  many students facing the same direction (the front or the raised monitors), or an instructor walking around helping students.
- SELF_STUDY: people are present but each is doing their own work, chatting, or waiting. No one is teaching.
- UNKNOWN: you cannot decide from this photo.

Hints (usually right, but NOT always):
- Timetable: {schedule}
- Raised monitors (automatic detector): {monitor}
Classes are sometimes cancelled, start late, or run over time, and monitors are often left on after class.
When the photo clearly shows otherwise, trust the photo over the hints.

Do not explain your reasoning. Your whole reply must be this one line of JSON,
with <CODE> replaced by exactly one of CLASS, SELF_STUDY, UNKNOWN:
{{"state": "<CODE>"}}"""
PROMPTS = {"v1": PROMPT_V1, "v2": PROMPT_V2, "v3": PROMPT_V3, "v4": PROMPT_V4, "v5": PROMPT_V5}
HINT_VERSIONS = {"v5"}   # 시간표·모니터 힌트를 넣는 버전 (--room, --monitor-csv 필요)
MONITOR_HINT = {"OFF": "all turned off", "DESKTOP": "showing a computer desktop (not lecture material)",
                "CONTENT": "showing lecture material", "UNKNOWN": "unknown"}

# v3·v4에서 잘라낼 범위 (301호 광각 CCTV 5 원본 3632x1632 기준). 미러링 모니터 8대가 모두 이 띠 안에 있다.
# 2026-12-03 눈금 사진(grid_cam5.jpg)으로 정함. 카메라가 움직이면 다시 정해야 한다
MONITOR_BAND = (300, 500, 3000, 1000)
MONITOR_CODES = {"CONTENT", "DESKTOP", "OFF", "UNKNOWN"}
# 모니터 띠만 잘라서 보여주는 버전. 이 버전들은 사진 전체가 아니라 MONITOR_BAND만 쓰고, 인원을 묻지 않는다
CROP_VERSIONS = {"v3", "v4"}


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
def load_image(path: str, version: str) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if version in CROP_VERSIONS:
        # 줄이지 않고 원본 해상도로 띠만 자른다. 모니터 화면 내용(바탕화면인지 자료인지)을 읽을 수 있게 하기 위함
        return image.crop((MONITOR_BAND))
    image.thumbnail((LONG_EDGE, LONG_EDGE))
    return image


@torch.inference_mode()
def ask(processor, model, image: Image.Image, prompt: str) -> str:
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        enable_thinking=False,   # 생각하는 글 없이 바로 답하게 (Qwen3.5-4B는 기본이 생각 모드라 JSON 전에 잘렸음)
    ).to(model.device)
    # 분류라서 매번 같은 답이 나오게 무작위 샘플링을 끈다 (greedy). 같은 사진 → 같은 답이어야 비교가 된다
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    return processor.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def parse_json(text: str) -> dict | None:
    """모델 원문에서 JSON 부분만 꺼낸다. 앞뒤에 다른 글이나 ```json 이 붙어도 중괄호 부분만 읽는다."""
    match = re.search(r"\{.*?\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def parse_answer(text: str, version: str) -> tuple[str | None, int | None, str | None]:
    """모델 원문 → (상태, 인원, 모니터). JSON을 지키지 않았으면 상태 None.

    v1: 모델이 답한 상태를 그대로 쓴다
    v2: 모델이 본 사실(모니터, 인원)로 규칙을 적용해 상태를 만든다
    """
    data = parse_json(text)
    if data is None:
        return None, None, None
    people = data.get("people")
    people = people if isinstance(people, int) else None

    if version in ("v1", "v5"):
        return CODE_TO_STATE.get(str(data.get("state", "")).upper()), people, None

    monitor = str(data.get("front_monitor", "")).upper()
    if monitor not in MONITOR_CODES:
        return None, people, None
    if version == "v2" and people == 0:   # v3·v4는 띠만 보여줘서 인원을 모른다 (--only-people 전제)
        state = "빈 강의실"
    elif monitor == "CONTENT":
        state = "수업"
    else:
        state = "자습"
    return state, people, monitor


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
    # 균형 정확도: 정답별 맞힘 비율의 평균. 한쪽으로만 찍으면 (클래스가 2개면) 50%가 나와서 티가 난다
    recalls = [sum(r["예측"] == s for r in scored if r["정답"] == s) / n
               for s in STATES if (n := sum(r["정답"] == s for r in scored))]
    print(f"균형 정확도: {sum(recalls) / len(recalls) * 100:.1f}%")

    print("\n정답별 (맞힘 / 전체) 와 틀린 예측:")
    for state in STATES:
        group = [r for r in scored if r["정답"] == state]
        if not group:
            print(f"  {state:<6} 사진 없음")
            continue
        ok = sum(r["예측"] == state for r in group)
        wrong = Counter(r["예측"] or "JSON 실패" for r in group if r["예측"] != state)
        print(f"  {state:<6} {ok}/{len(group)}  " + ", ".join(f"→{k} {v}" for k, v in wrong.items()))

    if any(r.get("시간표") for r in rows):
        # 하이브리드가 시간표에 보탠 것: 시간표와 실제가 다른 사진을 몇 장 고쳤고, 맞던 사진을 몇 장 망쳤나
        tt_pred = lambda r: "수업" if r["시간표"] == "수업 시간" else "자습"
        disagree = [r for r in scored if tt_pred(r) != r["정답"]]
        agree = [r for r in scored if tt_pred(r) == r["정답"]]
        fixed = sum(r["예측"] == r["정답"] for r in disagree)
        broken = sum(r["예측"] != r["정답"] for r in agree)
        print(f"\n시간표와 실제가 다른 사진: {fixed}/{len(disagree)} 맞힘 · 시간표가 맞던 사진 {len(agree)}장 중 {broken}장 망침")
        follow = sum(r["예측"] == tt_pred(r) for r in scored)
        print(f"시간표 힌트와 같은 답: {follow}/{len(scored)} ({follow / len(scored) * 100:.1f}%)")

    parsed = sum(r["예측"] is not None for r in rows)
    print(f"\nJSON 준수율: {parsed / len(rows) * 100:.1f}% ({parsed}/{len(rows)})")
    print(f"평균 시간: {sum(r['초'] for r in rows) / len(rows):.2f}초/장")

    unknown_rows = [r for r in rows if r["정답"] == "모름"]
    if unknown_rows:
        print("\n정답 '모름' 사진에 대한 모델 답 (참고): "
              + ", ".join(f"{r['시각']}→{r['예측'] or 'JSON 실패'}" + (f"({r['모니터']})" if r.get("모니터") else "")
                          for r in unknown_rows))

    # v2: 모델이 본 모니터 상태별로 정답이 어떻게 나뉘는지 (규칙이 맞는지 확인용)
    if any(r.get("모니터") for r in rows):
        print("\n모델이 본 중앙 모니터 → 정답 분포:")
        for monitor in ["CONTENT", "DESKTOP", "OFF", "UNKNOWN"]:
            group = [r for r in rows if r.get("모니터") == monitor]
            if group:
                print(f"  {monitor:<8} {len(group):>3}장  " + ", ".join(f"{k} {v}" for k, v in Counter(r["정답"] for r in group).items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="범용 VLM 강의실 상태 판정 정확도")
    parser.add_argument("--labels", required=True, nargs="+", help="make_state_labels.py 로 만든 정답 CSV (여러 날 가능)")
    parser.add_argument("--model", required=True, help="Hugging Face 모델 ID (예: Qwen/Qwen3.5-2B)")
    parser.add_argument("--quant", choices=["none", "8bit", "4bit"], default="none")
    parser.add_argument("--limit", type=int, help="앞에서부터 이 장수만 (처음 돌려볼 때 확인용)")
    parser.add_argument("--only-people", action="store_true",
                        help="정답이 수업·자습인 사진만 (사람 있음/없음은 YOLO가 맡기 때문)")
    parser.add_argument("--prompt", choices=list(PROMPTS), default="v1",   # PROMPTS에 추가하면 자동으로 선택지에 들어간다
                        help="v1: 결론을 묻기, v2: 모니터·인원만 묻고 규칙으로 판단, v3: 모니터 띠만 잘라서 묻기, "
                             "v4: v3와 같고 답변 양식만 바꿈, v5: 시간표·모니터 힌트 + 사진 전체로 결론")
    parser.add_argument("--room", default="301", help="v5: 시간표 config/timetable_<room>.json")
    parser.add_argument("--monitor-csv", help="v5: 모니터 규칙 결과 CSV (날짜,시각,모니터)")
    args = parser.parse_args()

    labels = []
    for path in args.labels:
        with open(path, encoding="utf-8-sig") as f:
            labels += [r for r in csv.DictReader(f) if r["상태"]]
    hints = args.prompt in HINT_VERSIONS
    if hints:
        from datetime import datetime
        from presence.timetable import load_timetable
        if not args.monitor_csv:
            raise SystemExit(f"{args.prompt}는 모니터 힌트가 필요합니다: --monitor-csv")
        timetable = load_timetable(args.room)
        with open(args.monitor_csv, encoding="utf-8-sig") as f:
            monitor_of = {f"{r['날짜']} {r['시각']}": r["모니터"] for r in csv.DictReader(f)}
        # 시험 기간은 기능 7 평가에서 뺀다 (기능정의서 기능 7 ⑥)
        labels = [r for r in labels if not timetable.is_exam(datetime.fromisoformat(r["날짜"]).date())]
    if args.prompt in CROP_VERSIONS and not args.only_people:
        raise SystemExit(f"{args.prompt}는 모니터 띠만 보여줘서 사람 수를 알 수 없습니다. --only-people 과 함께 실행하세요.")
    if args.only_people:
        labels = [r for r in labels if r["상태"] in ("수업", "자습")]
    if args.limit:
        labels = labels[: args.limit]

    device = pick_device()
    print(f"모델 {args.model} / 정밀도 {args.quant if args.quant != 'none' else 'bf16'} / 장비 {device} ({platform.node()})")
    size = f"모니터 영역 {MONITOR_BAND} 원본 해상도" if args.prompt in CROP_VERSIONS else f"긴 변 {LONG_EDGE}px"
    print(f"사진 {len(labels)}장, 입력 {size}, 프롬프트 {args.prompt}")
    if device == "mps":
        print("※ 맥북 결과: 정확도만 참고. 속도·메모리는 3050·5060에서 다시 잰다")

    load_start = time.perf_counter()
    processor, model = load_model(args.model, device, args.quant)
    print(f"모델 불러오기 {time.perf_counter() - load_start:.1f}초")

    rows = []
    for i, label in enumerate(labels, start=1):
        image = load_image(label["파일"], args.prompt)
        prompt, schedule, monitor_hint = PROMPTS[args.prompt], "", ""
        if hints:
            at = datetime.fromisoformat(f"{label['날짜']} {label['시각']}")
            schedule = "수업 시간" if timetable.in_class(at) else "수업 없음"
            monitor_hint = monitor_of[f"{label['날짜']} {label['시각']}"]
            prompt = prompt.format(
                schedule="a class is scheduled now" if schedule == "수업 시간" else "no class is scheduled now",
                monitor=MONITOR_HINT[monitor_hint])
        start = time.perf_counter()
        text = ask(processor, model, image, prompt)
        seconds = time.perf_counter() - start
        state, people, monitor = parse_answer(text, args.prompt)
        rows.append({"날짜": label.get("날짜", ""), "시간표": schedule, "모니터힌트": monitor_hint, "시각": label["시각"], "정답": label["상태"], "예측": state, "모니터": monitor, "모델인원": people,
                     "정답인원": label.get("인원", ""), "원문": text, "초": round(seconds, 2), "파일": label["파일"]})
        mark = "" if state == label["상태"] or label["상태"] == "모름" else "  ✗"
        seen = f" (모니터 {monitor})" if monitor else ""
        print(f"[{i}/{len(labels)}] {label['시각']} 정답 {label['상태']:<5} 예측 {state or 'JSON 실패':<5}{seen} {seconds:.1f}초{mark}")

    report(rows)
    if device == "cuda":
        print(f"최대 GPU 메모리: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    precision = args.quant if args.quant != "none" else "bf16"
    days = sorted({r["날짜"] for r in rows if r["날짜"]})
    span = f"_{days[0]}_{days[-1]}" if len(days) > 1 else ""   # 여러 날이면 이름에 기간을 붙여 12-01만 잰 예전 결과와 섞이지 않게
    out = OUT_DIR / f"{args.model.replace('/', '_')}_{precision}_{device}_{args.prompt}{span}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()