"""
smoke_test_vlm.py
후보 VLM 2개가 강의실 사진 1장에 답하는지 확인하는 "설치 점검용" 스크립트.
정확도 측정용이 아니다. (측정 스크립트는 직접 작성)

사용법 (저장소 루트에서, uv 프로젝트 환경으로 실행):
    uv add transformers accelerate pillow
    uv run python smoke_test_vlm.py --image /path/to/cam5_sample.jpg
"""
import argparse
import json
import platform
import time

import torch
import transformers
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODELS = [
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3.5-2B",
]

# 설치 점검용 임시 프롬프트. 최종 프롬프트·JSON 형식은 체크리스트 20행에서 따로 정한다.
PROMPT = (
    "This is a wide-angle CCTV image of a university classroom. "
    "Is a class currently in session? "
    'Answer with one line of JSON only: {"class_in_session": "yes" | "no" | "unknown", "reason": "<one sentence>"}'
)


def pick_device():
    # 같은 코드를 맥북(MPS)과 3050(CUDA)에서 그대로 쓰기 위해 장치를 자동으로 고른다
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    # GPU는 비동기로 돌기 때문에, 시간을 재기 전에 작업이 끝날 때까지 기다려야 정확하다
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def memory_gb(device):
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**3
    if device == "mps":
        return torch.mps.current_allocated_memory() / 1024**3
    return float("nan")


def try_parse_json(text):
    # 모델이 ```json ... ``` 으로 감싸서 답하는 경우를 대비해 코드블록 표시를 벗긴다
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned), True
    except json.JSONDecodeError:
        return None, False


def run_once(model, processor, image_path, device):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "path": image_path},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    sync(device)
    start = time.perf_counter()
    # do_sample=False: 같은 사진이면 항상 같은 답 → 측정 결과를 재현할 수 있다
    output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    sync(device)
    elapsed = time.perf_counter() - start

    # 프롬프트 부분을 잘라내고 모델이 새로 만든 토큰만 글자로 바꾼다
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
    text = processor.decode(new_tokens, skip_special_tokens=True)
    return text, elapsed, inputs["input_ids"].shape[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    device = pick_device()
    # 3050(Ampere)은 bf16 지원. MPS에서 bf16 에러가 나면 torch.float16으로 바꿔 본다
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    # 실험 기록용 환경 정보 (나중에 비교표·보고서에 그대로 옮긴다)
    print(f"[env] {platform.platform()} | torch {torch.__version__} | "
          f"transformers {transformers.__version__} | device={device} | dtype={dtype}")

    for name in MODELS:
        print(f"\n===== {name} =====")
        processor = AutoProcessor.from_pretrained(name)
        model = AutoModelForMultimodalLM.from_pretrained(name, dtype=dtype).to(device)
        model.eval()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():
            # 1회차는 워밍업(초기화 비용 포함)이라 속도 기록에서 뺀다
            run_once(model, processor, args.image, device)
            text, elapsed, n_input_tokens = run_once(model, processor, args.image, device)

        parsed, ok = try_parse_json(text)
        print(f"answer      : {text}")
        print(f"json ok     : {ok} -> {parsed}")
        print(f"input tokens: {n_input_tokens}  (이미지 해상도가 클수록 늘어난다)")
        print(f"time (2nd)  : {elapsed:.2f}s")
        print(f"memory      : {memory_gb(device):.2f} GB")

        # 다음 모델을 올리기 전에 메모리 비우기 (8GB에서 두 모델을 동시에 올리지 않게)
        del model, processor
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
