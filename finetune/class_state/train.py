"""
기능 7 QLoRA 학습 (Qwen3.5-2B, RTX 3050 8GB 기준).

왜 TRL을 쓰지 않고 루프를 직접 짰나
- 학습 때의 질문 모양이 평가(evaluate.py → check_vlm_state.ask)와 **토큰 하나까지 같아야** 잰 숫자가 의미 있다.
  여기서는 평가와 똑같이 apply_chat_template(add_generation_prompt=True, enable_thinking=False)로 질문을 만들고,
  그 뒤에 정답 JSON + <|im_end|>만 붙인다. 손실(loss)은 정답 부분에서만 계산한다 (질문을 외우는 데 힘을 쓰지 않게).
- 루프가 짧아 한 줄씩 설명할 수 있고, 라이브러리 버전이 바뀌어도 덜 흔들린다.

설정과 이유
- 4bit(nf4) 모델 위에 LoRA (QLoRA): 8GB에서 2B를 학습하려면 본체를 4bit로 얼려야 한다
- LoRA 붙이는 곳: 언어 모델 층 전부 (전체 어텐션 q/k/v/o, 선형 어텐션 in_proj_qkv/in_proj_z/out_proj, MLP gate/up/down).
  비전 인코더는 얼린다 — 사진을 보는 법보다 "사진에서 본 것과 힌트를 어떻게 합칠지"를 바꾸는 것이 목적이고, 데이터(433장)가 작다
- 배치 1 + 기울기 누적(grad_accum): 한 장씩 넣고 여러 장의 기울기를 모아 한 번에 갱신 (CLAUDE.md: 배치 1 전제)
- gradient checkpointing: 중간 계산을 저장하지 않고 다시 계산해 메모리를 줄인다 (대신 느려짐)
- 체크포인트 고르기: --eval-every 갱신마다 val(11-26, 46장)로 균형 정확도를 재고 가장 좋은 어댑터를 best/로 둔다.
  test로 고르지 않는다 (시험 데이터로 튜닝하지 않기 위해)

바꿔 볼 값: --lr (1e-4 → 5e-5 / 2e-4), --r (16 → 8 / 32), --epochs
- 첫 학습 r16_lr1e-4 (lr 1e-4, r 16, 2에폭): 학습 손실은 0에 가까워졌지만 val은 학습 전 80.1%보다 낮아짐(과적합) →
  두 번째는 약하게: --lr 5e-5 --epochs 1 --r 8 --alpha 16 --eval-every 25 (alpha/r = 2로 같게)

실행 (저장소 루트에서):
    uv run --group finetune python -m finetune.class_state.train --run r16_lr1e-4
    uv run --group finetune python -m finetune.class_state.train --run r8_lr5e-5_ep1 --lr 5e-5 --epochs 1 --r 8 --alpha 16 --eval-every 25
    uv run --group finetune python -m finetune.class_state.train --run r8_flip15 --data finetune/data/class_state_flip15 --lr 5e-5 --epochs 1 --r 8 --alpha 16 --eval-every 25
    uv run --group finetune python -m finetune.class_state.train --run smoke --limit 16 --eval-every 1 --val-limit 4   (빠른 확인)
결과 (커밋 안 함, 어댑터가 크다): finetune/runs/<run>/{best/, step_<n>/, log.json}
  best/ = 학습한 체크포인트(step ≥ 1) 중 val 균형 정확도가 가장 높은 것. 학습 전 점수는 log.json의 before_training
"""

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v2"))
from check_vlm_state import ask, load_model, parse_json  # noqa: E402

from .prompt import CODES, LONG_EDGE  # noqa: E402

DATA = ROOT / "finetune" / "data" / "class_state"
RUNS = ROOT / "finetune" / "runs"
# 언어 모델 층의 선형층만 (model.visual.* 는 제외). Qwen3.5는 선형 어텐션 18층 + 전체 어텐션 6층이 섞여 있어 둘 다 넣는다
TARGET = (r"model\.language_model\.layers\.\d+\."
          r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)")


def load_image(path: str) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((LONG_EDGE, LONG_EDGE))   # 평가와 같은 크기
    return image


def build_example(processor, record: dict, device) -> dict:
    """질문(평가와 같은 방법으로 만든 토큰) + 정답 토큰. labels는 정답 부분만 남기고 나머지는 -100(손실 계산 제외)."""
    prompt = record["messages"][0]["content"][1]["text"]
    answer = record["messages"][1]["content"][0]["text"]
    messages = [{"role": "user", "content": [{"type": "image", "image": load_image(record["image"])},
                                             {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", enable_thinking=False)
    answer_ids = processor.tokenizer(answer + "<|im_end|>", add_special_tokens=False, return_tensors="pt")["input_ids"]
    n_prompt = inputs["input_ids"].shape[1]
    inputs["input_ids"] = torch.cat([inputs["input_ids"], answer_ids], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(answer_ids)], dim=1)
    if "mm_token_type_ids" in inputs:   # 0 = 글자 토큰 (정답은 글자)
        inputs["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros_like(answer_ids)], dim=1)
    labels = inputs["input_ids"].clone()
    labels[:, :n_prompt] = -100
    inputs["labels"] = labels
    return {k: v.to(device) for k, v in inputs.items()}


@torch.no_grad()
def validate(processor, model, records: list[dict]) -> dict:
    """val 생성 정확도 (evaluate.py와 같은 추론). 균형 정확도로 체크포인트를 고른다."""
    model.eval()
    hits = {"수업": [0, 0], "자습": [0, 0]}
    parsed = 0
    for rec in records:
        text = ask(processor, model, load_image(rec["image"]), rec["messages"][0]["content"][1]["text"])
        data = parse_json(text)
        pred = CODES.get(str(data.get("state", "")).upper()) if data else None
        parsed += pred is not None
        hits[rec["label"]][0] += pred == rec["label"]
        hits[rec["label"]][1] += 1
    model.train()
    recalls = [h / n for h, n in hits.values() if n]
    return {"balanced": sum(recalls) / len(recalls), "수업": f"{hits['수업'][0]}/{hits['수업'][1]}",
            "자습": f"{hits['자습'][0]}/{hits['자습'][1]}", "json": f"{parsed}/{len(records)}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="기능 7 QLoRA 학습")
    parser.add_argument("--run", required=True, help="결과 폴더 이름 (finetune/runs/<run>)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=50, help="이 갱신 횟수마다 val로 재고 저장")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="train 앞에서 이 쌍만 (빠른 확인)")
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--data", type=Path, default=DATA,
                        help="train/val jsonl 폴더 (기본 finetune/data/class_state). 네 번째 학습: finetune/data/class_state_flip15")
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training   # finetune 그룹 패키지

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = [json.loads(line) for line in open(args.data / "train.jsonl", encoding="utf-8")]
    val = [json.loads(line) for line in open(args.data / "val.jsonl", encoding="utf-8")]
    if args.limit:
        train = random.sample(train, args.limit)
    if args.val_limit:
        val = val[: args.val_limit]

    processor, model = load_model(args.model, "cuda", "4bit")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=TARGET, task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"학습하는 매개변수 {trainable / 1e6:.1f}M / 전체 {total / 1e6:.0f}M ({trainable / total:.2%})")

    steps_total = math.ceil(len(train) * args.epochs / args.grad_accum)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(steps_total * 0.05))
    # 처음 5%는 학습률을 0에서 천천히 올리고(warmup, 초반 큰 갱신으로 망가지는 것 방지), 그 뒤 코사인으로 0까지 내린다
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps_total - warmup))))

    out = RUNS / args.run
    out.mkdir(parents=True, exist_ok=True)
    lock_commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "uv.lock"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    log = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},   # Path는 JSON에 못 넣는다
           "uv_lock_commit": lock_commit, "train_pairs": len(train), "val_photos": len(val),
           "trainable_params": trainable, "steps_total": steps_total, "loss": [], "val": []}
    best = -1.0
    print(f"train {len(train)}쌍 · val {len(val)}장 · 갱신 {steps_total}번 (배치 1 × 누적 {args.grad_accum})")

    def checkpoint(step: int) -> None:
        nonlocal best
        result = validate(processor, model, val)
        result["step"] = step
        log["val"].append(result)
        print(f"\n  [val step {step}] 균형 {result['balanced']:.1%} 수업 {result['수업']} 자습 {result['자습']} JSON {result['json']}")
        if step > 0:
            # 갱신마다 어댑터를 남긴다. 첫 학습(r16_lr1e-4)은 best만 저장했는데 best가 학습 전(step 0)이라
            # 학습한 어댑터가 하나도 남지 않았다 (branch_notes 2026-12-16)
            model.save_pretrained(out / f"step_{step}")
        # step 0(학습 전, LoRA가 0인 상태)은 비교 기준으로 기록만 하고 best 후보에서 뺀다 — best는 늘 학습한 어댑터
        if step > 0 and result["balanced"] > best:   # 같으면 먼저 나온(덜 학습한) 쪽을 둔다
            best = result["balanced"]
            model.save_pretrained(out / "best")
            log["best"] = result
        if step == 0:
            log["before_training"] = result
        (out / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    model.train()
    checkpoint(0)   # 학습 전 (범용 모델 + LoRA 0) val 점수: 비교 기준
    step, seen, running, start = 0, 0, 0.0, time.perf_counter()
    order = []
    while step < steps_total:
        if not order:
            order = random.sample(range(len(train)), len(train))   # 에폭마다 섞는다 (같은 사진의 4쌍이 붙어 나오지 않게)
        batch = build_example(processor, train[order.pop()], model.device)
        loss = model(**batch).loss / args.grad_accum
        loss.backward()
        running += loss.item()
        seen += 1
        if seen % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            log["loss"].append({"step": step, "loss": round(running, 4), "lr": scheduler.get_last_lr()[0]})
            elapsed = time.perf_counter() - start
            print(f"\rstep {step}/{steps_total} loss {running:.4f} · {elapsed / 60:.1f}분 · "
                  f"GPU {torch.cuda.max_memory_allocated() / 1024**3:.2f}GB", end="", flush=True)
            running = 0.0
            if step % args.eval_every == 0 or step == steps_total:
                checkpoint(step)
    log["minutes"] = round((time.perf_counter() - start) / 60, 1)
    log["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    (out / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n끝: {log['minutes']}분, 최대 GPU {log['max_gpu_gb']}GB, 학습 전 val 균형 {log['before_training']['balanced']:.1%}, "
          f"best val 균형 {best:.1%} (step {log['best']['step']}) → {out / 'best'}")


if __name__ == "__main__":
    main()
