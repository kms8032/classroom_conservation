"""
중앙 모니터 상태(기능 6, 목표 정확도 95%) 픽셀 규칙 채점 — 하루 빼고 검증.

두 가지를 따로 잰다 (브랜치 프롬프트 4번):
  A. 켜짐/꺼짐        : OFF vs (DESKTOP + CONTENT). 화면 4대 중 하나라도 켜짐 쪽이면 켜짐 → 사진 값 = 4대 중 최댓값(above) / 최솟값(below)
  B. 바탕화면/수업 자료 : 정답이 켜짐인 사진만. 4대 중 하나라도 자료 쪽이면 자료 (screen_judge와 같은 계산)
  + 세 클래스 전체    : A·B에서 고른 규칙을 이어 붙인 정확도 (screen_judge와 같은 순서)

규칙 = 지표 하나 + 기준값 + 방향. 지표 7개 × 방향 2개를 모두 잰다.

하루 빼고 검증 (light_transfer_eval과 같은 방식)
- 날짜 하나를 빼고 나머지 날짜에서 정확도가 가장 높은 기준값을 정한 뒤, 뺀 날짜를 채점한다. 모든 날짜에 반복해 합친다.
- 기준값을 시험 날짜를 보고 정하지 않으므로 "새 날짜에서의 정확도"를 추정한다.
- 한계: 7×2개 지표·방향 중 하나를 "고르는" 일은 이 결과를 보고 하므로, 고른 지표의 숫자는 조금 낙관적이다.
- 운영용 기준값은 전체 날짜로 다시 정한다 (--write-config로 config/screens_<room>.json에 적는다).

보고 (분모 함께): 클래스별 사례 수, 주간(07~18시)/야간, 컬러/적외선, 틀린 사진 목록 CSV.

정답 CSV (여러 개 가능, 뒤에 준 파일이 우선):
  - scripts/screen_label_pack.py 결과: 날짜,시각,모니터,메모,파일
  - 2026-12-07 모니터 정답 (monitor_301_2026-12-01.csv): 시각,모니터,메모,파일 → 날짜는 파일 경로에서 읽는다
  같은 사진에 다른 정답이 있으면 개수를 알리고 뒤 파일을 쓴다 (라벨 일관성 확인용).

실행 (v2 폴더에서):
    uv run python -m scripts.screen_rule_eval data/labels/monitor_301_2026-12-01.csv data/labels/screen_301_2026-10-22_2026-12-04.csv
결과:
    data/screen/rule_eval_<room>.csv     지표·방향별 하루 빼고 검증 정확도
    data/screen/wrong_<room>.csv         고른 규칙으로 틀린 사진 (하루 빼고 검증 기준)
    data/screen/features_<room>.pkl      특징 캐시 (커밋 안 함)
"""

import argparse
import csv
import json
import pickle
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from light.measure import measure as measure_light
from screen.features import METRICS, SCALE, measure_screens
from screen.screen_config import CONFIG_DIR, load_screen_config

V2 = Path(__file__).resolve().parent.parent
OUT_DIR = V2 / "data" / "screen"
DAY_HOURS = range(7, 19)            # 07:00~18:59 = 주간
CLASSES = ("OFF", "DESKTOP", "CONTENT")
DATE_IN_PATH = re.compile(r"(\d{4}-\d{2}-\d{2})")


@dataclass
class Sample:
    file: str
    date: str
    time: str
    label: str
    memo: str
    infrared: bool
    features: dict   # 화면 이름 → {지표: 값}

    @property
    def is_day(self) -> bool:
        return int(self.time[:2]) in DAY_HOURS


def read_labels(paths: list[Path]) -> tuple[dict[str, dict], int]:
    """{파일 경로: {"date", "time", "label", "memo"}}, 서로 다른 정답 수. 모름·빈 칸은 뺀다."""
    labels, conflicts = {}, 0
    for path in paths:
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                code = (row.get("모니터") or "").strip().upper()
                if code not in CLASSES:
                    continue
                file = row["파일"]
                date = row.get("날짜") or DATE_IN_PATH.search(file).group(1)
                if file in labels and labels[file]["label"] != code:
                    conflicts += 1
                labels[file] = {"date": date, "time": row["시각"][:5], "label": code, "memo": row.get("메모") or ""}
    return labels, conflicts


def load_samples(room: str, labels: dict[str, dict]) -> list[Sample]:
    """특징은 캐시에 두고, 없는 사진만 새로 잰다. 캐시 키에 SCALE과 ROI를 넣어 설정이 바뀌면 다시 재게 한다."""
    config = load_screen_config(room)
    version = json.dumps({"scale": SCALE, "screens": config.screens}, sort_keys=True)
    cache_path = OUT_DIR / f"features_{room}.pkl"
    cache = pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}
    if cache.get("version") != version:
        cache = {"version": version, "items": {}}
    items = cache["items"]

    todo = [f for f in labels if f not in items]
    for i, file in enumerate(todo, 1):
        image = cv2.imread(file)
        if image is None:
            print(f"읽을 수 없음, 건너뜀: {file}")
            continue
        feats = measure_screens(image, config.screens)
        items[file] = {"infrared": measure_light(image).is_infrared,
                       "features": {n: asdict(f) for n, f in feats.items()}}
        if i % 100 == 0:
            print(f"특징 {i}/{len(todo)}")
    if todo:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(pickle.dumps(cache))

    return [Sample(file=f, **{k: v for k, v in lab.items()}, **items[f]) for f, lab in sorted(labels.items(), key=lambda kv: (kv[1]["date"], kv[1]["time"])) if f in items]


def photo_value(sample: Sample, metric: str, direction: str) -> float:
    """화면 4대 중 '해당 쪽에 가장 가까운' 값 → 하나라도 넘으면 사진이 해당."""
    values = [f[metric] for f in sample.features.values()]
    return max(values) if direction == "above" else min(values)


def matches(value: float, threshold: float, direction: str) -> bool:
    return value >= threshold if direction == "above" else value <= threshold   # ScreenRule.matches와 같음


def best_threshold(values: list[float], targets: list[bool], direction: str) -> float:
    """정확도가 가장 높은 기준값. 후보 = 이웃한 값의 가운데 (+ 양 끝). 같으면 가운데 쪽(여유가 큰 쪽)을 고른다."""
    uniq = sorted(set(values))
    candidates = [uniq[0] - 1] + [(a + b) / 2 for a, b in zip(uniq, uniq[1:])] + [uniq[-1] + 1]
    scored = [(sum(matches(v, c, direction) == t for v, t in zip(values, targets)), c) for c in candidates]
    best = max(s for s, _ in scored)
    ties = [c for s, c in scored if s == best]
    return ties[len(ties) // 2]


def leave_one_day_out(samples: list[Sample], target, metric: str, direction: str) -> list[bool]:
    """사진마다 '그 날짜를 빼고 정한 기준값'으로 맞혔는지."""
    by_day = defaultdict(list)
    for i, s in enumerate(samples):
        by_day[s.date].append(i)
    correct = [False] * len(samples)
    for day, idx in by_day.items():
        train = [s for s in samples if s.date != day]
        if not train or len({target(s) for s in train}) < 2:
            continue   # 학습 날짜에 한 클래스만 있으면 기준값을 정할 수 없다 → 틀림으로 둔다
        th = best_threshold([photo_value(s, metric, direction) for s in train], [target(s) for s in train], direction)
        for i in idx:
            correct[i] = matches(photo_value(samples[i], metric, direction), th, direction) == target(samples[i])
    return correct


def rate(hits: int, n: int) -> str:
    return f"{hits / n:.1%} ({hits}/{n})" if n else "-"


def split_report(samples: list[Sample], correct: list[bool]) -> dict[str, str]:
    """전체 / 클래스별 / 주간·야간 / 컬러·적외선."""
    parts = {"전체": lambda s: True}
    parts.update({c: (lambda s, c=c: s.label == c) for c in CLASSES})
    parts.update({"주간": lambda s: s.is_day, "야간": lambda s: not s.is_day,
                  "컬러": lambda s: not s.infrared, "적외선": lambda s: s.infrared})
    out = {}
    for name, keep in parts.items():
        hit = [c for s, c in zip(samples, correct) if keep(s)]
        out[name] = rate(sum(hit), len(hit))
    return out


def evaluate_task(name: str, samples: list[Sample], target) -> list[dict]:
    rows = []
    for metric in METRICS:
        for direction in ("above", "below"):
            correct = leave_one_day_out(samples, target, metric, direction)
            row = {"과제": name, "지표": metric, "방향": direction, "_hits": sum(correct), "_correct": correct}
            row.update(split_report(samples, correct))
            rows.append(row)
    rows.sort(key=lambda r: r["_hits"], reverse=True)
    return rows


def print_task(title: str, rows: list[dict], top: int = 5) -> None:
    print(f"\n[{title}] 하루 빼고 검증, 상위 {top}개 (목표 95%)")
    for r in rows[:top]:
        print("  " + " | ".join(f"{k} {v}" for k, v in r.items() if not k.startswith("_") and k != "과제"))


def main() -> None:
    parser = argparse.ArgumentParser(description="중앙 모니터 픽셀 규칙 하루 빼고 검증")
    parser.add_argument("labels", nargs="+", type=Path, help="정답 CSV (뒤 파일 우선)")
    parser.add_argument("--room", default="301")
    parser.add_argument("--write-config", action="store_true",
                        help="고른 지표로 전체 날짜에서 기준값을 다시 정해 config/screens_<room>.json의 rules에 적는다")
    args = parser.parse_args()

    labels, conflicts = read_labels(args.labels)
    samples = load_samples(args.room, labels)
    days = sorted({s.date for s in samples})
    print(f"정답 {len(samples)}장 · 날짜 {len(days)}일 ({days[0]}~{days[-1]}) · 클래스 {dict(Counter(s.label for s in samples))}"
          f" · 적외선 {sum(s.infrared for s in samples)}장 · 정답 충돌 {conflicts}건")

    # A. 켜짐/꺼짐
    rows_a = evaluate_task("켜짐/꺼짐", samples, lambda s: s.label != "OFF")
    print_task("A 켜짐/꺼짐", rows_a)

    # B. 켜진 사진 안에서 바탕화면/자료
    on_samples = [s for s in samples if s.label != "OFF"]
    rows_b = evaluate_task("바탕화면/자료", on_samples, lambda s: s.label == "CONTENT")
    print_task(f"B 바탕화면/자료 (켜짐 {len(on_samples)}장)", rows_b)

    # 세 클래스 전체: A 최고 규칙 → B 최고 규칙 (각각 하루 빼고 검증 결과를 이어 붙임)
    a, b = rows_a[0], rows_b[0]
    b_correct = dict(zip((s.file for s in on_samples), b["_correct"]))
    three = []
    for s, ok_a in zip(samples, a["_correct"]):
        # 꺼짐 사진: A가 맞으면 맞음. 켜짐 사진: A도 맞고 B도 맞아야 맞음
        three.append(ok_a if s.label == "OFF" else ok_a and b_correct[s.file])
    print(f"\n[세 클래스] A={a['지표']}/{a['방향']} → B={b['지표']}/{b['방향']}")
    print("  " + " | ".join(f"{k} {v}" for k, v in split_report(samples, three).items()))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"rule_eval_{args.room}.csv", "w", newline="", encoding="utf-8-sig") as f:
        fields = [k for k in rows_a[0] if not k.startswith("_")]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_a + rows_b)
    with open(OUT_DIR / f"wrong_{args.room}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["과제", "날짜", "시각", "정답", "적외선", "값", "메모", "파일"])
        for task, rows, part in (("켜짐/꺼짐", a, samples), ("바탕화면/자료", b, on_samples)):
            for s, ok in zip(part, rows["_correct"]):
                if not ok:
                    w.writerow([task, s.date, s.time, s.label, s.infrared,
                                photo_value(s, rows["지표"], rows["방향"]), s.memo, s.file])
    print(f"\n→ {OUT_DIR / f'rule_eval_{args.room}.csv'}, {OUT_DIR / f'wrong_{args.room}.csv'}")

    if args.write_config:
        path = CONFIG_DIR / f"screens_{args.room}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["rules"] = {}
        for key, rows, part, target in (("on", a, samples, lambda s: s.label != "OFF"),
                                        ("content", b, on_samples, lambda s: s.label == "CONTENT")):
            th = best_threshold([photo_value(s, rows["지표"], rows["방향"]) for s in part], [target(s) for s in part], rows["방향"])
            raw["rules"][key] = {"metric": rows["지표"], "threshold": round(th, 2), "on_when": rows["방향"],
                                 "_근거": f"하루 빼고 검증 {rows['전체']}, 정답 {len(part)}장 {days[0]}~{days[-1]}"}
        path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"기준값 적음 → {path}")


if __name__ == "__main__":
    main()
