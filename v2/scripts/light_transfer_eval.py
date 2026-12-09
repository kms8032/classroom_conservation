"""
10월에 정한 조명 기준값이 12월 새 데이터에서도 맞는지 재는 스크립트 (feat/light 재검증).

규칙 (브랜치 프롬프트): 기준값은 이전 데이터(10월)로만 정한다. 12월 데이터는 순수 시험용이라 기준값을 맞추지 않는다.
그래서 지표마다 "10월 정답으로 기준값 정하기 → 12월 정답으로 채점"만 한다.

하는 일
  1. 10월: experiments/results/light/pixel_301.csv(10월 폴더 cam4 = CCTV 4)와 10월 정답지로 지표별 기준값을 정한다.
     정하는 방식은 experiments/evaluate_light.py의 fit_threshold와 같다 (전체 130장 기준 → bright_pct는 13.4가 다시 나와야 한다)
  2. 12월: 사람이 검토한 CSV(check_light.py → light_review_pack.py)의 사진에서 지표를 다시 재고
     "적외선이면 꺼짐, 아니면 지표 ≥ 기준값이면 켜짐" 규칙으로 채점한다.
  3. 구간별 정확도, 연속 판정 전/후, 의심 정답을 뺀 경우를 함께 낸다. 주야간 전환 지연도 추정한다.

구간 정의 (한 장은 한 구간에만 들어간다. 위에서부터 먼저 맞는 것):
  야간 적외선     적외선(흑백) 사진
  적외선 전환 ±30분  컬러 사진 중, 같은 날 컬러↔적외선이 바뀐 시각에서 30분 안
  해 질 무렵      컬러 사진 중 16:00~18:59 (12월 일몰이 17시 무렵이라 그 앞뒤. 정확한 일몰 시각은 쓰지 않음)
  저녁 컬러      컬러 사진 중 19:00 이후 (불을 켜고 남아 있는 시간)
  주간 컬러      나머지 컬러 사진

실행 (v2 폴더에서):
    uv run python -m scripts.light_transfer_eval data/light/light_301_2026-11-30_2026-12-04_검토.csv
    uv run python -m scripts.light_transfer_eval <검토.csv> --suspect "2026-11-30 18:50" "2026-11-30 16:20"
    uv run python -m scripts.light_transfer_eval <검토.csv> --camera "CCTV 1"   # 예비 카메라
    uv run python -m scripts.light_transfer_eval <검토.csv> --test-from 2026-12-03                 # 같은 시험 구간, 10월 기준값
    uv run python -m scripts.light_transfer_eval <검토.csv> --test-from 2026-12-03 --fit-with-dec  # 12월 앞부분까지 넣은 기준값

--test-from / --fit-with-dec (임시 시험, 2026-12-07): 12-05 이후 새 날짜가 없어서, 12월을 날짜로 나눈다.
--test-from 이전 날짜는 채점하지 않고, --fit-with-dec를 주면 그 날짜들의 컬러 사진을 10월과 합쳐 기준값을 정한다.
시험 날짜(12-03~)는 이미 한 번 결과를 본 날짜라 완전히 공정한 숫자는 아니다 → 결과는 "임시"로만 보고한다.

--leave-one-day-out (최종 지표 결정, 2026-12-09): 12-05 이후 수집이 영구히 끊겨 새 날짜로 시험할 수 없다.
그래서 10월과 12월 날짜 전부(12일)를 모아, 하루를 빼고 나머지 날의 컬러 사진으로 기준값을 정한 뒤 뺀 날을
채점하는 것을 모든 날짜에 반복한다. 마지막에 전체 컬러 사진으로 정한 "운영용 기준값"도 낸다.
    uv run python -m scripts.light_transfer_eval <검토.csv> --leave-one-day-out --suspect "2026-11-30 21:10" "2026-11-30 21:20" "2026-11-30 21:30"
    (--suspect에 부스·벽 조명만 켜진 3장을 주면 "뺀 경우"도 함께 낸다)

--camera: 검토 CSV는 판정용 카메라(CCTV 4)로 만든 것이지만, 조명은 강의실 전체 상태라 같은 시각의
정답을 다른 카메라에도 쓸 수 있다. 다른 카메라를 고르면 그 카메라의 같은 시각 사진(±SAME_SHOT_SEC)을
찾아 지표와 적외선 여부를 직접 잰다 (적외선 전환은 카메라마다 따로 일어나기 때문).
"""

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
from openpyxl import load_workbook


from frames.camera_mapping import CameraMapping
from frames.snapshot_source import parse_capture_time
from light import LightReading, LightStatus, LightTracker, measure
from light.measure import METRICS

REPO = Path(__file__).resolve().parents[2]
OCT_PIXEL = REPO / "experiments" / "results" / "light" / "pixel_301.csv"
OCT_TRUTH = REPO / "experiments" / "labels" / "정답지_301.xlsx"
OCT_DAY = date(2026, 10, 13)  # 10월 폴더 번호를 매핑에서 찾을 때 쓰는 날짜 (10월 정답지 첫날)
SAME_SHOT_SEC = 120          # 다른 카메라에서 "같은 시각" 사진으로 볼 차이 (SnapshotSource tolerance 기본값과 같게)
TRANSITION_MIN = 30          # 전환 앞뒤 몇 분을 "전환 구간"으로 볼지
DUSK_HOURS = range(16, 19)   # 해 질 무렵
EVENING_FROM = 19            # 저녁 컬러 시작 시
CONFIRM_COUNT = 2            # 연속 판정 횟수 (config/classroom_301.json의 confirm_count와 같게)
SEGMENTS = ["주간 컬러", "해 질 무렵", "적외선 전환 ±30분", "저녁 컬러", "야간 적외선"]


# ---------- 10월: 기준값 정하기 ----------

def folder_of(mapping: CameraMapping, camera: str, day: date) -> str:
    """그날 camera(논리 ID)가 저장된 폴더 이름. 번호가 바뀐 301호 때문에 폴더 이름을 코드에 적지 않는다."""
    for folder, camera_id in mapping.folders_on("301", day).items():
        if camera_id == camera:
            return folder
    raise SystemExit(f"{day}에 {camera} 폴더가 매핑에 없습니다 (config/cameras.json)")


def nearest_photo(day_dir: Path, at: datetime) -> Path | None:
    """day_dir에서 at과 SAME_SHOT_SEC 안에 있는 가장 가까운 사진. 없으면 None (빈 칸을 다른 시각으로 채우지 않는다)."""
    best = None
    for photo in day_dir.glob("*.jpg"):
        if photo.name.startswith("._"):
            continue
        shot = parse_capture_time(day_dir.name, photo.stem)
        if shot is None:
            continue
        gap = abs((shot - at).total_seconds())
        if gap <= SAME_SHOT_SEC and (best is None or gap < best[0]):
            best = (gap, photo)
    return best[1] if best else None


def read_october(oct_folder: str) -> list[dict]:
    """10월 정답지 + 픽셀 지표 → [{key, label, gray, metrics}]. 정답 '모름'·빈칸은 뺀다."""
    ws = load_workbook(OCT_TRUTH, data_only=True)["정답"]
    head = [c.value for c in ws[1]]
    i_d, i_t, i_v = head.index("날짜"), head.index("시각"), head.index("조명")
    truth, skipped = {}, defaultdict(int)
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not (row[i_d] and row[i_t]):
            continue
        value = str(row[i_v]).strip() if row[i_v] else ""
        if value in ("켜짐", "꺼짐"):
            truth[(str(row[i_d])[:10], str(row[i_t])[:5])] = value
        else:
            skipped[value or "빈칸"] += 1   # 분모에서 뺀 이유를 따로 보고하기 위해 센다

    samples = []
    with open(OCT_PIXEL, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (r["date"], r["time"])
            if r["cam"] == oct_folder and key in truth:
                samples.append({"key": key, "label": truth[key], "gray": r["grayscale"] == "1",
                                "metrics": {m: float(r[m]) for m in METRICS}})
    print(f"10월 정답지: 채점 가능 {len(truth)}개, 뺀 것 {dict(skipped)} · 그중 {oct_folder} 사진이 있는 것 {len(samples)}장")
    return samples


def fit_threshold(pairs: list[tuple[float, str]]) -> tuple[float, int]:
    """[(값, 정답)] → (기준값, 방향). experiments/evaluate_light.py와 같은 방식이어야 13.4가 재현된다.
    방향 +1: 값 ≥ 기준값이면 켜짐, -1: 값 < 기준값이면 켜짐."""
    values = sorted({v for v, _ in pairs})
    candidates = [(a + b) / 2 for a, b in zip(values, values[1:])] or values
    best = (-1, None, 1)
    for t in candidates:
        for d in (1, -1):
            hit = sum((("켜짐" if (v - t) * d >= 0 else "꺼짐") == g) for v, g in pairs)
            if hit > best[0]:
                best = (hit, t, d)
    return best[1], best[2]


# ---------- 12월: 다시 재고 채점하기 ----------

def read_december(path: Path, suspects: set[str], camera: str, mapping: CameraMapping) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["정답"] in ("켜짐", "꺼짐")]
    samples, no_photo = [], 0
    for r in rows:
        at = datetime.strptime(f'{r["날짜"]} {r["시각"]}', "%Y-%m-%d %H:%M:%S")
        if r["카메라"] == camera:
            gray = r["적외선"] == "예"
            metrics = None
            if not gray:   # 적외선은 규칙상 꺼짐이라 지표가 필요 없다 (사진 읽는 시간 절약)
                image = cv2.imread(r["파일"])
                metrics = measure(image).__dict__ if image is not None else None
        else:
            # 다른 카메라: 검토 CSV 사진 경로 <root>/<room>/<폴더>/<날짜>/<시각>.jpg 에서 폴더만 바꿔 찾는다
            room_dir = Path(r["파일"]).parents[2]
            day_dir = room_dir / folder_of(mapping, camera, at.date()) / r["날짜"]
            photo = nearest_photo(day_dir, at) if day_dir.is_dir() else None
            image = cv2.imread(str(photo)) if photo else None
            if image is None:
                no_photo += 1   # 분모에서 빠진 수를 따로 보고하기 위해 센다
                continue
            m = measure(image)
            gray, metrics = m.is_infrared, m.__dict__
        samples.append({"at": at, "label": r["정답"], "gray": gray, "metrics": metrics,
                        "suspect": at.strftime("%Y-%m-%d %H:%M") in suspects})
    if no_photo:
        print(f"12월: {camera}의 같은 시각(±{SAME_SHOT_SEC}초) 사진이 없어 뺀 것 {no_photo}장")
    samples.sort(key=lambda s: s["at"])
    assign_segments(samples)
    return samples


def assign_segments(samples: list[dict]) -> None:
    """구간을 붙인다. 전환 시각은 '같은 날 바로 앞 사진과 적외선 여부가 다른 사진'의 시각."""
    switches = defaultdict(list)
    for prev, cur in zip(samples, samples[1:]):
        if prev["at"].date() == cur["at"].date() and prev["gray"] != cur["gray"]:
            switches[cur["at"].date()].append(cur["at"])
    window = timedelta(minutes=TRANSITION_MIN)
    for s in samples:
        if s["gray"]:
            s["segment"] = "야간 적외선"
        elif any(abs(s["at"] - t) <= window for t in switches[s["at"].date()]):
            s["segment"] = "적외선 전환 ±30분"
        elif s["at"].hour in DUSK_HOURS:
            s["segment"] = "해 질 무렵"
        elif s["at"].hour >= EVENING_FROM:
            s["segment"] = "저녁 컬러"
        else:
            s["segment"] = "주간 컬러"


def predict(sample: dict, metric: str, threshold: float, direction: int) -> str:
    if sample["gray"]:
        return "꺼짐"   # 확정 설계: 적외선이면 꺼짐
    value = sample["metrics"][metric]
    return "켜짐" if (value - threshold) * direction >= 0 else "꺼짐"


def tracked(samples: list[dict], preds: list[str]) -> list[str | None]:
    """연속 판정 후 확정 상태. 운영 코드(LightTracker)를 그대로 써서 같은 규칙으로 채점한다.
    날짜가 바뀌어도 이어서 센다 (10분 간격 스냅샷이 밤새 이어지므로)."""
    tracker = LightTracker("301", CONFIRM_COUNT)
    out = []
    for s, p in zip(samples, preds):
        tracker.update(LightReading(room="301", captured_at=s["at"], status=LightStatus(p)))
        out.append(None if tracker.status is LightStatus.UNKNOWN else tracker.status.value)
    return out


def score(samples: list[dict], preds: list) -> str:
    pairs = [(s, p) for s, p in zip(samples, preds) if p is not None]
    if not pairs:
        return "      -"
    hit = sum(s["label"] == p for s, p in pairs)
    return f"{hit / len(pairs) * 100:5.1f}% ({hit}/{len(pairs)})"


# ---------- 10월+12월 하루 빼고 검증 ----------

def october_as_samples(october: list[dict]) -> list[dict]:
    """10월 표본을 12월 표본과 같은 모양({at, label, gray, metrics, suspect})으로 맞춘다.
    날짜별로 빼고 넣으려면 시각(at)이 필요하다."""
    return [{"at": datetime.strptime(f"{d} {t}", "%Y-%m-%d %H:%M"), "label": s["label"], "gray": s["gray"],
             "metrics": s["metrics"], "suspect": False}
            for s in october for d, t in [s["key"]]]


def leave_one_day_out(samples: list[dict], metric: str) -> tuple[list[str], list[tuple[float, int]]]:
    """하루씩 빼고 기준값을 정해 뺀 날을 채점한다. → (표본 순서대로의 예측, 날짜별 (기준값, 방향))
    기준값은 컬러 사진으로만 정한다: 적외선 사진은 규칙(적외선=꺼짐)으로 판정되어 지표가 쓰이지 않고,
    12월 CCTV 4 적외선 사진은 지표를 재지 않아서 값도 없다."""
    days = sorted({s["at"].date() for s in samples})
    preds: list[str | None] = [None] * len(samples)
    fitted = []
    for day in days:
        train = [(s["metrics"][metric], s["label"]) for s in samples
                 if s["at"].date() != day and not s["gray"]]
        t, d = fit_threshold(train)
        fitted.append((t, d))
        for i, s in enumerate(samples):
            if s["at"].date() == day:
                preds[i] = predict(s, metric, t, d)
    return preds, fitted


def report_loo(samples: list[dict], camera: str, has_suspect: bool) -> None:
    days = sorted({s["at"].date() for s in samples})
    n_oct = sum(s["at"].month == 10 for s in samples)
    print(f"\n== 10월+12월 하루 빼고 검증 ({camera}, {len(days)}일, {len(samples)}장 = 10월 {n_oct} + 12월 {len(samples) - n_oct}) ==")
    print("기준값은 매번 '뺀 날을 제외한 날의 컬러 사진'으로 정한다. 정확도는 사진 한 장씩(연속 판정 없음).")

    def part(name, keep, preds):
        idx = [i for i, s in enumerate(samples) if keep(s)]
        return f"    {name:<16} {score([samples[i] for i in idx], [preds[i] for i in idx])}"

    groups = [
        ("전체", lambda s: True),
        ("컬러만", lambda s: not s["gray"]),
        ("꺼짐인데 컬러", lambda s: not s["gray"] and s["label"] == "꺼짐"),
        ("  그중 17시 이후", lambda s: not s["gray"] and s["label"] == "꺼짐" and s["at"].hour >= 17),
        ("10월", lambda s: s["at"].month == 10),
        ("12월", lambda s: s["at"].month != 10),
    ]
    for metric in METRICS:
        preds, fitted = leave_one_day_out(samples, metric)
        thresholds = [t for t, _ in fitted]
        signs = {">=" if d > 0 else "<=" for _, d in fitted}
        # 운영용: 날짜를 빼지 않고 전체 컬러 사진으로 정한 값 (이 값의 정확도는 위 하루 빼고 숫자로 추정한다)
        final_t, final_d = fit_threshold([(s["metrics"][metric], s["label"]) for s in samples if not s["gray"]])
        print(f"\n[{metric}] 날짜별 기준값 {min(thresholds):.2f}~{max(thresholds):.2f}, 방향 {'/'.join(sorted(signs))}"
              f" · 운영용(전체 컬러) {'>=' if final_d > 0 else '<='} {final_t:.2f}")
        for name, keep in groups:
            print(part(name, keep, preds))
        if has_suspect:
            print("  의심 정답(--suspect) 뺌")
            for name, keep in groups:
                print(part(name, lambda s, k=keep: k(s) and not s["suspect"], preds))
        wrong = [s for s, p in zip(samples, preds) if p != s["label"]]
        print("  틀린 것: " + ", ".join(f"{s['at']:%m-%d %H:%M}({s['label']}→{'꺼짐' if s['label'] == '켜짐' else '켜짐'})"
                                       for s in wrong[:12]) + (" ..." if len(wrong) > 12 else ""))


# ---------- 주야간 전환 지연 ----------

def transition_delays(samples: list[dict]) -> None:
    """저녁에 '정답이 켜짐 → 꺼짐'으로 바뀐 뒤, 사진이 적외선으로 바뀌기까지 걸린 시간의 범위.
    10분 간격이라 정확한 시각은 모른다: 꺼진 시각은 (마지막 켜짐, 첫 꺼짐] 사이, 적외선 전환은 (마지막 컬러, 첫 적외선] 사이.
    그래서 지연은 '최소 ~ 최대' 범위로만 낸다."""
    print("\n== 주야간 전환 지연 (정답 꺼짐 → 적외선, 10분 간격이라 범위로만) ==")
    by_day = defaultdict(list)
    for s in samples:
        by_day[s["at"].date()].append(s)
    for day, rows in sorted(by_day.items()):
        found = False
        for i in range(1, len(rows)):
            prev, cur = rows[i - 1], rows[i]
            if not (prev["label"] == "켜짐" and cur["label"] == "꺼짐"):
                continue
            # 꺼진 뒤 처음 적외선이 된 사진 (중간에 다시 켜지면 그 꺼짐은 건너뛴다)
            first_ir, last_color = None, None
            for j in range(i, len(rows)):
                if rows[j]["label"] == "켜짐":
                    break
                if rows[j]["gray"]:
                    first_ir, last_color = rows[j], rows[j - 1]
                    break
            if first_ir is None:
                continue
            found = True
            lo = max(last_color["at"] - cur["at"], timedelta(0))   # 가장 늦게 꺼지고 가장 일찍 바뀐 경우
            hi = first_ir["at"] - prev["at"]                       # 가장 일찍 꺼지고 가장 늦게 바뀐 경우
            print(f"  {day}  꺼짐 ({prev['at']:%H:%M}, {cur['at']:%H:%M}]  적외선 ({last_color['at']:%H:%M}, {first_ir['at']:%H:%M}]"
                  f"  → 지연 {int(lo.total_seconds() // 60)}~{int(hi.total_seconds() // 60)}분")
        if not found:
            print(f"  {day}  (켜짐→꺼짐 뒤 적외선 전환 없음)")


def main() -> None:
    parser = argparse.ArgumentParser(description="10월 기준값을 12월 정답으로 채점")
    parser.add_argument("csv", help="검토한 CSV (light_review_pack에서 내려받은 것)")
    parser.add_argument("--suspect", nargs="*", default=[], help='정답이 의심스러운 시각 "YYYY-MM-DD HH:MM" (빼고도 채점)')
    parser.add_argument("--camera", default="CCTV 4", help='채점할 카메라 논리 ID (기본 판정용 "CCTV 4", 예비 "CCTV 1")')
    parser.add_argument("--test-from", type=date.fromisoformat, help="이 날짜부터만 채점 (YYYY-MM-DD)")
    parser.add_argument("--fit-with-dec", action="store_true",
                        help="--test-from 이전 12월 컬러 사진을 10월과 합쳐 기준값을 정한다")
    parser.add_argument("--leave-one-day-out", action="store_true",
                        help="10월+12월 날짜 전부로 하루 빼고 검증 (최종 지표 결정용)")
    args = parser.parse_args()
    if args.leave_one_day_out and args.test_from:
        parser.error("--leave-one-day-out은 날짜를 모두 쓰므로 --test-from과 함께 쓸 수 없습니다")
    if args.fit_with_dec and not args.test_from:
        parser.error("--fit-with-dec는 --test-from과 함께 써야 합니다 (기준값을 정한 날짜로 채점하지 않기 위해)")

    mapping = CameraMapping.from_file()
    october = read_october(folder_of(mapping, args.camera, OCT_DAY))

    # 구간(segment)은 앞뒤 사진으로 전환 시각을 찾으므로, 날짜로 나누기 전에 전체로 붙인다
    december = read_december(Path(args.csv), set(args.suspect), args.camera, mapping)
    if any(not s["gray"] and s["metrics"] is None for s in december):
        raise SystemExit("12월 사진을 못 읽은 것이 있습니다 (외장 SSD 연결 확인)")
    if args.leave_one_day_out:
        report_loo(october_as_samples(october) + december, args.camera, bool(args.suspect))
        return
    fit_pool, basis = october, f"10월 {args.camera} {len(october)}장"
    if args.test_from:
        before = [s for s in december if s["at"].date() < args.test_from]
        december = [s for s in december if s["at"].date() >= args.test_from]
        print(f"날짜 분할: 채점 {args.test_from} 이후 {len(december)}장 · 그 이전 {len(before)}장은 채점하지 않음")
        if args.fit_with_dec:
            # 적외선 사진은 규칙(적외선=꺼짐)으로 정해져 지표값이 판정에 쓰이지 않고,
            # CCTV 4 행은 적외선 사진의 지표를 재지 않았으므로 컬러 사진만 더한다
            added = [s for s in before if not s["gray"]]
            fit_pool = october + added
            basis += f" + 12월 {before[0]['at']:%m-%d}~{before[-1]['at']:%m-%d} 컬러 {len(added)}장"
    rules = {}
    for metric in METRICS:
        rules[metric] = fit_threshold([(s["metrics"][metric], s["label"]) for s in fit_pool])
    n_seg = {seg: sum(s["segment"] == seg for s in december) for seg in SEGMENTS}
    print(f"12월: 채점 {len(december)}장 · " + ", ".join(f"{k} {v}" for k, v in n_seg.items()))

    clean = [s for s in december if not s["suspect"]]
    print(f"\n== 지표별 (기준값: {basis}) ==")
    for metric, (t, d) in rules.items():
        preds = [predict(s, metric, t, d) for s in december]
        sign = ">=" if d > 0 else "<="  # predict의 (값-기준값)*방향 >= 0 과 같은 뜻
        print(f"\n[{metric} {sign} {t:.2f} 이면 켜짐]")
        print(f"  전체 (raw)        {score(december, preds)}")
        print(f"  전체 (연속 {CONFIRM_COUNT}회 후) {score(december, tracked(december, preds))}")
        color = [(s, p) for s, p in zip(december, preds) if not s["gray"]]
        print(f"  컬러만            {score([s for s, _ in color], [p for _, p in color])}")
        if args.suspect:
            cp = [predict(s, metric, t, d) for s in clean]
            print(f"  의심 정답 {len(december) - len(clean)}장 뺌  {score(clean, cp)}")
        for seg in SEGMENTS:
            part = [(s, p) for s, p in zip(december, preds) if s["segment"] == seg]
            print(f"    {seg:<12} {score([s for s, _ in part], [p for _, p in part])}")

    transition_delays(december)


if __name__ == "__main__":
    main()
