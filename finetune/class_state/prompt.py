"""
기능 7 하이브리드 프롬프트 — 학습 데이터와 평가가 **같은 함수**로 질문을 만든다.

왜 한 곳에 두나
- 학습 때 본 질문과 평가 때 질문이 한 글자라도 다르면, 잰 정확도가 학습한 모델의 실력이 아니게 된다.

힌트 세 가지 (2026-12-10 사용자와 정함)
- 시간표 (schedule): 사진 밖 정보. 자주 틀린다 (취소·늦은 시작·연장). 학습 데이터에서는 같은 사진에 "수업 시간"과
  "수업 없음"을 둘 다 넣고 정답은 사진 기준으로 둔다 → 모델이 시간표를 따라 말하지 않고 사진을 보게 한다
- 교탁·복도 인원 (front): YOLO가 사진에서 센 사실. 바꿔 넣지 않는다 (거짓 사실을 가르치게 됨).
  None이면 힌트 줄을 뺀다 → YOLO가 놓쳤을 때도 사진을 직접 보게 한다
- 모니터 (monitor): 기능 6 규칙 결과. 실제 값만 넣는다

check_vlm_state.py v5(범용 모델 2단계 측정)와 같은 틀에 교탁·복도 줄을 더한 것이다.
"""

CODES = {"CLASS": "수업", "SELF_STUDY": "자습", "UNKNOWN": "모름"}
STATE_TO_CODE = {v: k for k, v in CODES.items()}
LONG_EDGE = 1280   # 광각 원본(3632x1632)을 이 길이로 줄여 넣는다 (v5 측정과 같게)

MONITOR_TEXT = {"OFF": "all turned off", "DESKTOP": "showing a computer desktop (not lecture material)",
                "CONTENT": "showing lecture material", "UNKNOWN": "unknown"}


def front_text(people: int) -> str:
    if people == 0:
        return "no one detected at the instructor's desk or in the center aisle"
    return f"{people} person(s) detected at the instructor's desk or in the center aisle"


def build_prompt(scheduled: bool, monitor: str, front: int | None) -> str:
    hints = [f"- Timetable: {'a class is scheduled now' if scheduled else 'no class is scheduled now'}",
             f"- Raised monitors (automatic detector): {MONITOR_TEXT[monitor]}"]
    if front is not None:
        hints.append(f"- People detector: {front_text(front)}")
    return f"""This is a photo from a wide-angle CCTV camera at the back of a university computer lab.
The instructor teaches from the front of the room. Monitors mounted above the students' heads mirror the instructor's screen.

Decide whether a lesson is being taught RIGHT NOW:
- CLASS: an instructor is teaching now. Typical signs: a person standing or sitting at the front facing the students,
  many students facing the same direction (the front or the raised monitors), or an instructor walking around helping students.
- SELF_STUDY: people are present but each is doing their own work, chatting, or waiting. No one is teaching.
- UNKNOWN: you cannot decide from this photo.

Hints (usually right, but NOT always):
{chr(10).join(hints)}
Classes are sometimes cancelled, start late, or run over time, and monitors are often left on after class.
When the photo clearly shows otherwise, trust the photo over the hints.

Do not explain your reasoning. Your whole reply must be this one line of JSON,
with <CODE> replaced by exactly one of CLASS, SELF_STUDY, UNKNOWN:
{{"state": "<CODE>"}}"""


def answer_json(state: str) -> str:
    """정답 상태(수업/자습/모름) → 모델이 내야 할 JSON 한 줄."""
    return '{"state": "' + STATE_TO_CODE[state] + '"}'
