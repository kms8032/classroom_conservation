"""
그림자 운영이 받은 화면을 정해진 간격(기본 5분)마다 원본 크기로 저장한다 (데이터 수집).

왜 수집 스크립트(collect/)를 따로 돌리지 않나?
- 카메라마다 접속이 하나 더 생겨, 지금도 끊기는 네트워크에 부담이 된다.
- 여기서는 판정에 쓰려고 이미 받은 화면을 저장하므로 추가 접속이 없다.

저장 위치 (수집 스크립트·SnapshotSource와 같은 모양):
    <DATA_ROOT>/<강의실>/camN/<YYYY-MM-DD>/<HH-MM-SS>.jpg
    <DATA_ROOT>/suspect/<강의실>/camN/<YYYY-MM-DD>/<HH-MM-SS>.jpg   ← 깨진 것으로 의심되는 화면

- camN은 IP 번호다. 그림자 운영의 이름(10월 번호 "CCTV N")을 cameras.json으로 되돌려서 저장한다.
  그대로 저장하면 읽을 때 한 번 더 변환돼 다른 카메라의 좌석 ROI가 씌워진다.
- 파일 이름은 그 화면을 받은 시각이다. 카메라마다 몇 초씩 달라도 SnapshotSource가 2분 안이면 한 묶음으로 읽는다.
- 빠진 카메라는 옛날 화면으로 채우지 않는다. 그 시각 사진이 없는 채로 둔다.
"""

import logging
from datetime import date, datetime, time, timedelta
from pathlib import Path

import cv2
import numpy as np

from frames import FrameBundle
from frames.camera_mapping import CameraMapping
from frames.frame import Frame

logger = logging.getLogger(__name__)

JPEG_QUALITY = 95                        # 수집 스크립트와 같은 값
RETRY_WINDOW = timedelta(seconds=60)     # 빠졌거나 깨진 카메라를 다시 시도하는 시간
SUSPECT_DIR = "suspect"

# 깨진 화면 기준 (2026-12-14, 3050). 정상 사진 485장(301·304호 카메라당 최대 60장): 초록 최대 0.0004, 번짐 최대 0.0217.
# 같은 날 직접 접속 시험 14장 중 깨진 7장에서 5장을 잡음. 화면 아래쪽만 조금 번진 2장(0.004, 0.009)은 놓친다.
GREEN_LIMIT = 0.01
SMEAR_LIMIT = 0.03
BLOCK = 32


def green_ratio(image: np.ndarray) -> float:
    """디코딩하지 못해 초록색으로 채워진 픽셀의 비율."""
    small = image[::8, ::8]
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    return float(((g > 90) & (b < 40) & (r < 40)).mean())


def smear_ratio(image: np.ndarray) -> float:
    """세로로 길게 번진(가로 변화는 있는데 세로 변화가 거의 없는) 블록의 비율."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
    rows = (gray.shape[0] - 1) // BLOCK * BLOCK
    cols = (gray.shape[1] - 1) // BLOCK * BLOCK
    if rows == 0 or cols == 0:
        return 0.0

    def block_mean(diff: np.ndarray) -> np.ndarray:
        blocks = np.abs(diff[:rows, :cols]).reshape(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
        return blocks.mean(axis=(1, 3))

    vertical = block_mean(np.diff(gray, axis=0))
    horizontal = block_mean(np.diff(gray, axis=1))
    return float(((vertical < 0.6) & (horizontal > 1.2)).mean())


def looks_broken(image: np.ndarray) -> bool:
    """깨진 화면으로 의심되면 True. 버리지 않고 따로 저장해 사람이 확인할 수 있게 한다."""
    return green_ratio(image) > GREEN_LIMIT or smear_ratio(image) > SMEAR_LIMIT


class SnapshotSaver:
    """강의실 하나의 저장 담당. 판정 루프가 묶음을 받을 때마다 step()을 부른다."""

    def __init__(self, room: str, root: Path, every_minutes: int = 5,
                 mapping: CameraMapping | None = None, day: date | None = None):
        """day: 번호 변환에 쓸 날짜 (기본 오늘). RtspSource가 시작할 때 정한 번호와 같아야 하므로 한 번만 정한다."""
        if every_minutes <= 0 or 24 * 60 % every_minutes:
            raise ValueError(f"저장 간격은 1440을 나누어떨어지게 하는 양수(분)여야 합니다: {every_minutes}")
        self.room = room
        self.root = Path(root)
        self.every = timedelta(minutes=every_minutes)
        folders = (mapping or CameraMapping.from_file()).folders_on(room, day or date.today())
        self._folder_of = {camera: folder for folder, camera in folders.items()}
        self._slot: datetime | None = None         # 지금 저장 중인 기준 시각
        self._done_slot: datetime | None = None    # 마지막으로 끝낸 기준 시각 (같은 시각에 두 번 저장하지 않게)
        self._waiting: set[str] = set()            # 아직 정상 화면을 저장하지 못한 카메라
        self._suspects: dict[str, Frame] = {}      # 깨진 것으로 보인 마지막 화면
        self._saved = 0

    def step(self, bundle: FrameBundle) -> None:
        now = bundle.captured_at
        slot = self._slot_start(now)

        if self._slot is not None and (slot != self._slot or now - self._slot > RETRY_WINDOW):
            self._finish()
        if self._slot is None:
            if now - slot > RETRY_WINDOW or slot == self._done_slot:
                return   # 기준 시각이 이미 지났거나 이번 몫은 끝남 → 다음 기준 시각을 기다린다
            self._slot = slot
            self._waiting = (set(bundle.frames) | set(bundle.missing)) & set(self._folder_of)

        for camera in sorted(self._waiting):
            frame = bundle.frames.get(camera)
            if frame is None or frame.captured_at < self._slot:
                continue   # 기준 시각 전에 받은 화면은 쓰지 않고 다음 판정을 기다린다
            if looks_broken(frame.image):
                self._suspects[camera] = frame
                continue
            if self._write(self.root, frame):
                self._saved += 1
            self._waiting.discard(camera)
            self._suspects.pop(camera, None)

        if not self._waiting:
            self._finish()

    def _slot_start(self, now: datetime) -> datetime:
        day_start = datetime.combine(now.date(), time.min)
        return day_start + (now - day_start) // self.every * self.every

    def _finish(self) -> None:
        """이번 기준 시각을 마무리한다. 끝까지 깨져 있던 화면은 suspect/에 남긴다."""
        for frame in self._suspects.values():
            self._write(self.root / SUSPECT_DIR, frame)
        missing = sorted(self._waiting - set(self._suspects))
        print(f"{self._slot:%m-%d %H:%M} {self.room}호 사진 저장 {self._saved}장"
              f" · 깨짐 의심 {sorted(self._suspects) or '없음'} · 못 받음 {missing or '없음'}", flush=True)
        self._done_slot = self._slot
        self._slot = None
        self._waiting = set()
        self._suspects = {}
        self._saved = 0

    def _write(self, root: Path, frame: Frame) -> bool:
        """임시 파일에 쓴 뒤 이름을 바꾼다 → 저장 중에 꺼져도 잘린 jpg가 데이터에 남지 않는다.

        저장에 실패해도(디스크 부족 등) 오류를 올리지 않는다. 수집 때문에 판정이 멈추면 안 되기 때문이다.
        """
        folder = root / self.room / self._folder_of[frame.camera] / f"{frame.captured_at:%Y-%m-%d}"
        path = folder / f"{frame.captured_at:%H-%M-%S}.jpg"
        temp = path.with_suffix(".part")
        try:
            ok, data = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise OSError("JPEG 변환 실패")
            folder.mkdir(parents=True, exist_ok=True)
            temp.write_bytes(data.tobytes())
            temp.replace(path)
        except (OSError, cv2.error) as error:
            logger.error("%s호 %s 사진 저장 실패: %s", self.room, frame.camera, error)
            return False
        return True
