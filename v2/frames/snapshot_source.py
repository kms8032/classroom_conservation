"""
스냅샷 폴더에서 같은 시각의 카메라 묶음을 시각 순서대로 돌려준다.

폴더 구조 (collect/auto_dataset_collect.py가 저장하는 모양과 같다):

    <root>/<room>/<카메라 폴더>/<YYYY-MM-DD>/<HH-MM-SS>.jpg
    예: /mnt/d/data/301/cam1/2026-11-20/14-30-00.jpg

카메라 폴더 이름("cam1")은 논리 카메라 ID("CCTV 1")와 다를 수 있다.
- 301호는 IP 재부여로 폴더 번호가 바뀌었으므로, 날짜마다 config/cameras.json의 매핑으로 바꾼다
  (frames/camera_mapping.py). 판정 코드는 폴더 이름을 전혀 모른다.

같은 시각을 어떻게 묶나? 두 가지 방식이 있다.
1. 기본: 시각 순서로 훑으며 "묶음의 첫 사진 시각 + tolerance 안"이면 같은 묶음.
   수집 스크립트는 한 라운드를 같은 시각 이름으로 저장하지만, 카메라마다 몇 초~몇십 초씩 어긋날 수 있다.
2. every_minutes를 주면: 정해진 기준 시각(예: 매 정시)마다, 카메라별로
   기준 시각 ±tolerance 안에서 가장 가까운 사진 한 장을 고른다. 묶음 시각은 기준 시각이다.
   정답지가 "정시" 단위로 되어 있을 때 사진과 정답을 바로 맞추기 위함이다 (experiments의 NEAR_MIN과 같은 생각).

어느 방식이든 tolerance 밖의 사진으로 빠진 카메라를 채우지 않는다. 없으면 missing으로 정직하게 알린다.
"""

import logging
import math
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path

from .camera_mapping import CameraMapping
from .frame import SOURCE_SNAPSHOT, Frame, FrameBundle
from .source import FrameSource

logger = logging.getLogger(__name__)

DATE_FORMAT = "%Y-%m-%d"
TIME_FORMAT = "%H-%M-%S"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DEFAULT_TOLERANCE_SEC = 120.0
MINUTES_PER_DAY = 24 * 60

# (촬영 시각, 카메라 ID, 경로)
Item = tuple[datetime, str, Path]
# (묶음 시각, {카메라 ID: (촬영 시각, 경로)})
Group = tuple[datetime, dict[str, tuple[datetime, Path]]]


def default_dir_name(camera_name: str) -> str:
    """"CCTV 1" → "cam1".

    collect/auto_dataset_collect.py가 저장 폴더 이름을 정할 때 쓴다 (collect/는 고치지 않으므로 남겨 둔다).
    읽을 때는 이 규칙이 아니라 config/cameras.json 매핑을 쓴다.
    """
    match = re.fullmatch(r"CCTV\s*(\d+)", camera_name)
    if match is None:
        raise ValueError(f"카메라 폴더 이름을 정할 수 없습니다: {camera_name!r}")
    return f"cam{match.group(1)}"


def parse_capture_time(date_dir: str, file_stem: str) -> datetime | None:
    """폴더 이름(날짜)과 파일 이름(시각)으로 촬영 시각을 만든다. 형식이 다르면 None."""
    try:
        return datetime.strptime(f"{date_dir} {file_stem}", f"{DATE_FORMAT} {TIME_FORMAT}")
    except ValueError:
        return None


def nearest_slot(captured_at: datetime, every_minutes: int) -> datetime:
    """captured_at에 가장 가까운 기준 시각 (그날 0시부터 every_minutes 간격).

    23:59처럼 자정 직전 사진은 다음 날 00:00 기준 시각으로 간다.
    정확히 가운데(예: 14:30, 1시간 간격)는 뒤쪽 기준 시각으로 간다 (round()는 짝수 쪽으로 가서 쓰지 않음).
    """
    day_start = datetime.combine(captured_at.date(), time.min)
    step = timedelta(minutes=every_minutes)
    index = math.floor((captured_at - day_start) / step + 0.5)
    return day_start + index * step


def in_time_range(moment: time, time_range: tuple[time, time]) -> bool:
    """moment가 [시작, 끝] 안인가 (둘 다 포함). 시작 > 끝이면 자정을 넘는 구간(예: 22:00~06:00)."""
    begin, end = time_range
    if begin <= end:
        return begin <= moment <= end
    return moment >= begin or moment <= end


class SnapshotSource(FrameSource):
    """스냅샷 폴더를 시각 순서로 읽는 FrameSource."""

    def __init__(
        self,
        root: str | Path,
        room: str,
        camera_ids: list[str] | None = None,
        *,
        mapping: CameraMapping | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        time_range: tuple[time, time] | None = None,
        every_minutes: int | None = None,
        tolerance_sec: float = DEFAULT_TOLERANCE_SEC,
        load_images: bool = True,
    ):
        """
        root: 스냅샷 최상위 폴더 (그 아래에 <room>/ 폴더가 있다)
        camera_ids: 읽을 카메라 ID. 안 주면 매핑에 있는 이 강의실의 모든 카메라
        mapping: 폴더 → 카메라 ID 매핑. 안 주면 config/cameras.json
        start, end: 이 시각 범위의 사진만 쓴다 (둘 다 포함). 테스트셋 날짜를 따로 떼어 낼 때 쓴다
        time_range: (시작, 끝) 하루 중 이 시간대의 사진만 쓴다. 예: 야간만 (time(22), time(6))
        every_minutes: 주면 그 간격의 기준 시각마다 한 묶음 (예: 60 → 매 정시)
        tolerance_sec: 같은 묶음으로 볼 시각 차이
        load_images: False면 이미지를 frame.image에 처음 접근할 때 읽는다 (통계용).
            True면 read()에서 바로 읽어, 깨진 파일을 빠진 카메라로 처리한다.
        """
        self._mapping = mapping or CameraMapping.from_file()
        if camera_ids is None:
            camera_ids = self._mapping.camera_ids(room)
        super().__init__(room, camera_ids)

        if every_minutes is not None and (every_minutes <= 0 or MINUTES_PER_DAY % every_minutes):
            # 하루를 나누어떨어지게 해야 날마다 기준 시각이 같은 자리에 온다
            raise ValueError(f"every_minutes는 1440을 나누어떨어지게 하는 양수여야 합니다: {every_minutes}")

        self.root = Path(root)
        self.tolerance = timedelta(seconds=tolerance_sec)
        self._start = start
        self._end = end
        self._time_range = time_range
        self._every_minutes = every_minutes
        self._load_images = load_images

        # 묶음 목록을 처음에 한 번 만들어 둔다 (경로만, 이미지는 아직 읽지 않음)
        items = self._scan()
        if every_minutes is None:
            self._groups = self._group_by_first_time(items)
        else:
            self._groups = self._group_by_slot(items)
        self._next_index = 0

    def __len__(self) -> int:
        """전체 묶음 수. 평가할 때 분모를 확인하는 데 쓴다."""
        return len(self._groups)

    def read(self) -> FrameBundle | None:
        if self._next_index >= len(self._groups):
            return None
        group_time, members = self._groups[self._next_index]
        self._next_index += 1

        frames = {}
        for camera, (captured_at, path) in members.items():
            frame = Frame(
                room=self.room,
                camera=camera,
                captured_at=captured_at,
                source=SOURCE_SNAPSHOT,
                path=path,
            )
            if self._load_images:
                try:
                    frame.image  # 여기서 읽어 본다
                except OSError:
                    # 깨진 파일은 "받지 못한 카메라"로 처리한다. 묶음 전체를 버리면 다른 카메라 사진까지 잃는다
                    logger.warning("이미지를 읽을 수 없습니다: %s", path)
                    continue
            frames[camera] = frame
        return FrameBundle(
            room=self.room,
            captured_at=group_time,
            frames=frames,
            missing=self._missing(frames),
        )

    def __iter__(self):
        """for bundle in source: 로도 쓸 수 있게 한다."""
        while (bundle := self.read()) is not None:
            yield bundle

    # ──────────────────────────────────────────────
    # 내부: 폴더 훑기
    # ──────────────────────────────────────────────
    def _scan(self) -> list[Item]:
        """(촬영 시각, 카메라 ID, 경로) 목록을 시각 순서로 돌려준다."""
        room_dir = self.root / self.room
        if not room_dir.is_dir():
            logger.warning("강의실 폴더가 없습니다: %s", room_dir)
            return []

        items: list[Item] = []
        unmapped: set[str] = set()
        for folder_dir in sorted(room_dir.iterdir()):
            if not folder_dir.is_dir() or folder_dir.name.startswith("."):
                continue
            for date_dir in sorted(folder_dir.iterdir()):
                day = self._parse_day(date_dir)
                if day is None or not self._day_in_range(day):
                    continue
                # 날짜마다 매핑을 다시 묻는다. 같은 폴더라도 날짜에 따라 다른 카메라일 수 있다
                camera = self._mapping.folders_on(self.room, day).get(folder_dir.name)
                if camera is None:
                    unmapped.add(folder_dir.name)
                    continue
                if camera not in self.camera_names:
                    continue  # 이번에 읽지 않기로 한 카메라
                items.extend(self._scan_day(date_dir, camera))

        if unmapped:
            # 매핑에 없는 폴더를 조용히 버리면 데이터가 사라진 줄 모른다
            logger.warning("매핑에 없는 폴더를 건너뜁니다: %s", ", ".join(sorted(unmapped)))
        found = {camera for _, camera, _ in items}
        for camera in self.camera_names:
            if camera not in found:
                logger.warning("%s호 %s의 사진이 없습니다 (모든 묶음에서 missing)", self.room, camera)

        items.sort(key=lambda item: (item[0], item[1]))
        return items

    def _scan_day(self, date_dir: Path, camera: str) -> list[Item]:
        items = []
        for path in date_dir.iterdir():
            # '._'는 macOS가 외장 디스크에 만드는 숨김 파일이다. 확장자가 .jpg라 따로 거른다
            if path.name.startswith("._"):
                continue
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            captured_at = parse_capture_time(date_dir.name, path.stem)
            if captured_at is None:
                # 형식이 다른 파일(직접 저장한 확인용 사진 등)은 조용히 넘기지 않고 남겨 둔다
                logger.warning("이름 형식이 맞지 않아 건너뜁니다: %s", path)
                continue
            if self._keep_time(captured_at):
                items.append((captured_at, camera, path))
        return items

    @staticmethod
    def _parse_day(date_dir: Path) -> date | None:
        if not date_dir.is_dir():
            return None
        try:
            return datetime.strptime(date_dir.name, DATE_FORMAT).date()
        except ValueError:
            logger.warning("날짜 형식이 아닌 폴더를 건너뜁니다: %s", date_dir)
            return None

    def _day_in_range(self, day: date) -> bool:
        """날짜 단위로 먼저 거른다. 범위 밖 날짜는 매핑을 묻지도 않는다
        (매핑이 미정인 옛 구간이 있어도 범위 안 날짜만 읽을 수 있게)."""
        if self._start is not None and day < self._start.date():
            return False
        if self._end is not None and day > self._end.date():
            return False
        return True

    def _keep_time(self, captured_at: datetime) -> bool:
        if self._start is not None and captured_at < self._start:
            return False
        if self._end is not None and captured_at > self._end:
            return False
        if self._time_range is not None and not in_time_range(captured_at.time(), self._time_range):
            return False
        return True

    # ──────────────────────────────────────────────
    # 내부: 묶기
    # ──────────────────────────────────────────────
    def _group_by_first_time(self, items: list[Item]) -> list[Group]:
        """시각 순서의 사진들을 묶음으로 나눈다.

        규칙: 묶음의 첫 시각에서 tolerance 안(경계 포함)이면서, 그 카메라가 아직 묶음에 없으면 같은 묶음.
        같은 카메라가 tolerance 안에 두 번 나오면(짧은 간격 캡처) 두 번째부터는 새 묶음을 시작한다.
        한 묶음에 같은 카메라 사진이 두 장 들어가면 어느 장을 판정할지 정할 수 없기 때문이다.
        """
        groups: list[Group] = []
        current_time = None
        current: dict[str, tuple[datetime, Path]] = {}
        for captured_at, camera, path in items:
            same_group = (
                current_time is not None
                and captured_at - current_time <= self.tolerance
                and camera not in current
            )
            if not same_group:
                if current:
                    groups.append((current_time, current))
                current_time = captured_at
                current = {}
            current[camera] = (captured_at, path)
        if current:
            groups.append((current_time, current))
        return groups

    def _group_by_slot(self, items: list[Item]) -> list[Group]:
        """기준 시각마다, 카메라별로 ±tolerance 안에서 가장 가까운 사진 한 장을 고른다."""
        best: dict[datetime, dict[str, tuple[timedelta, datetime, Path]]] = {}
        for captured_at, camera, path in items:
            slot = nearest_slot(captured_at, self._every_minutes)
            gap = abs(captured_at - slot)
            if gap > self.tolerance:
                continue  # 기준 시각에서 멀면 버린다. 다른 시각 사진으로 채우지 않기 위함
            chosen = best.setdefault(slot, {})
            # 같은 거리면 먼저 나온(이른) 사진을 그대로 둔다
            if camera not in chosen or gap < chosen[camera][0]:
                chosen[camera] = (gap, captured_at, path)

        return [
            (slot, {camera: (at, path) for camera, (_, at, path) in chosen.items()})
            for slot, chosen in sorted(best.items())
        ]
