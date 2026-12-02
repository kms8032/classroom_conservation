"""
스냅샷 폴더에서 같은 시각의 카메라 묶음을 시각 순서대로 돌려준다.

폴더 구조 (collect/auto_dataset_collect.py가 저장하는 모양과 같다):

    <root>/<room>/<카메라 폴더>/<YYYY-MM-DD>/<HH-MM-SS>.jpg
    예: /mnt/d/data/301/cam1/2026-11-20/14-30-00.jpg

카메라 폴더 이름("cam1")과 설정의 카메라 이름("CCTV 1")이 다르다.
- 수집 스크립트는 cam1~cam4로 저장하고, 판정 코드는 설정 JSON의 "CCTV 1"을 쓴다.
- 그래서 dir_names로 "CCTV 1" → "cam1"을 이어 준다. 안 주면 "CCTV N" → "camN" 규칙을 쓴다.

같은 시각을 어떻게 묶나?
- 수집 스크립트는 한 라운드의 모든 카메라를 같은 시각 이름으로 저장하므로 보통은 이름이 정확히 같다.
- 그래도 다른 스크립트로 따로 찍은 사진처럼 몇 초씩 어긋날 수 있어서,
  묶음의 첫 시각에서 tolerance_sec 안에 있는 사진을 같은 묶음으로 본다.

이미지는 read()가 불릴 때 그 묶음만 읽는다.
처음에 전부 읽으면 사진 1,500장 × 카메라 수만큼 메모리를 쓰기 때문이다.
"""

import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from .frame import Frame, FrameBundle
from .source import FrameSource

logger = logging.getLogger(__name__)

DATE_FORMAT = "%Y-%m-%d"
TIME_FORMAT = "%H-%M-%S"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def default_dir_name(camera_name: str) -> str:
    """"CCTV 1" → "cam1". 규칙에 맞지 않는 이름이면 ValueError."""
    match = re.fullmatch(r"CCTV\s*(\d+)", camera_name)
    if match is None:
        raise ValueError(
            f"카메라 폴더 이름을 정할 수 없습니다: {camera_name!r} "
            "(dir_names로 직접 지정해 주세요)"
        )
    return f"cam{match.group(1)}"


def parse_capture_time(date_dir: str, file_stem: str) -> datetime | None:
    """폴더 이름(날짜)과 파일 이름(시각)으로 촬영 시각을 만든다. 형식이 다르면 None."""
    try:
        return datetime.strptime(f"{date_dir} {file_stem}", f"{DATE_FORMAT} {TIME_FORMAT}")
    except ValueError:
        return None


class SnapshotSource(FrameSource):
    """스냅샷 폴더를 시각 순서로 읽는 FrameSource."""

    def __init__(
        self,
        root: str | Path,
        room: str,
        camera_names: list[str],
        dir_names: dict[str, str] | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        tolerance_sec: float = 30.0,
    ):
        """
        root: 스냅샷 최상위 폴더 (그 아래에 <room>/ 폴더가 있다)
        dir_names: 카메라 이름 → 카메라 폴더 이름. 안 주면 default_dir_name 규칙
        start, end: 이 시각 범위의 사진만 쓴다 (둘 다 포함). 테스트셋 날짜를 따로 떼어 낼 때 쓴다
        tolerance_sec: 묶음의 첫 시각에서 이 시간 안의 사진은 같은 묶음으로 본다
        """
        super().__init__(room, camera_names)
        self.root = Path(root)
        self.tolerance = timedelta(seconds=tolerance_sec)
        self._start = start
        self._end = end

        dir_names = dir_names or {}
        self._dir_names = {
            name: dir_names.get(name) or default_dir_name(name) for name in self.camera_names
        }

        # 묶음 목록을 처음에 한 번 만들어 둔다 (경로만, 이미지는 아직 읽지 않음)
        self._groups = self._build_groups(self._scan())
        self._next_index = 0

    def __len__(self) -> int:
        """전체 묶음 수. 평가할 때 분모를 확인하는 데 쓴다."""
        return len(self._groups)

    def read(self) -> FrameBundle | None:
        if self._next_index >= len(self._groups):
            return None
        group_time, paths = self._groups[self._next_index]
        self._next_index += 1

        frames = {}
        for camera, path in paths.items():
            image = cv2.imread(str(path))
            # 깨진 파일은 "받지 못한 카메라"로 처리한다. 묶음 전체를 버리면 다른 카메라 사진까지 잃는다
            if image is None:
                logger.warning("이미지를 읽을 수 없습니다: %s", path)
                continue
            frames[camera] = Frame(
                room=self.room,
                camera=camera,
                captured_at=self._capture_time(path),
                source=str(path),
                image=image,
            )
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
    # 내부: 폴더 훑기와 묶기
    # ──────────────────────────────────────────────
    def _scan(self) -> list[tuple[datetime, str, Path]]:
        """(촬영 시각, 카메라 이름, 경로) 목록을 시각 순서로 돌려준다."""
        items = []
        for camera, dir_name in self._dir_names.items():
            camera_dir = self.root / self.room / dir_name
            if not camera_dir.is_dir():
                # 카메라 폴더가 통째로 없어도 멈추지 않는다. 그 카메라는 모든 묶음에서 missing이 된다
                logger.warning("카메라 폴더가 없습니다: %s", camera_dir)
                continue
            for path in camera_dir.glob("*/*"):
                if path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                captured_at = parse_capture_time(path.parent.name, path.stem)
                if captured_at is None:
                    # 형식이 다른 파일(직접 저장한 확인용 사진 등)은 조용히 넘기지 않고 남겨 둔다
                    logger.warning("이름 형식이 맞지 않아 건너뜁니다: %s", path)
                    continue
                if self._start is not None and captured_at < self._start:
                    continue
                if self._end is not None and captured_at > self._end:
                    continue
                items.append((captured_at, camera, path))
        items.sort(key=lambda item: (item[0], item[1]))
        return items

    def _build_groups(self, items) -> list[tuple[datetime, dict[str, Path]]]:
        """시각 순서의 사진들을 묶음으로 나눈다.

        규칙: 묶음의 첫 시각에서 tolerance 안이면서, 그 카메라가 아직 묶음에 없으면 같은 묶음.
        같은 카메라가 tolerance 안에 두 번 나오면(짧은 간격 캡처) 두 번째부터는 새 묶음을 시작한다.
        한 묶음에 같은 카메라 사진이 두 장 들어가면 어느 장을 판정할지 정할 수 없기 때문이다.
        """
        groups = []
        current_time = None
        current = {}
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
            current[camera] = path
        if current:
            groups.append((current_time, current))
        return groups

    @staticmethod
    def _capture_time(path: Path) -> datetime:
        """경로에서 촬영 시각을 다시 읽는다. (_scan에서 형식을 이미 확인한 경로만 들어온다)"""
        return parse_capture_time(path.parent.name, path.stem)
