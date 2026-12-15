"""
RTSP 영상에서 지금 이 순간의 카메라 묶음을 돌려준다.

새로 연결 코드를 짜지 않고, 이미 만든 stream/의 CameraManager(카메라별 스레드, 최신 프레임 유지)를 감싼다.
RtspSource가 하는 일은 CameraManager의 결과를 FrameBundle 모양으로 바꾸는 것뿐이다.

스냅샷과 다른 점:
- read()는 "다음" 묶음이 아니라 "지금" 묶음을 돌려준다. 같은 프레임이 두 번 나올 수도 있다
  (판정 루프가 카메라 FPS보다 자주 부르면). 판정 쪽은 captured_at으로 구분할 수 있다.
- 오래된 프레임(max_age_sec 초과)은 받지 않은 것으로 본다. 카메라가 멈췄는데
  마지막 화면으로 계속 판단하는 것을 막기 위함이다 (CameraManager와 같은 규칙).

운영(5060)에서 지킬 것 (구현은 stream/에 있다):
- RTSP는 TCP로 고정한다. UDP는 패킷 손실로 화면이 깨진 채 들어와 판정을 흐린다
  (stream/rtsp_reader.py가 import cv2 전에 OPENCV_FFMPEG_CAPTURE_OPTIONS를 넣는다).
- 카메라별 스레드가 최신 프레임 하나만 유지한다. 판정이 느려도 밀린 프레임이 쌓이지 않게 하기 위함이다.
- 촬영 시각은 "받은 시각"이다. 카메라 내부 시계는 장비마다 어긋날 수 있어 믿지 않는다.
- 프레임 이름은 10월 번호(논리 카메라 ID)로 붙인다. IP 재부여로 .env의 IP 번호(= 스냅샷 폴더 번호)와
  10월 번호가 어긋났기 때문이다 (301호 11-30~, 304호 12-08~). 스냅샷과 같은 config/cameras.json의
  "오늘" 구간으로 바꾼다 → to_logical_cameras.
  (2026-12-11 발견: 이 변환이 없어서 304호 조명 규칙이 복도를 보는 새 카메라에 적용돼 밤새 "켜짐"으로 틀렸다)
"""

from dataclasses import replace
from datetime import date, datetime

from stream.camera_info import CameraInfo
from stream.camera_manager import MAX_FRAME_AGE_SEC, CameraManager

from .camera_mapping import CameraMapping
from .frame import SOURCE_RTSP, Frame, FrameBundle
from .snapshot_source import default_dir_name
from .source import FrameSource


def to_logical_cameras(room: str, cameras: list[CameraInfo], mapping: CameraMapping, day: date) -> list[CameraInfo]:
    """IP 번호 기준 카메라 목록 → 10월 번호 기준 목록.

    classroom_<room>.json의 "CCTV N"은 ip_env가 CAM_<room>_IPN이고, 수집 스크립트도 이 카메라를 camN 폴더에
    저장한다. 그래서 "CCTV N의 접속 주소 = 폴더 camN의 카메라"이고, cameras.json이 폴더 camN이 그날
    어느 논리 카메라인지 알려 준다. 접속 주소만 옮겨 붙이고 이름은 논리 ID로 바꾼다.
    매핑에 없는 카메라(폴더)는 판정에 쓰지 않는다 (스냅샷 쪽과 같은 규칙).
    """
    folders = mapping.folders_on(room, day)   # {폴더: 논리 ID}
    by_folder = {default_dir_name(cam.name): cam for cam in cameras}
    logical = []
    for folder, camera_id in folders.items():
        cam = by_folder.get(folder)
        if cam is not None:
            logical.append(replace(cam, name=camera_id))
    return sorted(logical, key=lambda cam: cam.name)


class RtspSource(FrameSource):
    """CameraManager를 감싼 FrameSource."""

    def __init__(
        self,
        room: str,
        cameras: list[CameraInfo] | None = None,
        manager=None,
        camera_names: list[str] | None = None,
        max_age_sec: float = MAX_FRAME_AGE_SEC,
        mapping: CameraMapping | None = None,
        day: date | None = None,
    ):
        """
        보통은 cameras(load_cameras 결과)만 넣는다.

        manager, camera_names는 테스트용 입구다: 진짜 카메라 대신 가짜 manager를 넣어
        카메라 없이도 FrameBundle 변환이 맞는지 시험할 수 있게 한다.
        mapping·day: 번호 변환에 쓸 매핑과 날짜 (기본: config/cameras.json, 오늘).
        시작할 때 한 번만 바꾼다. 번호가 바뀌는 일은 드물고, 바뀌면 cameras.json을 고치고 재시작한다.
        """
        if manager is None:
            if cameras is None:
                raise ValueError("cameras 또는 manager 중 하나는 있어야 합니다")
            cameras = to_logical_cameras(room, cameras, mapping or CameraMapping.from_file(), day or date.today())
            manager = CameraManager(cameras)
            camera_names = [cam.name for cam in cameras]
        elif camera_names is None:
            raise ValueError("manager를 직접 넣을 때는 camera_names도 함께 넣어야 합니다")

        super().__init__(room, camera_names)
        self._manager = manager
        self._max_age_sec = max_age_sec
        self._started = False

    def start(self) -> None:
        """카메라 연결 스레드를 시작한다. read() 전에 한 번 부른다 (with 문을 쓰면 자동)."""
        if not self._started:
            self._manager.start_all()
            self._started = True

    def read(self) -> FrameBundle | None:
        now = datetime.now()
        latest = self._manager.get_latest_with_time(self._max_age_sec)

        frames = {
            camera: Frame(
                room=self.room,
                camera=camera,
                captured_at=datetime.fromtimestamp(frame_time),
                source=SOURCE_RTSP,
                image=image,
            )
            for camera, (image, frame_time) in latest.items()
        }
        # 카메라가 전부 끊겨도 None이 아니라 "전부 missing인 묶음"을 돌려준다.
        # 운영 루프가 멈추지 않고, 판정 쪽이 "카메라 전부 끊김"을 알 수 있게 하기 위함이다.
        return FrameBundle(
            room=self.room,
            captured_at=now,
            frames=frames,
            missing=self._missing(frames),
        )

    def close(self) -> None:
        if self._started:
            self._manager.stop_all()
            self._started = False

    def __enter__(self):
        self.start()
        return self
