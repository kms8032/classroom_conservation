"""스냅샷 최상위 폴더(DATA_ROOT) 정하기: --root 인자 > 저장소 루트 .env의 DATA_ROOT."""

import os
from pathlib import Path

from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def resolve_data_root(cli_root: str | None) -> Path:
    """--root를 주면 그 값, 아니면 .env의 DATA_ROOT. 둘 다 없으면 바로 멈춘다.

    장비마다(3050 외장 SSD, 맥북 등) 경로가 달라서 코드에 경로를 적지 않고 .env로 뺀다.
    """
    if cli_root:
        root = Path(cli_root)
    else:
        load_dotenv(ENV_PATH)  # .env가 없어도 오류 없이 넘어간다
        value = os.environ.get("DATA_ROOT")
        if not value:
            raise SystemExit("스냅샷 폴더를 모릅니다. --root를 주거나 저장소 루트 .env에 DATA_ROOT를 적어 주세요.")
        root = Path(value)
    if not root.is_dir():
        raise SystemExit(f"스냅샷 폴더가 없습니다: {root} (외장 SSD가 연결됐는지 확인)")
    return root
