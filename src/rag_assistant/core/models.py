import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    pdf_page: int
    printed_page: int | None
    is_ocr: bool


def save_chunks(path: Path, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(chunk), ensure_ascii=False) + "\n" for chunk in chunks]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as file:
        return [Chunk(**json.loads(line)) for line in file]
