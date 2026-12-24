import logging
from typing import Literal, TypeVar

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

logger = logging.getLogger(__name__)

TIMEOUT_MS = 30_000

Reply = TypeVar("Reply", bound=BaseModel)


class GeminiFailure(Exception):
    """Gemini tidak bisa dipakai, atau balasannya tidak bisa dibaca."""

    def __init__(self, reason: Literal["quota", "unavailable"]) -> None:
        super().__init__(reason)
        self.reason = reason


def ask_json(
    client: genai.Client, model: str, rules: str, contents: str, schema: type[Reply]
) -> Reply:
    """Kirim satu permintaan, tanpa percobaan ulang, dan baca balasan JSON-nya."""
    # Log hanya memuat kode atau jenis kesalahan. Pesan lengkapnya bisa berisi pertanyaan.
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=rules,
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=schema.model_json_schema(),
                http_options=types.HttpOptions(timeout=TIMEOUT_MS),
            ),
        )
        reason = response.candidates[0].finish_reason if response.candidates else None
        if reason != types.FinishReason.STOP or not response.text:
            logger.warning("Balasan Gemini kosong atau terpotong (alasan: %s)", reason)
            raise GeminiFailure("unavailable")
        return schema.model_validate_json(response.text)
    except errors.APIError as error:
        logger.warning("Gemini gagal: kode %s", error.code)
        raise GeminiFailure("quota" if error.code == 429 else "unavailable") from error
    except (httpx2.HTTPError, ValueError) as error:
        logger.warning("Gemini gagal: %s", type(error).__name__)
        raise GeminiFailure("unavailable") from error
