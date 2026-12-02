"""Google Gemini API structured client using google-genai SDK."""

from __future__ import annotations

import logging
from typing import Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class GeminiClientError(RuntimeError):
    """Raised when Gemini API calls fail or API key is missing."""


class GeminiService:
    """Wrapper around Google GenAI SDK with structured Pydantic JSON outputs and retries."""

    def __init__(self, api_key: str, model: str = "gemini-4-hydrogen"):
        self.api_key = api_key.strip()
        self.model = model
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if not self.api_key or self.api_key == "MY_GEMINI_API_KEY":
            raise GeminiClientError("GEMINI_API_KEY is not configured. Set a valid Google AI Studio key in .env.")
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: str,
        model_override: str | None = None,
    ) -> T:
        client = self._get_client()
        response = client.models.generate_content(
            model=model_override or self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            raise GeminiClientError("Gemini returned an empty structured response.")
        return response_schema.model_validate_json(raw_text)

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def generate_text(
        self,
        prompt: str,
        system_instruction: str,
        model_override: str | None = None,
    ) -> str:
        client = self._get_client()
        response = client.models.generate_content(
            model=model_override or self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            raise GeminiClientError("Gemini returned an empty text response.")
        return raw_text
