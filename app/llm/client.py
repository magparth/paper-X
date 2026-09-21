import json
import os
import time
from typing import Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

import ollama

load_dotenv()

T = TypeVar("T", bound=BaseModel)


class StructuredOutputTruncatedError(RuntimeError):
    """Raised when Ollama stops before a structured response is complete."""


class LocalLLMClient:
    """
    Local LLM client backed by Ollama.

    The model is configured for reliable structured generation.
    Runtime settings are kept here rather than adding speed-related
    instructions to the task prompts.
    """

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        max_retries: int = 1,
        num_predict: int | None = None,
    ):
        self.model = model or os.getenv(
            "OLLAMA_MODEL",
            "qwen3:4b",
        )

        self.host = host or os.getenv(
            "OLLAMA_HOST",
            "http://localhost:11434",
        )

        self.max_retries = max_retries
        self.num_predict = num_predict or int(
            os.getenv("OLLAMA_NUM_PREDICT", "1800")
        )

        self.client = ollama.Client(
            host=self.host
        )

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
    ) -> T:
        """
        Generate a structured Pydantic response.

        Qwen3 thinking is disabled at the runtime configuration level.
        The model must return JSON matching the supplied schema.
        """

        schema = response_model.model_json_schema()

        fast_prompt = (
            f"{prompt}\n\n"
            "/no_think\n\n"
            "Return ONLY valid JSON matching the supplied schema."
        )

        last_error = None
        retry_instruction = ""

        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()

            try:
                response = self.client.chat(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                fast_prompt
                                + retry_instruction
                            ),
                        }
                    ],
                    format=schema,
                    think=False,
                    keep_alive=-1,
                    options={
                        "temperature": 0.0,
                        "num_predict": self.num_predict,
                        "num_ctx": 4096,
                    },
                )

                elapsed = time.perf_counter() - started

                content = response.message.content

                done_reason = getattr(
                    response,
                    "done_reason",
                    None,
                )

                if done_reason == "length":
                    raise StructuredOutputTruncatedError(
                        "Ollama stopped at the configured output limit "
                        f"(num_predict={self.num_predict})."
                    )

                if not content:
                    raise RuntimeError(
                        "Ollama returned an empty response."
                    )

                result = response_model.model_validate_json(
                    content
                )

                prompt_tokens = getattr(
                    response,
                    "prompt_eval_count",
                    None,
                )

                output_tokens = getattr(
                    response,
                    "eval_count",
                    None,
                )

                if (
                    prompt_tokens is not None
                    or output_tokens is not None
                ):
                    stop_detail = (
                        f" stop={done_reason}"
                        if done_reason
                        else ""
                    )
                    print(
                        f"[LLM] {self.model} | "
                        f"{elapsed:.1f}s | "
                        f"input={prompt_tokens or '?'} "
                        f"output={output_tokens or '?'}"
                        f"{stop_detail}"
                    )
                else:
                    print(
                        f"[LLM] {self.model} | "
                        f"{elapsed:.1f}s"
                    )

                return result

            except Exception as exc:
                last_error = exc

                if not isinstance(
                    exc,
                    StructuredOutputTruncatedError,
                ):
                    retry_instruction = (
                        "\n\nThe previous response was rejected because "
                        "it was structurally incomplete or contained blank "
                        "required fields. Start over and return a complete "
                        "JSON object. Keep all required summaries and "
                        "evidence concise but nonblank."
                    )

                print(
                    f"[LLM] request failed "
                    f"(attempt {attempt + 1}/"
                    f"{self.max_retries + 1}): "
                    f"{type(exc).__name__}: {exc}"
                )

                if attempt >= self.max_retries:
                    break

                wait_seconds = 1

                print(
                    f"[LLM] Retrying in "
                    f"{wait_seconds}s..."
                )

                time.sleep(wait_seconds)

        raise RuntimeError(
            "Local Ollama request failed after retries."
        ) from last_error


class GeminiClient:
    """
    Gemini client retained for future comparison experiments.

    This is NOT the default development provider.
    """

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 3,
    ):
        from google import genai

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured."
            )

        self.model = model or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.6-flash",
        )

        self.max_retries = max_retries
        self.client = genai.Client(
            api_key=api_key
        )

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
    ) -> T:
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": (
                            response_model.model_json_schema()
                        ),
                    },
                )

                if not response.text:
                    raise RuntimeError(
                        "Gemini returned an empty response."
                    )

                data = json.loads(response.text)

                return response_model.model_validate(data)

            except Exception as exc:
                last_error = exc

                if attempt >= self.max_retries:
                    break

                wait_seconds = 2 ** attempt

                print(
                    f"Gemini request failed "
                    f"(attempt {attempt + 1}/"
                    f"{self.max_retries + 1}). "
                    f"Retrying in {wait_seconds}s..."
                )

                time.sleep(wait_seconds)

        raise RuntimeError(
            "Gemini request failed after retries."
        ) from last_error


def get_llm_client():
    """
    Return the configured LLM provider.

    LLM_PROVIDER=ollama -> local Qwen3
    LLM_PROVIDER=gemini -> Gemini
    """

    provider = os.getenv(
        "LLM_PROVIDER",
        "ollama",
    ).lower()

    if provider == "ollama":
        return LocalLLMClient()

    if provider == "gemini":
        return GeminiClient()

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {provider}"
    )
