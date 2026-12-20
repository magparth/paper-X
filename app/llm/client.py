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
        temperature: float = 0.0,
        seed: int | None = None,
        num_ctx: int = 4096,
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
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = num_ctx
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
        num_predict = self.num_predict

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
                        "temperature": self.temperature,
                        "num_predict": num_predict,
                        "num_ctx": self.num_ctx,
                        **(
                            {"seed": self.seed}
                            if self.seed is not None
                            else {}
                        ),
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
                        f"(num_predict={num_predict})."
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

                if isinstance(
                    exc,
                    StructuredOutputTruncatedError,
                ):
                    # Repeating the same request would truncate again.
                    num_predict = num_predict * 3 // 2
                else:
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
