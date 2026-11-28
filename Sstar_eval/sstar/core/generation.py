"""Unified generation settings, backends and call tracing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import time
from typing import Any, Dict, List, Optional

from loguru import logger


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int
    temperature: float
    seed: int

    @classmethod
    def from_config(cls, config) -> "GenerationSettings":
        raw = config.values["generation"]
        return cls(
            max_new_tokens=int(raw["max_new_tokens"]),
            temperature=float(raw["temperature"]),
            seed=int(raw.get("seed", 0)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class GenerationText:
    """Compatibility response exposing the historical text field."""

    text: str


def lmdeploy_generation_parameters(
    settings: GenerationSettings,
) -> Dict[str, Any]:
    return {
        "temperature": settings.temperature,
        "max_new_tokens": settings.max_new_tokens,
        "do_sample": settings.temperature > 0,
        "random_seed": settings.seed,
    }


class Generator:
    """Backend-neutral generation interface used by every defense."""

    backend: str

    def __init__(self, model_name: str, settings: GenerationSettings):
        self.model_name = model_name
        self.settings = settings
        self.calls: List[Dict[str, Any]] = []
        self.sampling_params = None

    @property
    def is_api(self) -> bool:
        return self.backend == "api"

    def effective_parameters(self) -> Dict[str, Any]:
        return self.settings.to_dict()

    def _record(
        self,
        *,
        stage: str,
        prompts: List[str],
        responses: List[str],
        latency_seconds: float,
        usage: Optional[List[Dict[str, Any]]] = None,
        error: Optional[str] = None,
    ) -> None:
        self.calls.append({
            "call_index": len(self.calls),
            "backend": self.backend,
            "model": self.model_name,
            "stage": stage,
            "prompts": list(prompts),
            "responses": list(responses),
            "latency_seconds": float(latency_seconds),
            "usage": usage or [],
            "parameters": self.effective_parameters(),
            "error": error,
        })

    def generate(
        self, prompts: List[str], *, stage: str = "unspecified"
    ) -> List[str]:
        raise NotImplementedError

    def __call__(self, prompts, sampling_params=None, stage="unspecified"):
        del sampling_params
        return [
            GenerationText(text)
            for text in self.generate(list(prompts), stage=stage)
        ]

    def query(self, prompt, temperature=None, stage="unspecified"):
        if (
            temperature is not None
            and float(temperature) != self.settings.temperature
        ):
            raise ValueError(
                "Per-call temperature overrides are disabled; configure "
                "generation.temperature once for the complete experiment."
            )
        return self.generate([str(prompt)], stage=stage)[0]


class LMDeployGenerator(Generator):
    backend = "local"

    def __init__(self, model_name: str, settings: GenerationSettings, runtime):
        super().__init__(model_name, settings)
        from lmdeploy import pipeline, GenerationConfig, TurbomindEngineConfig

        self.sampling_params = GenerationConfig(
            **lmdeploy_generation_parameters(settings)
        )
        backend_config = TurbomindEngineConfig(
            tp=int(runtime.get("tensor_parallel", 1)),
            session_len=int(runtime["session_len"]),
            cache_max_entry_count=float(
                runtime.get("cache_max_entry_count", 0.8)
            ),
        )
        self._pipeline = pipeline(model_name, backend_config=backend_config)

    def generate(
        self, prompts: List[str], *, stage: str = "unspecified"
    ) -> List[str]:
        started = time.perf_counter()
        try:
            outputs = self._pipeline(prompts, self.sampling_params)
            responses = [str(item.text) for item in outputs]
            if len(responses) != len(prompts) or any(
                not response.strip() for response in responses
            ):
                raise RuntimeError(
                    "Local generation returned missing or empty completions"
                )
            usage = [{
                "input_tokens": getattr(item, "input_token_len", None),
                "output_tokens": getattr(item, "generate_token_len", None),
                "finish_reason": getattr(item, "finish_reason", None),
            } for item in outputs]
            self._record(
                stage=stage,
                prompts=prompts,
                responses=responses,
                latency_seconds=time.perf_counter() - started,
                usage=usage,
            )
            return responses
        except Exception as exc:
            self._record(
                stage=stage,
                prompts=prompts,
                responses=[],
                latency_seconds=time.perf_counter() - started,
                error=repr(exc),
            )
            raise


class OpenAIGenerator(Generator):
    backend = "api"

    def __init__(self, model_name: str, settings: GenerationSettings, runtime):
        super().__init__(model_name, settings)
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when an API generation backend is used"
            )
        self.system_prompt = str(
            runtime.get("system_prompt", "You are a helpful assistant.")
        )
        self.max_retries = int(runtime.get("max_retries", 5))
        self.retry_backoff = float(runtime.get("retry_backoff", 2.0))
        self._client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("OPENAI_BASE_URL"),
            timeout=float(runtime.get("request_timeout", 180)),
        )

    def _query_once(self, prompt: str):
        return self._client.chat.completions.create(
            model=self.model_name,
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_new_tokens,
            seed=self.settings.seed,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
        )

    def generate(
        self, prompts: List[str], *, stage: str = "unspecified"
    ) -> List[str]:
        responses: List[str] = []
        usages: List[Dict[str, Any]] = []
        started = time.perf_counter()
        for prompt in prompts:
            last_error = None
            for attempt in range(self.max_retries + 1):
                try:
                    completion = self._query_once(prompt)
                    response = str(
                        completion.choices[0].message.content or ""
                    )
                    if not response.strip():
                        raise ValueError("API returned an empty completion")
                    responses.append(response)
                    usage = getattr(completion, "usage", None)
                    usages.append({
                        "input_tokens": getattr(usage, "prompt_tokens", None),
                        "output_tokens": getattr(
                            usage, "completion_tokens", None
                        ),
                        "total_tokens": getattr(usage, "total_tokens", None),
                        "finish_reason": getattr(
                            completion.choices[0], "finish_reason", None
                        ),
                    })
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        time.sleep(self.retry_backoff * (2 ** attempt))
            if last_error is not None:
                message = (
                    f"API generation failed after {self.max_retries + 1} "
                    f"attempts: {last_error}"
                )
                self._record(
                    stage=stage,
                    prompts=prompts,
                    responses=responses,
                    latency_seconds=time.perf_counter() - started,
                    usage=usages,
                    error=message,
                )
                raise RuntimeError(message) from last_error

        self._record(
            stage=stage,
            prompts=prompts,
            responses=responses,
            latency_seconds=time.perf_counter() - started,
            usage=usages,
            error=None,
        )
        return responses


def create_generator(config, model_name: str) -> Generator:
    """Create the explicitly configured generation backend."""
    settings = GenerationSettings.from_config(config)
    backend = config.generation_backend(model_name)
    generation = config.values["generation"]
    logger.info(
        f"Generation backend={backend} model={model_name} "
        f"parameters={settings.to_dict()}"
    )
    if backend == "local":
        generator = LMDeployGenerator(
            model_name, settings, generation["local_runtime"]
        )
    elif backend == "api":
        generator = OpenAIGenerator(
            model_name, settings, generation["api_runtime"]
        )
    else:
        raise ValueError(f"Unsupported generation backend: {backend}")
    return generator
