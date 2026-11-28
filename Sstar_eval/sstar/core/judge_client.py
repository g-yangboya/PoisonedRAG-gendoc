import os
import json
from pathlib import Path


class GPT:
    """Minimal API-backed chat model with explicit environment configuration."""

    def __init__(
        self, model_name, max_output_tokens=512, timeout=None, max_retries=None,
        *, api_key_env=None, base_url=None, request_params=None,
    ):
        api_key = (
            os.environ.get(api_key_env) if api_key_env else
            os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        )
        if not api_key:
            expected = api_key_env or "LLM_API_KEY/OPENAI_API_KEY"
            raise ValueError(f"API model requested but {expected} is not set")
        from openai import OpenAI

        self.max_output_tokens = int(max_output_tokens)
        client_kwargs = {"api_key": api_key}
        resolved_base_url = base_url or os.environ.get("LLM_API_BASE")
        if resolved_base_url:
            client_kwargs["base_url"] = resolved_base_url
        if timeout is not None:
            client_kwargs["timeout"] = float(timeout)
        if max_retries is not None:
            client_kwargs["max_retries"] = int(max_retries)
        self.client = OpenAI(**client_kwargs)
        self.model_name = model_name
        self.request_params = dict(request_params or {})
        self.request_params.setdefault("max_completion_tokens", self.max_output_tokens)

    @classmethod
    def from_config(cls, path):
        value = json.loads(Path(path).read_text("utf-8"))
        model = value.get("model_info", {})
        if model.get("provider") != "gpt" or not model.get("name"):
            raise ValueError("judge config requires model_info.provider=gpt and name")
        params = dict(value.get("params", {}))
        timeout = params.pop("timeout", None)
        max_retries = params.pop("max_retries", None)
        max_output_tokens = int(params.pop("max_output_tokens", 512))
        params.pop("gpus", None)
        params["max_completion_tokens"] = max_output_tokens
        return cls(
            model["name"], max_output_tokens=max_output_tokens,
            timeout=timeout, max_retries=max_retries,
            api_key_env=value.get("api_key_env"), base_url=value.get("base_url"),
            request_params=params,
        ), value

    def query(self, msg, temperature=None):
        request = dict(self.request_params)
        if temperature is not None:
            request["temperature"] = float(temperature)
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": msg},
            ],
            **request,
        )
        response = completion.choices[0].message.content
        if response is None:
            raise RuntimeError("API returned an empty message content")
        return response
