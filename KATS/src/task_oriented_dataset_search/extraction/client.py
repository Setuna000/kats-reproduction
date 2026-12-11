import logging
import threading
from typing import List, Dict, Any
from openai import OpenAI

logger = logging.getLogger(__name__)


class BaseLLMClient:

    def chat(self, messages: List[Dict[str, str]], **options) -> Dict[str, Any]:
        raise NotImplementedError()


class OpenAIClient(BaseLLMClient):
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        temperature: float = 0.1,
    ):
        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=120.0, max_retries=5
        )
        self._model = model
        self.temperature = temperature
        self._usage_lock = threading.Lock()
        self.usage_stats: Dict[str, int] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def get_usage(self) -> Dict[str, int]:
        with self._usage_lock:
            return dict(self.usage_stats)

    def reset_usage(self) -> None:
        with self._usage_lock:
            for k in self.usage_stats:
                self.usage_stats[k] = 0

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs,
    ) -> Dict[str, Any]:
        temp = self.temperature if temperature is None else temperature
        logger.debug(
            f"Calling OpenAI chat with model: {self._model}, temperature: {temp}"
        )
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temp,
            max_tokens=max_tokens,
            **kwargs,
        )
        usage = response.usage
        with self._usage_lock:
            self.usage_stats["calls"] += 1
            if usage:
                self.usage_stats["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
                self.usage_stats["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
                self.usage_stats["total_tokens"] += getattr(usage, "total_tokens", 0) or 0
        if usage:
            logger.debug(f"OpenAI API call successful. Usage: {usage}")
        else:
            logger.debug("OpenAI API call successful.")
        return response
