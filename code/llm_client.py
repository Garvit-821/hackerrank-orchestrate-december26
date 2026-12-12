import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional


class LLMClient:
    """
    Lightweight stdlib-only LLM client with response caching and token/cost accounting.
    Supports Gemini (GEMINI_API_KEY) and OpenAI (OPENAI_API_KEY) when live synthesis
    is enabled; operates cleanly with 0 API calls in cached/deterministic mode.
    """

    PRICING_PER_1M = {
        "gemini-2.5-flash": (0.15, 0.60),
        "gemini-2.5-pro": (1.25, 10.00),
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4o": (2.50, 10.00),
        "deterministic-local": (0.0, 0.0),
    }

    def __init__(self, cache_path: Optional[str] = None, live_llm: bool = False):
        self.live_llm = live_llm
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: Dict[str, Any] = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}

        self.calls_by_model: Dict[str, Dict[str, Any]] = {}
        self.gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

        if self.live_llm and self.gemini_key:
            self.provider = "google"
            self.model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        elif self.live_llm and self.openai_key:
            self.provider = "openai"
            self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        else:
            self.provider = "deterministic-local"
            self.model = "evidence-optimizer-v2"

    def _record(self, model: str, in_tok: int, out_tok: int) -> None:
        entry = self.calls_by_model.setdefault(
            model,
            {"provider": self.provider, "calls": 0, "input_tokens": 0, "output_tokens": 0},
        )
        entry["calls"] += 1
        entry["input_tokens"] += in_tok
        entry["output_tokens"] += out_tok

    def complete_json(self, cache_key: str, prompt: str) -> Optional[Dict[str, Any]]:
        if cache_key in self.cache:
            return self.cache[cache_key]
        if not self.live_llm or self.provider == "deterministic-local":
            return None

        if self.provider == "google" and self.gemini_key:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent?key={self.gemini_key}"
            )
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            usage = data.get("usageMetadata", {})
            self._record(
                self.model,
                int(usage.get("promptTokenCount", 0)),
                int(usage.get("candidatesTokenCount", 0)),
            )
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            self.cache[cache_key] = parsed
            return parsed

        if self.provider == "openai" and self.openai_key:
            url = "https://api.openai.com/v1/chat/completions"
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.openai_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            usage = data.get("usage", {})
            self._record(
                self.model,
                int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)),
            )
            text = data["choices"][0]["message"]["content"]
            parsed = json.loads(text)
            self.cache[cache_key] = parsed
            return parsed

        return None

    def save_cache(self) -> None:
        if self.cache_path and self.cache:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")

    def usage_summary(self) -> Dict[str, Any]:
        total_calls = sum(v["calls"] for v in self.calls_by_model.values())
        total_in = sum(v["input_tokens"] for v in self.calls_by_model.values())
        total_out = sum(v["output_tokens"] for v in self.calls_by_model.values())
        total_cost = 0.0
        for model, v in self.calls_by_model.items():
            pin, pout = self.PRICING_PER_1M.get(model, (0.0, 0.0))
            total_cost += (v["input_tokens"] / 1_000_000.0) * pin + (v["output_tokens"] / 1_000_000.0) * pout
        return {
            "provider": self.provider,
            "model": self.model,
            "calls_by_model": self.calls_by_model,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "estimated_cost_usd": total_cost,
        }
