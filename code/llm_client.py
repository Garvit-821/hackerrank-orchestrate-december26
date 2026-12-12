import base64
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class LLMClient:
    """
    Thread-safe stdlib-only LLM client with response caching, multimodal media
    inspection on cache misses, multi-turn function calling, and token/cost tracking.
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
        self._lock = threading.Lock()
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
        with self._lock:
            entry = self.calls_by_model.setdefault(
                model,
                {"provider": self.provider, "calls": 0, "input_tokens": 0, "output_tokens": 0},
            )
            entry["calls"] += 1
            entry["input_tokens"] += in_tok
            entry["output_tokens"] += out_tok

    def _post_with_retry(self, req: urllib.request.Request, retries: int = 3) -> Dict[str, Any]:
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(0.5 * (2 ** attempt))
        return {}

    def complete_json(self, cache_key: str, prompt: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if cache_key in self.cache:
                return self.cache[cache_key]
        if not self.live_llm or self.provider == "deterministic-local":
            return None

        parsed: Optional[Dict[str, Any]] = None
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
            data = self._post_with_retry(req)
            usage = data.get("usageMetadata", {})
            self._record(
                self.model,
                int(usage.get("promptTokenCount", 0)),
                int(usage.get("candidatesTokenCount", 0)),
            )
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)

        elif self.provider == "openai" and self.openai_key:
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
            data = self._post_with_retry(req)
            usage = data.get("usage", {})
            self._record(
                self.model,
                int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)),
            )
            text = data["choices"][0]["message"]["content"]
            parsed = json.loads(text)

        if parsed is not None:
            with self._lock:
                self.cache[cache_key] = parsed
        return parsed

    def inspect_media_live(
        self, media_rel_path: str, dataset_dir: str = "dataset"
    ) -> Optional[Dict[str, Any]]:
        """Inspect an unseen image or video creative via multimodal API on cache miss."""
        if not self.live_llm or self.provider == "deterministic-local":
            return None
        cache_key = f"media::{media_rel_path}"
        with self._lock:
            if cache_key in self.cache:
                return self.cache[cache_key]

        full_path = Path(dataset_dir) / media_rel_path
        if not full_path.exists():
            return None

        raw_bytes = full_path.read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        ext = full_path.suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png" if ext == ".png" else "video/mp4"
        prompt = (
            "Inspect this ad creative asset and return JSON with keys: "
            "media_type ('image'|'video'), visual_summary (concise factual description), "
            "and tags (list of concise snake_case tags describing visible text, product, color, and layout)."
        )

        parsed: Optional[Dict[str, Any]] = None
        if self.provider == "google" and self.gemini_key:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent?key={self.gemini_key}"
            )
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"inline_data": {"mime_type": mime, "data": b64}},
                            {"text": prompt},
                        ]
                    }
                ],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            data = self._post_with_retry(req)
            usage = data.get("usageMetadata", {})
            self._record(
                self.model,
                int(usage.get("promptTokenCount", 0)),
                int(usage.get("candidatesTokenCount", 0)),
            )
            parsed = json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
        elif self.provider == "openai" and self.openai_key and mime.startswith("image/"):
            url = "https://api.openai.com/v1/chat/completions"
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        ],
                    }
                ],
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
            data = self._post_with_retry(req)
            usage = data.get("usage", {})
            self._record(
                self.model,
                int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)),
            )
            parsed = json.loads(data["choices"][0]["message"]["content"])

        if parsed is not None:
            with self._lock:
                self.cache[cache_key] = parsed
        return parsed

    def complete_with_tools(
        self,
        cache_key: str,
        system_prompt: str,
        user_prompt: str,
        tool_schemas: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Any],
        max_turns: int = 6,
    ) -> Optional[Dict[str, Any]]:
        """Multi-turn function-calling loop over TOOL_SCHEMAS when --live-llm is enabled."""
        with self._lock:
            if cache_key in self.cache:
                return self.cache[cache_key]
        if not self.live_llm or self.provider == "deterministic-local":
            return None

        if self.provider == "openai" and self.openai_key:
            url = "https://api.openai.com/v1/chat/completions"
            tools_param = [
                {
                    "type": "function",
                    "function": {
                        "name": s["name"],
                        "description": s["description"],
                        "parameters": s["parameters"],
                    },
                }
                for s in tool_schemas
            ]
            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            for _ in range(max_turns):
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools_param,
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
                data = self._post_with_retry(req)
                usage = data.get("usage", {})
                self._record(
                    self.model,
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
                msg = data["choices"][0]["message"]
                messages.append(msg)
                tcalls = msg.get("tool_calls") or []
                if not tcalls:
                    parsed = json.loads(msg.get("content") or "{}")
                    with self._lock:
                        self.cache[cache_key] = parsed
                    return parsed
                for tc in tcalls:
                    fn_name = tc["function"]["name"]
                    fn_args = json.loads(tc["function"].get("arguments") or "{}")
                    res = tool_executor(fn_name, fn_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(res, default=str)[:8000],
                        }
                    )
        elif self.provider == "google" and self.gemini_key:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent?key={self.gemini_key}"
            )
            contents: List[Dict[str, Any]] = [
                {"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}
            ]
            tools_param = [{"functionDeclarations": tool_schemas}]
            for _ in range(max_turns):
                payload = {
                    "contents": contents,
                    "tools": tools_param,
                    "generationConfig": {"temperature": 0.0},
                }
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                data = self._post_with_retry(req)
                usage = data.get("usageMetadata", {})
                self._record(
                    self.model,
                    int(usage.get("promptTokenCount", 0)),
                    int(usage.get("candidatesTokenCount", 0)),
                )
                cand_content = data["candidates"][0]["content"]
                contents.append(cand_content)
                parts = cand_content.get("parts", [])
                fcalls = [p["functionCall"] for p in parts if "functionCall" in p]
                if not fcalls:
                    txt = "".join(p.get("text", "") for p in parts).strip()
                    if txt.startswith("```"):
                        txt = txt.strip("`").lstrip("json").strip()
                    parsed = json.loads(txt or "{}")
                    with self._lock:
                        self.cache[cache_key] = parsed
                    return parsed
                resp_parts = []
                for fc in fcalls:
                    res = tool_executor(fc["name"], fc.get("args") or {})
                    resp_parts.append(
                        {
                            "functionResponse": {
                                "name": fc["name"],
                                "response": {"result": res},
                            }
                        }
                    )
                contents.append({"role": "user", "parts": resp_parts})
        return None

    def save_cache(self) -> None:
        with self._lock:
            if self.cache_path and self.cache:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")

    def usage_summary(self) -> Dict[str, Any]:
        with self._lock:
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
                "calls_by_model": dict(self.calls_by_model),
                "total_calls": total_calls,
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "estimated_cost_usd": total_cost,
            }
