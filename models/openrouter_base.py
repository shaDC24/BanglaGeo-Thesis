"""
Shared adapter for models served through the OpenRouter Chat Completions API.

Nothing runs locally: no torch, no transformers, no GPU. load_model() only
opens an HTTP session, and run_inference() sends one request per row. That
keeps the ModelAdapter contract (see models/base.py), so common/runner.py
needs no changes.

Adding another OpenRouter model = one small file that subclasses
OpenRouterAdapter and sets MODEL_ID + MAX_NEW_TOKENS_BY_PROMPT (see
models/gpt_luna_6.py), plus one line in models/registry.py.

Environment:
    OPENROUTER_API_KEY        required (environment, or a line in CODE_BASE/.env)
    OPENROUTER_BASE_URL       optional, default https://openrouter.ai/api/v1
                              (EU in-region routing: https://eu.openrouter.ai/api/v1)
"""

import base64
import io
import os
import random
import time

from models.base import ModelAdapter

# Statuses that are worth retrying: rate limit, upstream / gateway failures.
# Failed generations (502) are not billed by OpenRouter.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}

# Statuses that will never succeed on retry -- fail with a clear message.
_FATAL_HINTS = {
    400: "bad request or a parameter this model does not support",
    401: "missing or invalid OPENROUTER_API_KEY",
    402: "insufficient OpenRouter credits",
    403: "spend limit reached, key disabled, or access blocked",
    404: "unknown model id, or no provider can serve this request "
         "(check MODEL_ID and PROVIDER_ORDER)",
}

_ENV_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


def _openrouter_key():
    """OPENROUTER_API_KEY from the environment, else from CODE_BASE/.env."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key or not os.path.isfile(_ENV_FILE):
        return key
    with open(_ENV_FILE, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if key:
        os.environ["OPENROUTER_API_KEY"] = key
    return key


class OpenRouterError(RuntimeError):
    pass


class OpenRouterAdapter(ModelAdapter):
    # --- set by each subclass -------------------------------------------
    MODEL_ID: str = ""

    # --- API model: nothing to quantize, no GPU stack -------------------
    QUANT_MODE = None                 # common/deps.py then skips bitsandbytes/accelerate
    REQUIRED_MODULES = ("requests",)
    RECOMMENDED_MODULES = ("PIL",)    # only needed for visual_problem images

    # --- request settings (override per model if needed) ----------------
    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
    # Fixed seed for reproducibility. API decoding is still not guaranteed to
    # be bit-for-bit deterministic -- report this in the paper.
    SEED = 42
    # Sampling temperature. None = do not send it (some reasoning models
    # reject the parameter with a 400).
    TEMPERATURE = None
    # OpenRouter `reasoning` object, e.g. {"effort": "medium"}. None = omit.
    REASONING = None
    # Pin providers so every row is served by the same backend.
    # Empty tuple = let OpenRouter route freely.
    PROVIDER_ORDER = ()
    ALLOW_PROVIDER_FALLBACKS = True

    # --- networking ------------------------------------------------------
    REQUEST_TIMEOUT_S = 600           # long reasoning generations can be slow
    MAX_RETRIES = 6
    BACKOFF_BASE_S = 2.0
    BACKOFF_MAX_S = 60.0
    # Optional pause between successful calls (seconds) to stay under rate limits.
    MIN_INTERVAL_S = 0.0

    #: set by run_inference on every call
    last_n_new_tokens = None
    #: extra info about the last call, handy for debugging
    last_response_meta = None

    # ------------------------------------------------------------------
    # ModelAdapter interface
    # ------------------------------------------------------------------
    def load_model(self):
        """Returns (session, None) -- the runner treats these as (model, processor)."""
        import requests

        if not self.MODEL_ID:
            raise OpenRouterError(f"{type(self).__name__}.MODEL_ID is not set")
        key = _openrouter_key()
        if not key or key == "your_openrouter_key_here":
            raise OpenRouterError(
                "OPENROUTER_API_KEY is not set. Create a key at "
                "https://openrouter.ai/settings/keys and put this line in .env:\n"
                "    OPENROUTER_API_KEY=sk-or-...")

        session = requests.Session()
        session.headers.update({
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            # Optional attribution headers recognised by OpenRouter.
            "X-Title": "BanglaGeo evaluation",
        })
        base_url = os.environ.get("OPENROUTER_BASE_URL", self.DEFAULT_BASE_URL)
        session.openrouter_url = base_url.rstrip("/") + "/chat/completions"
        self._last_call_t = 0.0
        print(f"  [openrouter] model={self.MODEL_ID}  url={session.openrouter_url}  "
              f"reasoning={self.REASONING}  provider={list(self.PROVIDER_ORDER) or 'auto'}",
              flush=True)
        return session, None

    def run_inference(self, model, processor, messages, max_new_tokens):
        session = model
        body = self.build_request(messages, max_new_tokens)
        data = self._post_with_retries(session, body)
        return self.parse_response(data)

    # ------------------------------------------------------------------
    # request / response mapping (override in a subclass if a model differs)
    # ------------------------------------------------------------------
    def build_request(self, messages, max_new_tokens):
        body = {
            "model": self.MODEL_ID,
            "messages": self.to_openai_messages(messages),
            # max_tokens covers reasoning + visible answer for reasoning models,
            # so n_new_tokens >= max_new_tokens still means "truncated".
            "max_tokens": int(max_new_tokens),
            "seed": self.SEED,
            "usage": {"include": True},     # adds usage.cost (USD) to the response
        }
        if self.TEMPERATURE is not None:
            body["temperature"] = self.TEMPERATURE
        if self.REASONING:
            body["reasoning"] = dict(self.REASONING)
        if self.PROVIDER_ORDER:
            body["provider"] = {
                "order": list(self.PROVIDER_ORDER),
                "allow_fallbacks": self.ALLOW_PROVIDER_FALLBACKS,
            }
        return body

    def parse_response(self, data):
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):          # some providers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        reasoning = message.get("reasoning") or ""

        usage = data.get("usage") or {}
        self.last_n_new_tokens = usage.get("completion_tokens")
        # finish_reason "length" with no usage info -> still flag as truncated.
        if self.last_n_new_tokens is None and choice.get("finish_reason") == "length":
            self.last_n_new_tokens = 10 ** 9
        self.last_response_meta = {
            "id": data.get("id"),
            "provider": data.get("provider"),
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
        }
        _log_usage(self.MODEL_ID, data, choice, usage)

        # The runner splits <think>...</think> into the thinking_trace column
        # when IS_THINKING_MODEL is True.
        if self.IS_THINKING_MODEL and reasoning:
            return f"<think>{reasoning}</think>\n{content}"
        return content

    @staticmethod
    def to_openai_messages(messages):
        """Convert the repo's message format (common/prompts.build_messages)
        into OpenAI chat format. Images (PIL) become base64 PNG data URLs."""
        converted = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                converted.append({"role": msg["role"], "content": content})
                continue
            parts = []
            for item in content:
                kind = item.get("type")
                if kind == "text":
                    parts.append({"type": "text", "text": item["text"]})
                elif kind == "image":
                    parts.append({"type": "image_url",
                                  "image_url": {"url": _pil_to_data_url(item["image"])}})
                else:
                    raise ValueError(f"unsupported content type {kind!r}")
            converted.append({"role": msg["role"], "content": parts})
        return converted

    # ------------------------------------------------------------------
    # HTTP with retries
    # ------------------------------------------------------------------
    def _post_with_retries(self, session, body):
        import requests

        if self.MIN_INTERVAL_S:
            wait = self.MIN_INTERVAL_S - (time.time() - self._last_call_t)
            if wait > 0:
                time.sleep(wait)

        last_problem = None
        for attempt in range(self.MAX_RETRIES + 1):
            if attempt:
                delay = min(self.BACKOFF_MAX_S, self.BACKOFF_BASE_S * 2 ** (attempt - 1))
                delay *= 0.5 + random.random()          # jitter
                print(f"  [openrouter] retry {attempt}/{self.MAX_RETRIES} in "
                      f"{delay:.1f}s ({last_problem})", flush=True)
                time.sleep(delay)
            try:
                resp = session.post(session.openrouter_url, json=body,
                                    timeout=self.REQUEST_TIMEOUT_S)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_problem = f"{type(exc).__name__}"
                continue

            if resp.status_code in _RETRYABLE_STATUS:
                last_problem = f"HTTP {resp.status_code}: {_error_message(resp)}"
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    time.sleep(min(int(retry_after), self.BACKOFF_MAX_S))
                continue
            if resp.status_code != 200:
                hint = _FATAL_HINTS.get(resp.status_code, "")
                raise OpenRouterError(
                    f"HTTP {resp.status_code} ({hint}): {_error_message(resp)}")

            try:
                data = resp.json()
            except ValueError:
                last_problem = "non-JSON response body"
                continue
            # OpenRouter can return HTTP 200 with an error object (e.g. the
            # provider failed mid-stream). Treat it like a retryable failure.
            if data.get("error") or not data.get("choices"):
                last_problem = f"error in body: {data.get('error') or 'no choices'}"
                continue
            self._last_call_t = time.time()
            return data

        raise OpenRouterError(f"gave up after {self.MAX_RETRIES} retries: {last_problem}")


def _log_usage(model_id, data, choice, usage):
    """Append one line per call to $OPENROUTER_USAGE_LOG (a CSV path), if set.
    scripts/run_api_full.py sets it per job, so parallel jobs never share a file."""
    path = os.environ.get("OPENROUTER_USAGE_LOG", "").strip()
    if not path:
        return
    import csv
    details = usage.get("completion_tokens_details") or {}
    row = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": data.get("model") or model_id,
        "provider": data.get("provider") or "",
        "prompt_tokens": usage.get("prompt_tokens", ""),
        "completion_tokens": usage.get("completion_tokens", ""),
        "reasoning_tokens": details.get("reasoning_tokens", ""),
        "cost_usd": usage.get("cost", ""),
        "finish_reason": choice.get("finish_reason") or "",
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.isfile(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _pil_to_data_url(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _error_message(resp):
    try:
        err = resp.json().get("error", {})
        return str(err.get("message") or err)[:500]
    except ValueError:
        return resp.text[:500]
