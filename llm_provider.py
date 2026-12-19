"""Bounded multi-provider text generation for ENCEP coding and review agents."""
import json
import os
import random
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_ORDER = ("inferway", "gemini", "groq", "openrouter", "cloudflare")
REVIEW_ORDER = ("groq", "openrouter", "cloudflare", "gemini", "inferway")
DEFAULT_MODELS = {"inferway": "inferway/qwen3.8-27b-uncensored", "gemini": "gemini-3.5-flash-lite", "groq": "openai/gpt-oss-20b", "openrouter": "openrouter/free", "cloudflare": ""}
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
KEY_NAMES = {"inferway": "INFERWAY_API_KEY", "gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY", "cloudflare": "CLOUDFLARE_API_TOKEN"}

class ProviderError(RuntimeError):
    def __init__(self, provider, message, status=None, retryable=False):
        super().__init__(f"{provider}: {message}")
        self.provider, self.status, self.retryable = provider, status, retryable

def configured_providers(env=None, review=False, exclude_provider=None):
    env = os.environ if env is None else env
    setting = "ENCEP_REVIEW_PROVIDER_ORDER" if review else "ENCEP_PROVIDER_ORDER"
    default = REVIEW_ORDER if review else DEFAULT_ORDER
    requested = [x.strip().lower() for x in env.get(setting, ",".join(default)).split(",")]
    order = list(dict.fromkeys(x for x in requested if x in KEY_NAMES and x != (exclude_provider or "").strip().lower()))
    cf_model_keys = ("ENCEP_REVIEW_CLOUDFLARE_MODEL", "CLOUDFLARE_MODEL") if review else ("ENCEP_CLOUDFLARE_MODEL", "CLOUDFLARE_MODEL")
    return [name for name in order if env.get(KEY_NAMES[name], "").strip() and
            (name != "cloudflare" or (env.get("CLOUDFLARE_ACCOUNT_ID", "").strip() and any(env.get(k, "").strip() for k in cf_model_keys)))]

def model_for(provider, env=None, review=False):
    env = os.environ if env is None else env
    prefix = "ENCEP_REVIEW_" if review else "ENCEP_"
    specific = env.get(prefix + provider.upper() + "_MODEL", "").strip()
    if specific: return specific
    if provider == "gemini":
        return env.get("GEMINI_REVIEW_MODEL" if review else "GEMINI_MODEL", DEFAULT_MODELS[provider]).strip()
    return env.get(provider.upper() + "_MODEL", DEFAULT_MODELS[provider]).strip()

def extract_text(provider, payload):
    if not isinstance(payload, dict):
        raise ProviderError(provider, "response was not a JSON object")
    candidates = []
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message", {})
        if isinstance(message, dict): candidates.append(message.get("content"))
    result = payload.get("result")
    if isinstance(result, dict):
        candidates.extend(result.get(k) for k in ("response", "text", "output"))
    candidates.append(payload.get("response"))
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ProviderError(provider, "provider returned empty or missing generated text")

def _openai_request(provider, prompt, model, env, json_mode):
    if provider == "inferway":
        base = env.get("INFERWAY_BASE_URL", "https://api.inferway.ai/v1").strip().rstrip("/")
        url, key = f"{base}/chat/completions", env["INFERWAY_API_KEY"]
    elif provider == "groq": url, key = "https://api.groq.com/openai/v1/chat/completions", env["GROQ_API_KEY"]
    elif provider == "openrouter": url, key = "https://openrouter.ai/api/v1/chat/completions", env["OPENROUTER_API_KEY"]
    else:
        account = env["CLOUDFLARE_ACCOUNT_ID"].strip()
        url, key = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions", env["CLOUDFLARE_API_TOKEN"]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1,
            "max_tokens": int(env.get("ENCEP_MAX_OUTPUT_TOKENS", "12000"))}
    if json_mode: body["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if provider == "openrouter":
        headers["HTTP-Referer"] = env.get("OPENROUTER_SITE_URL", "https://github.com/denzumaru9/encep")
        headers["X-Title"] = "ENCEP Autonomous Engineering"
    req = Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urlopen(req, timeout=int(env.get("ENCEP_PROVIDER_TIMEOUT_SECONDS", "90"))) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise ProviderError(provider, f"HTTP {exc.code}: {detail}", exc.code, exc.code in RETRYABLE_STATUS) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ProviderError(provider, f"network error: {str(exc)[:800]}", retryable=True) from exc
    try: return extract_text(provider, json.loads(raw))
    except json.JSONDecodeError as exc: raise ProviderError(provider, f"invalid JSON response: {exc}") from exc

def _gemini_request(prompt, model, env, json_mode):
    try:
        from google import genai
    except ImportError as exc: raise ProviderError("gemini", "google-genai SDK is not installed") from exc
    try:
        client = genai.Client(api_key=env["GEMINI_API_KEY"])
        config = {"max_output_tokens": int(env.get("ENCEP_MAX_OUTPUT_TOKENS", "12000"))}
        if json_mode: config["response_mime_type"] = "application/json"
        response = client.models.generate_content(model=model, contents=prompt, config=config)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {str(exc)[:1000]}"
        upper = msg.upper()
        retryable = any(x in upper for x in ("429", "500", "502", "503", "504", "TIMEOUT", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
        raise ProviderError("gemini", msg, retryable=retryable) from exc
    text = (response.text or "").strip()
    if not text: raise ProviderError("gemini", "empty response")
    return text

def generate_text(prompt, *, json_mode=False, review=False, env=None, sleep=time.sleep, exclude_provider=None):
    env = os.environ if env is None else env
    providers = configured_providers(env, review=review, exclude_provider=exclude_provider)
    if not providers:
        role = "independent reviewer" if review else "coding agent"
        raise ProviderError("none", f"no eligible provider for {role}; configured coder provider is excluded when independent review is required")
    failures = []
    for provider in providers:
        model = model_for(provider, env, review=review)
        for attempt in range(2):
            try:
                print(f"LLM provider={provider} model={model} attempt={attempt + 1}/2")
                if provider == "gemini": return _gemini_request(prompt, model, env, json_mode), provider, model
                return _openai_request(provider, prompt, model, env, json_mode), provider, model
            except ProviderError as exc:
                failures.append(str(exc))
                if attempt == 0 and exc.retryable:
                    delay = min(2 ** attempt + random.random(), 3)
                    print(f"Transient {provider} failure; retrying once in {delay:.1f}s")
                    sleep(delay)
                    continue
                print(f"Provider {provider} unavailable; failover: {exc}")
                break
    raise ProviderError("all", "all eligible providers failed: " + " | ".join(failures)[-5000:])
