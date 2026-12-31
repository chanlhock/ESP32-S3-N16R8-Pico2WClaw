#######################################################################################
# Python program for tiny MicroPython based Autonomous AI Agent in ESP32 S3 
#
# Copyright (c) 2026 Bernard Chan
# chanlhock@gmail.com
#
# Date           Author          Notes
# 24/11/2026     Bernard Chan    Initial release
# 15/12/2026     Bernard Chan    Ported from RPi Pico 2 W to ESP32 S3 Super Mini
# 17/12/2026     Bernard Chan    Implemented Deekseek TTS for agent's LLM response
# 23/12/2026     Bernard Chan    Ported from ESP32 S3 Super Mini to ESP32-S3 N16R8
#
# Description: Standalone, dependency-light client for Ollama's OpenAI-compatible
#              /v1/chat/completions endpoint. Intended for MicroPython on the ESP32-S3
#              N16R8; the same module can be imported on a PC for a dry run..
#
#              Design notes
#              ------------
#              * Sends "reasoning_effort": "none" so qwen3 does not spend output 
#                tokens on chain-of-thought (Ollama 0.34.0 accepts this field on
#                /v1/chat/completions).
#              * Returns a normal dict instead of raising, so the caller can decide
#                whether to fall back to DeepSeek/Gemini.
#              * Parses tool arguments from the JSON string the API returns into
#                a dict, and keeps the raw string for diagnostics.
#              * Does not mutate the message list you pass in (chat_with_tools
#                does append tool-role messages; that is intentional and documented).
#
#              Normalised result
#              -----------------
#              {
#                 "ok": bool,
#                 "content": str,             # message.content ("" when only tool_calls)
#                 "tool_calls": [ {id, name, arguments(dict), raw_arguments} ],
#                 "usage": {...},             # prompt/completion/total tokens
#                 "reasoning": str,           # non-empty => thinking was NOT disabled
#                 "model": str,
#                 "error": str or None,
#                 "raw": dict
#               }
# 
#               Settings
#               --------
#               Defaults can be overridden per call, or by editing this file,
#              or (later) by adding LLM_OLLAMA_* keys to config.py -- the module
#              picks those up if present and otherwise uses the defaults below.
#              The test program also overrides them explicitly.
#
# ollama_local_llm.py is licensed under the GNU General Public License v3.0
# Permissions of this strong copyleft license are conditioned on making
# available complete source code of licensed works and modifications,
# which include larger works using a licensed work, under the same
# license. Copyright and license notices must be preserved. Contributors
# provide an express grant of patent rights.
#######################################################################################
import json
import time

try:
    import urequests as _http
except ImportError:  # PC dry run
    import requests as _http

try:
    import config as _config
except Exception:
    _config = None


def _setting(name, default):
    if _config is None:
        return default
    return getattr(_config, name, default)


# Ollama.app is bound to 127.0.0.1 only; ollama_lan_proxy.py exposes the
# same server on the LAN at port 11435. Point this at 11434 instead if you
# run Ollama directly with OLLAMA_HOST=0.0.0.0:11434.
BASE_URL = _setting("LLM_OLLAMA_BASE_URL", "http://192.168.0.16:11435/v1")
MODEL = _setting("LLM_OLLAMA_MODEL", "qwen3:1.7b")
TIMEOUT_S = _setting("LLM_OLLAMA_TIMEOUT_S", 180)
MAX_TOKENS = _setting("LLM_OLLAMA_MAX_TOKENS",
                      _setting("MAX_RESPONSE_TOKENS", 512))
MAX_CONTEXT_TOKENS = _setting("LLM_OLLAMA_MAX_CONTEXT_TOKENS",
                             _setting("MAX_CONTEXT_TOKENS", 4000))
TEMPERATURE = _setting("LLM_OLLAMA_TEMPERATURE", 0.6)
REASONING_EFFORT = _setting("LLM_OLLAMA_REASONING_EFFORT", "none")

# Some local servers/models return an empty completion once (often on the
# first tool-calling request after a period of inactivity) instead of a tool
# call or an answer. Retry that exact request a few times rather than
# returning an empty turn to the caller. Only applies when tools are present.
RETRY_EMPTY = _setting("LLM_OLLAMA_RETRY_EMPTY", True)
RETRY_ATTEMPTS = _setting("LLM_OLLAMA_RETRY_ATTEMPTS", 3)
RETRY_PAUSE_S = _setting("LLM_OLLAMA_RETRY_PAUSE_S", 1)


def _fail(msg, **extra):
    out = {
        "ok": False,
        "content": "",
        "tool_calls": [],
        "usage": {},
        "reasoning": "",
        "model": MODEL,
        "error": msg,
        "raw": {},
    }
    out.update(extra)
    return out


def _parse_arguments(raw):
    """Ollama may return arguments as a JSON string (OpenAI style) or dict."""
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if not isinstance(raw, str):
        return {"value": raw}
    try:
        parsed = json.loads(raw)
    except Exception:
        return {"__raw__": raw}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def _chat_once(messages, tools=None, tool_choice="auto", model=None, base_url=None,
         max_tokens=None, temperature=None, timeout_s=None,
         max_context_tokens=None, reasoning_effort=REASONING_EFFORT):
    """Single chat-completions round trip (no retry).

    messages: list of {"role": ..., "content": ...} (tool messages may be
              included; this function never edits the list).
    tools:    optional OpenAI-style tool list; enables tool_choice.
    max_context_tokens: Ollama context window (options.num_ctx); defaults to
              MAX_CONTEXT_TOKENS so the local model matches the existing
              4000-token budget used by the DeepSeek/Gemini paths.
    Returns the normalised result dict (see module docstring).
    """
    payload = {
        "model": model or MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS if max_tokens is None else max_tokens,
        "temperature": TEMPERATURE if temperature is None else temperature,
    }
    if max_context_tokens is None:
        max_context_tokens = MAX_CONTEXT_TOKENS
    if max_context_tokens:
        payload["options"] = {"num_ctx": int(max_context_tokens)}
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"

    url = (base_url or BASE_URL).rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": "Bearer local"}

    try:
        resp = _http.post(url, headers=headers, json=payload,
                          timeout=timeout_s or TIMEOUT_S)
    except Exception as e:
        return _fail("network error: %s" % e)

    status = 0
    body = ""
    try:
        status = resp.status_code
        body = resp.text or ""
    except Exception:
        pass
    finally:
        try:
            resp.close()
        except Exception:
            pass

    data = {}
    if body:
        try:
            data = json.loads(body)
        except Exception:
            data = {}

    if status != 200 or (isinstance(data, dict) and data.get("error")):
        err = None
        if isinstance(data, dict):
            err = data.get("error")
        if isinstance(err, dict):
            err = err.get("message") or err.get("error") or str(err)
        if not err:
            err = body[:300] or ("HTTP %s" % status)
        return _fail("HTTP %s: %s" % (status, err))

    if not isinstance(data, dict) or not data.get("choices"):
        return _fail("unexpected response (no choices): %s" % body[:300])

    msg = data["choices"][0].get("message") or {}
    content = msg.get("content") or ""

    tool_calls = []
    for tc in (msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        tool_calls.append({
            "id": tc.get("id", ""),
            "name": fn.get("name", ""),
            "arguments": _parse_arguments(raw_args),
            "raw_arguments": raw_args,
        })

    return {
        "ok": True,
        "content": content,
        "tool_calls": tool_calls,
        "usage": data.get("usage") or {},
        "reasoning": msg.get("reasoning") or msg.get("thinking") or "",
        "model": data.get("model") or payload["model"],
        "error": None,
        "raw": data,
    }


def chat(messages, tools=None, tool_choice="auto", model=None, base_url=None,
         max_tokens=None, temperature=None, timeout_s=None,
         max_context_tokens=None, reasoning_effort=REASONING_EFFORT,
         retry_empty=None, retry_attempts=None, retry_pause_s=None):
    """Chat-completions round trip with a retry for empty tool responses.

    When ``tools`` is supplied and the model returns neither a tool call nor
    any text, the exact request is retried (default 3 attempts, 1 s apart).
    This covers the intermittent first-request-empty case seen with local
    qwen3:1.7b servers; legitimate non-empty answers and non-tool calls pass
    through immediately. Set retry_empty=False or retry_attempts=1 to disable.
    """
    if retry_empty is None:
        retry_empty = RETRY_EMPTY
    if retry_attempts is None:
        retry_attempts = RETRY_ATTEMPTS
    if retry_pause_s is None:
        retry_pause_s = RETRY_PAUSE_S
    attempts = max(1, int(retry_attempts)) if (tools and retry_empty) else 1
    last = None
    for i in range(attempts):
        last = _chat_once(messages, tools=tools, tool_choice=tool_choice,
                          model=model, base_url=base_url,
                          max_tokens=max_tokens, temperature=temperature,
                          timeout_s=timeout_s,
                          max_context_tokens=max_context_tokens,
                          reasoning_effort=reasoning_effort)
        if last.get("ok") and (last.get("tool_calls") or last.get("content")):
            return last
        if i < attempts - 1:
            time.sleep(retry_pause_s)
    return last


def chat_with_tools(messages, tools, executor, max_rounds=None, tool_log=None,
                    max_tokens=None, temperature=None,
                    max_context_tokens=None, **kwargs):
    """Run up to max_rounds tool rounds, then ask for a final answer without tools.

    messages is mutated: after each round an assistant message carrying the
    tool_calls is appended, followed by one tool message per call (with the
    matching tool_call_id), so the next request is a valid multi-turn transcript.
    executor(name, arguments_dict) -> string result.
    tool_log, if given, receives every tool call executed.

    max_rounds defaults to config.TOOL_CALL_MAX_ROUNDS (4), matching the
    original Pico2WClaw loop. max_context_tokens defaults to
    MAX_CONTEXT_TOKENS (4000), matching the DeepSeek/Gemini context budget.
    """
    if max_rounds is None:
        max_rounds = _setting("TOOL_CALL_MAX_ROUNDS", 4)
    if max_tokens is None:
        max_tokens = MAX_TOKENS
    if temperature is None:
        temperature = TEMPERATURE
    if max_context_tokens is None:
        max_context_tokens = MAX_CONTEXT_TOKENS
    rounds = 0
    tool_calls = []
    while rounds < max_rounds:
        rounds += 1
        result = chat(messages, tools=tools, max_tokens=max_tokens,
                     temperature=temperature,
                     max_context_tokens=max_context_tokens, **kwargs)
        if not result.get("ok"):
            result["rounds"] = rounds
            result["tool_calls"] = tool_calls
            return result
        if not result.get("tool_calls"):
            result["rounds"] = rounds
            result["tool_calls"] = tool_calls
            return result

        # Keep the assistant's tool call in the history: OpenAI/Ollama
        # expect an assistant message with tool_calls before the tool result.
        tool_ids = [tc.get("id") or ("call_%d" % (i + 1))
                    for i, tc in enumerate(result["tool_calls"])]
        assistant = {"role": "assistant", "content": result.get("content") or ""}
        if result.get("tool_calls"):
            assistant["tool_calls"] = [
                {
                    "id": tool_ids[i],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc.get("arguments") or {}),
                    },
                }
                for i, tc in enumerate(result["tool_calls"])
            ]
        messages.append(assistant)
        for i, tc in enumerate(result["tool_calls"]):
            tool_calls.append(tc)
            if tool_log is not None:
                tool_log.append(tc)
            try:
                output = executor(tc["name"], tc["arguments"])
            except Exception as e:
                output = "Error: %s" % e
            messages.append({
                "role": "tool",
                "tool_call_id": tool_ids[i],
                "content": str(output),
            })

    # Rounds exhausted: same conversation, no tools, force a final answer.
    result = chat(messages, tools=None, max_tokens=max_tokens,
                 temperature=temperature,
                 max_context_tokens=max_context_tokens, **kwargs)
    result["rounds"] = rounds
    result["tool_calls"] = tool_calls
    return result