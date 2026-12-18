# SPDX-License-Identifier: Apache-2.0
# Portions: Copyright Mistral AI (Apache-2.0) — a port of mistral_common 2.0.0rc1 (the wheel's sha256 84121c13…): the
# OpenAI → Mistral request conversion (protocol/instruct/{messages,chunk,tool_calls,request,converters}.py from_openai),
# the v15 request normalizer (protocol/instruct/normalize.py InstructRequestNormalizerV15), the v15 validator in test mode
# (protocol/instruct/validator.py MistralRequestValidatorV15, as vLLM's MistralTokenizer runs it) and the v15 instruct
# encoder (tokens/tokenizers/instruct.py InstructTokenizerV15 and its bases); see NOTICE.
"""Mistral 5's chat encoding (tekken v15, no Jinja template): an OpenAI chat request → the prompt as runs — an int is a
control token's id, a str one text piece that the tokenizer encodes on its own (encode_ordinary: never a special id; the
encoder tokenizes each piece separately, never joined), an Image a picture's place (its [IMG] / [IMG_BREAK] / [IMG_END]
block, sized when the picture is decoded). The same ids as mistral_common's MistralTokenizer.encode_chat_completion(
ChatCompletionRequest.from_openai(messages, tools, continue_final_message, reasoning_effort=…)) — vLLM's
`--tokenizer-mode mistral` path — for every request it accepts; the requests it refuses are refused here too (ValueError,
a 400), except that a tool's parameter schema is not checked as a Draft 7 JSON schema (mistral_common's jsonschema check).

The prompt (v15): <s>, then each message in order — system: [SYSTEM_PROMPT]text[/SYSTEM_PROMPT]; the FIRST user message
is preceded by [AVAILABLE_TOOLS]json(tools)[/AVAILABLE_TOOLS] (when tools are given) and [MODEL_SETTINGS]{"reasoning_effort":
"…"}[/MODEL_SETTINGS] (always: the effort is low / high / max, default high); user: [INST]content[/INST]; assistant:
[THINK]reasoning[/THINK]content then [TOOL_CALLS]name[ARGS]{json} per call, </s> (none when it is the continued prefix);
tool: [TOOL_RESULTS]content[/TOOL_RESULTS] (results in the order of the calls). No generation prompt."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

BOS, EOS = "<s>", "</s>"
INST, INST_END = "[INST]", "[/INST]"
TOOLS, TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
RESULTS, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
CALLS, ARGS = "[TOOL_CALLS]", "[ARGS]"
SYSTEM, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
THINK, THINK_END = "[THINK]", "[/THINK]"
SETTINGS, SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
IMG, IMG_BREAK, IMG_END = "[IMG]", "[IMG_BREAK]", "[IMG_END]"

EFFORTS = ("low", "high", "max")  # tekken.json model_settings_builder.reasoning_effort.values (default "high")
_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_NAME_ERR = "Function name must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64."


class EncodeError(ValueError):
    """mistral_common refuses the request (its InvalidRequest / InvalidMessageStructure / … exceptions, AssertionError,
    pydantic ValidationError: vLLM answers 400)."""


@dataclass(frozen=True)
class Image:
    """a picture's place in the prompt: the request's image part (media.py decodes it, sizes the block)"""
    part: dict


# ---- OpenAI → messages (from_openai) ---------------------------------------------------------------------------------
# a message: {"role", "content": None | str | [chunk], "tool_calls": [...] | None, "tool_call_id", "name", "prefix"};
# a chunk: ("text", str) / ("think", str, closed) / ("image", part)
_ALLOWED = {"user": ("text", "image"), "system": ("text", "think"), "assistant": ("text", "think"),
            "tool": ("text", "image")}


def _chunk(c):
    """_convert_openai_content_chunks"""
    if not isinstance(c, dict):
        raise EncodeError(f"Content chunk must be a mapping, got {type(c).__name__}.")
    t = c.get("type")
    if t is None:
        raise EncodeError("Content chunk must have a type field.")
    if t == "text":
        if not isinstance(c.get("text"), str):
            raise EncodeError("a text chunk needs a string `text`")
        return ("text", c["text"])
    if t == "image_url":
        if "image_url" not in c:
            raise EncodeError("image_url must be provided for image_url chunks.")
        u = c["image_url"]
        if not (isinstance(u, str) or isinstance(u, dict) and isinstance(u.get("url"), str)):
            raise EncodeError("image_url must be a string or an object with a string url")
        return ("image", c)
    if t == "image":
        if not isinstance(c.get("image"), (str, bytes)):
            raise EncodeError("an image chunk needs `image` (base64)")
        return ("image", c)
    if t == "thinking":
        if not isinstance(c.get("thinking"), str) or not isinstance(c.get("closed", True), bool):
            raise EncodeError("a thinking chunk needs a string `thinking` (and a boolean `closed`)")
        return ("think", c["thinking"], c.get("closed", True))
    if t in ("input_audio", "audio_url"):
        raise EncodeError(f"content chunk type {t!r} is not supported by this model (no audio)")
    raise EncodeError(f"Unknown content chunk type: {t}")


def _content(role, raw):
    if raw is None or isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        raise EncodeError(f"Unknown content type: {type(raw)}")
    out = [_chunk(c) for c in raw]
    bad = sorted({k[0] for k in out if k[0] not in _ALLOWED[role]})
    if bad:
        raise EncodeError(f"{role} messages do not take {', '.join(bad)} content chunks")
    return out


def _call(tc):
    """ToolCall.from_openai: id default "null"; arguments a string, an object (json.dumps — ASCII), null → "{}" """
    if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
        raise EncodeError("each tool call needs a function object")
    if tc.get("type", "function") != "function":
        raise EncodeError("tool calls must be of type function")
    f = tc["function"]
    if not isinstance(f.get("name"), str):
        raise EncodeError("a tool call needs function.name")
    a = f.get("arguments")
    if isinstance(a, dict):
        a = json.dumps(a)
    elif a is None:
        a = "{}"
    elif not isinstance(a, str):
        raise EncodeError("tool call arguments must be a string or an object")
    i = tc.get("id", "null")
    if not isinstance(i, str):
        raise EncodeError("a tool call id must be a string")
    return {"id": i, "name": f["name"], "arguments": a}


def convert_messages(messages, continue_final=False):
    """ChatCompletionRequest.from_openai's messages (convert_openai_messages, _map_continue_final_message)"""
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise EncodeError("each message must be an object")
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role in ("user", "system"):
            if "content" not in m:
                raise EncodeError(f"content must be provided for {role} messages.")
            c = _content(role, m["content"])
            if c is None:
                raise EncodeError(f"{role} message content must be a string or a list of chunks")
            out.append({"role": role, "content": c})
        elif role == "assistant":
            calls = m.get("tool_calls")
            if calls is not None and not isinstance(calls, list):
                raise ValueError(f"tool_calls must be a list, got {type(calls)}")
            calls = [_call(tc) for tc in calls] if calls is not None else None
            c = _content(role, m.get("content"))
            rc, r = m.get("reasoning_content"), m.get("reasoning")
            if rc is not None and r is not None and rc != r:
                raise EncodeError("`reasoning_content` and `reasoning` should be equal.")
            think = r if r is not None else rc
            if think is not None and not isinstance(think, str):
                raise EncodeError("reasoning must be a string")
            if think:
                if isinstance(c, list) and any(k[0] == "think" for k in c):
                    raise EncodeError("Message cannot have both thinking chunks in `content` and a top-level "
                                      "`reasoning` or `reasoning_content` field.")
                k = ("think", think, True)
                c = [k, ("text", c)] if isinstance(c, str) else [k] if c is None else [k] + c
            out.append({"role": "assistant", "content": c, "tool_calls": calls, "prefix": False})
        elif role == "tool":
            if "tool_call_id" not in m:
                raise EncodeError("tool_call_id must be provided for tool messages.")
            if "content" not in m:
                raise EncodeError("content must be provided for tool messages.")
            c = _content(role, m["content"])
            if c is None:
                raise EncodeError("tool message content must be a string or a list of chunks")
            tid, name = m["tool_call_id"], m.get("name")
            if tid is not None and not isinstance(tid, str) or name is not None and not isinstance(name, str):
                raise EncodeError("tool_call_id and name must be strings")
            out.append({"role": "tool", "content": c, "tool_call_id": tid, "name": name})
        else:
            raise EncodeError(f"Unknown message role: {m.get('role')}")
    if continue_final:
        if not out or out[-1]["role"] != "assistant":
            raise EncodeError("continue_final_message=True requires final message to be an assistant.")
        out[-1]["prefix"] = True
    return out


def convert_tools(tools):
    """Tool.from_openai: {"type": "function", "function": {name, description ("" for null), parameters ({} for null)}}
    — the encoder dumps it with strict left out, other keys dropped"""
    out = []
    for t in tools or ():
        if not isinstance(t, dict) or t.get("type", "function") != "function" or not isinstance(t.get("function"), dict):
            raise EncodeError("each tool must be {\"type\": \"function\", \"function\": {...}}")
        f = t["function"]
        name, desc, par = f.get("name"), f.get("description"), f.get("parameters")
        desc = "" if desc is None else desc
        par = {} if par is None else par
        if not isinstance(name, str) or not isinstance(desc, str) or not isinstance(par, dict):
            raise EncodeError("a tool's function needs a string name, a string description and an object parameters")
        out.append({"type": "function", "function": {"name": name, "description": desc, "parameters": par}})
    return out


# ---- normalizer (InstructRequestNormalizerV15) -------------------------------------------------------------------------
MSG_JOIN, CHUNK_JOIN = "\n\n", ""  # _msg_join_str, v15 _chunk_join_str


def aggregate(contents):
    """_aggregate_content_chunks_impl: the contents of consecutive messages (or one message) → a string when only
    text, else chunks with each text run merged"""
    out, cur = [], []

    def flush():
        if cur:
            out.append(("text", "".join(cur)))
            cur.clear()
    for c in contents:
        sep = bool(cur)
        if not c:
            continue
        if isinstance(c, str):
            cur.append((MSG_JOIN if sep else "") + c)
            continue
        for k in c:
            if k[0] == "text":
                if not k[1]:
                    continue
                cur.append(k[1] if not cur else (MSG_JOIN if sep else CHUNK_JOIN) + k[1])
                sep = False
            else:
                flush()
                out.append(k)
    if not out:
        return "".join(cur)
    flush()
    return out


def _norm_json(s):
    """_normalize_json_content"""
    if not s:
        return "{}"
    try:
        return json.dumps(json.loads(s), ensure_ascii=False)
    except (ValueError, RecursionError):
        return s


def normalize(msgs):
    """_aggregate_messages (v15: system messages kept in place, one each; tool results sorted by the latest calls)"""
    out, group, role, ids = [], [], None, []

    def flush(role, group):
        if role == "tool":
            res = [dict(m, content=aggregate([m["content"]])) for m in group]
            at = {c: i for i, c in enumerate(ids)}
            last = {m["tool_call_id"]: i for i, m in enumerate(res)}
            res.sort(key=lambda m: (at.get(m["tool_call_id"] or "null", float("inf")), last[m["tool_call_id"]]))
            return res
        if role == "assistant":
            calls = [dict(c, arguments=_norm_json(c["arguments"])) for m in group for c in (m["tool_calls"] or ())]
            return [{"role": "assistant", "content": aggregate([m["content"] for m in group]),
                     "tool_calls": calls or None, "prefix": any(m["prefix"] for m in group)}]
        if role == "user":
            return [{"role": "user", "content": aggregate([m["content"] for m in group])}]
        if role == "system":
            return [{"role": "system", "content": aggregate([m["content"]])} for m in group]
        return []
    for m in msgs:
        if m["role"] != role:
            out += flush(role, group)
            if role == "assistant":
                ids += [c["id"] for c in (out[-1]["tool_calls"] or ())]
            elif role == "tool":
                ids.clear()
            group = []
        role = m["role"]
        group.append(m)
    out += flush(role, group)
    if msgs and not out:
        out.insert(0, {"role": "user", "content": ""})
    return out


# ---- validator (MistralRequestValidatorV15, mode test) ---------------------------------------------------------------
_NEXT = {"system": {"user", "assistant", "system"}, "user": {"assistant", "system", "user"},
         "assistant": {"assistant", "user", "tool"}, "tool": {"assistant", "tool", "user"}}
_ID_ERR = "Tool call id must be a non-empty string other than 'null' for tokenizer version 13 or newer."


def validate(msgs, tools):
    if not msgs:
        raise EncodeError("Conversation must have at least one message")
    if len(msgs) == 1 and msgs[0]["role"] not in ("user", "system") or len(msgs) > 1 and msgs[0]["role"] == "tool":
        raise EncodeError("Conversation must start with a user message or system message")
    if len(msgs) > 1:
        m = msgs[-1]
        if m["role"] == "assistant" and not m["prefix"]:
            raise EncodeError("Expected last role User or Tool (or Assistant with prefix) for serving but got assistant")
    for a, b in zip(msgs, msgs[1:]):
        if b["role"] not in _NEXT[a["role"]]:
            e = f"Unexpected role '{b['role']}' after role '{a['role']}'"
            if b["role"] == "tool" and a["role"] == "user":
                e += (": tool messages must come right after the assistant message that made the tool calls (or after "
                      "another tool message). Send all tool results first, then any user message.")
            raise EncodeError(e)
    want, seen = set(), set()
    for m in msgs:
        if m["role"] == "tool":
            i = m["tool_call_id"]
            if i in seen:
                raise EncodeError("Duplicate tool call id in tool results")
            if i not in want:
                raise EncodeError("Unexpected tool call id in tool results")
            seen.add(i)
        elif m["role"] == "assistant":
            if len(want) != len(seen):
                raise EncodeError("Not the same number of function calls and responses")
            want.clear()
            seen.clear()
            for c in m["tool_calls"] or ():
                if c["id"] in want:
                    raise EncodeError("Duplicate tool call id in assistant message")
                want.add(c["id"])
    for i, m in enumerate(msgs):
        c = m.get("content")
        kinds = {k[0] for k in c} if isinstance(c, list) else set()
        if m["role"] == "user" and kinds - {"text", "image"}:
            raise EncodeError(f"Unexpected content chunk types in user message: {sorted(kinds)}")
        if m["role"] == "system" and kinds - {"text"}:
            raise EncodeError(f"Unexpected content chunk types in system message: {sorted(kinds)}")
        if m["role"] == "tool":
            if m["name"] is not None and not _NAME.match(m["name"]):
                raise EncodeError(_NAME_ERR)
            if not m["tool_call_id"] or m["tool_call_id"] == "null":
                raise EncodeError(_ID_ERR)
        if m["role"] == "assistant":
            if not c and not m["tool_calls"]:
                raise EncodeError("Assistant message must have either content or tool_calls, but not none.")
            for tc in m["tool_calls"] or ():
                if not tc["id"] or tc["id"] == "null":
                    raise EncodeError(_ID_ERR)
                if not _NAME.match(tc["name"]):
                    raise EncodeError(_NAME_ERR)
            if m["prefix"] and i != len(msgs) - 1:
                raise EncodeError("Assistant message with prefix True must be last message")
    for t in tools:
        if not _NAME.match(t["function"]["name"]):
            raise EncodeError(_NAME_ERR)


# ---- the encoder (InstructTokenizerV15) ------------------------------------------------------------------------------
def _parse_json(s):
    """_parse_json_content"""
    try:
        return json.loads(s)
    except (ValueError, RecursionError):
        return s


def _chunks(content, sp):
    """_encode_content_chunks(force_img_first=True), with _maybe_put_image_first"""
    if len(content) >= 2 and content[-1][0] == "image" and all(k[0] == "text" for k in content[:-1]):
        content = [content[-1]] + content[:-1]
    out = []
    for k in content:
        if k[0] == "text":
            out.append(k[1])
        elif k[0] == "think":
            out += [sp[THINK], k[1]] + ([sp[THINK_END]] if k[2] else [])
        else:
            out.append(Image(k[1]))
    return out


def _content_runs(c, sp):
    return [c] if isinstance(c, str) else _chunks(c, sp)


def encode(msgs, tools, effort, sp):
    """normalized + validated messages → runs. sp: special token text → id."""
    first = next((i for i, m in enumerate(msgs) if m["role"] == "user"), -1)
    runs = [sp[BOS]]
    for i, m in enumerate(msgs):
        r, c = m["role"], m.get("content")
        if r == "user":
            if i == first:
                if tools:
                    runs += [sp[TOOLS], json.dumps(tools, ensure_ascii=False), sp[TOOLS_END]]
                runs += [sp[SETTINGS], json.dumps({"reasoning_effort": effort}, ensure_ascii=False), sp[SETTINGS_END]]
            runs += [sp[INST]] + _content_runs(c, sp) + [sp[INST_END]]
        elif r == "tool":
            runs += [sp[RESULTS]] + _content_runs(c, sp) + [sp[RESULTS_END]]
        elif r == "system":
            runs += [sp[SYSTEM]] + _content_runs(c, sp) + [sp[SYSTEM_END]]
        else:
            if c:
                if isinstance(c, str):
                    runs.append(c.rstrip(" ") if m["prefix"] else c)
                else:
                    runs += _chunks(c, sp)
            for tc in m["tool_calls"] or ():
                runs += [sp[CALLS], tc["name"], sp[ARGS],
                         json.dumps(_parse_json(tc["arguments"]), ensure_ascii=False)]
            if not m["prefix"]:
                runs.append(sp[EOS])
    return [x for x in runs if not (isinstance(x, str) and not x)]


def encode_chat(messages, tools, effort, sp, continue_final=False):
    """an OpenAI request's messages / tools (None: none) and the effort (low / high / max) → (runs, the images' parts in
    prompt order)"""
    if effort not in EFFORTS:
        raise EncodeError(f"reasoning_effort should be one of {list(EFFORTS)}.")
    tl = convert_tools(tools) if tools is not None else []
    msgs = normalize(convert_messages(messages, continue_final))
    validate(msgs, tl)
    runs = encode(msgs, tl, effort, sp)
    return runs, [x.part for x in runs if isinstance(x, Image)]
