# SPDX-License-Identifier: Apache-2.0
# Portions: Copyright contributors to the vLLM project (Apache-2.0) — the reply parser below is a port of the Mistral 5
# vLLM fork's (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8) vllm/parser/mistral.py on its parser engine
# (vllm/parser/engine/{parser_engine,streaming_parser_engine}.py) and its argument typing (vllm/tool_parsers/utils.py,
# shared with proto/glm47.py); see NOTICE.
"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): Mistral 5's protocol as
the checkpoint ships it — no Jinja template, mistral_common's v15 encoder (vLLM --tokenizer-mode mistral) — so this
file gives the frame its own Chat: server/m5n_proto/encoding.py (the encoder's port) renders a conversation into runs
(control ids and text pieces), m5n_proto/tekken.py is tekken.json as a `tokenizers` tokenizer (built at start, the same
ids), and the parser below follows the fork's reasoning / tool parser on the reply's token ids. The frame's thinking
decision (thinking_mode with EFFORT_LEVEL below) and its incremental detokeniser (proto/stream.py Detok) are used as
they are.

Requests → the encoder's messages: OpenAI messages as vLLM hands them to mistral_common (ChatCompletionRequest.
from_openai): developer is system, `reasoning` / `reasoning_content` become the assistant's closed think chunk, a
thinking content part ({"type": "thinking", "thinking", "closed"}) is taken as the encoder takes it; image parts in user
and tool messages. Client text never becomes a control token (the encoder tokenizes each piece with tiktoken's
encode_ordinary); server.plain_specials = false: the client's pieces through the tokenizer with its specials instead.

Efforts (tekken.json model_settings_builder: low / high / max, default high): minimal, low → low; medium, high → high
(no budget); xhigh, max → max; none named → high. None / no_think / enable_thinking false → off: the official encoder
has no off — the prompt is the high one (its settings block unchanged, so off and on share the prompt up to the end)
with an empty closed thinking right after the last [/INST]: [THINK][/THINK], the encoder's own form for a continued
assistant turn whose content is a closed empty think chunk (continue_final_message), so the reply starts in content.
The settings block sits before the first [INST]: another effort changes the prompt from there (after the system
messages and the tool list) — prefix reuse breaks at that row; off ↔ the default effort keeps everything but the end.

Parser (the fork's MistralParser: a state machine on [THINK] / [/THINK] / [TOOL_CALLS] / [ARGS] by token id, "{" by
text): the reply starts in content; [THINK] opens the thinking ([THINK] inside it is dropped), [/THINK] closes it (in
content it is dropped); with tools offered [TOOL_CALLS] starts a call (from the thinking too, which it ends): the name is
the text up to [ARGS] (or up to a "{", which begins the arguments), the arguments the text up to the next [TOOL_CALLS] or
the end — no call-end token: a call is complete where the next starts or the reply ends. A call's arguments: sent as
written (streamed: whole, at the reply's end — below), returned as the first JSON value of the stripped text
("{}" when empty, the text when no JSON), typed by the tool's schema (vLLM's coerce_to_schema_type) and dumped again
only when typing changed a value; ids are 9 letters / digits (MistralToolCall). Without tools [TOOL_CALLS] ends the
thinking and the call stays text ("[TOOL_CALLS]name[ARGS]{…}", vLLM keeps the special tokens' text then). The
reasoning's trailing whitespace is dropped; content that is whitespace only before a call is dropped, and with calls the
returned content is stripped (not streamed: the content is returned when the reply ends). </s> (2, the only end token)
ends the reply.

A reply cut by max_tokens (finish "length") inside a call — its arguments not yet one whole JSON value, none yet, or a
bare [TOOL_CALLS] at the end — gives no calls at all (the calls before it dropped too) and only the content before the
calls (stripped), the finish reason staying "length": Meta's muse-inference rule (serving/tool_parsers/atem.py
detect_and_parse, as DeepSeek-V4.1's engine here; the fork returns the cut call with its raw text as arguments). So the
calls are held to the reply's end: streamed, each call is one delta (id, name, the arguments as written) at the end."""
import json
import os
import random
import string
from dataclasses import dataclass

from m5n_proto import encoding as enc
from m5n_proto import tekken
from proto.glm47 import coerce, schema_types  # vLLM's extract_types_from_schema / coerce_to_schema_type (one port)
from proto.stream import Detok

# ---- the frame's names (chat.py, proto/render.py; the Jinja path is not used here) ----------------------------------
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
EFFORT_DEFAULT = "high"
THINK, THINK_END = enc.THINK, enc.THINK_END
CALLS = CALLS_END = CALL_END = ""
CALL = enc.CALLS
GRAMMAR = ()
KNOWN_ROLES = ("system", "user", "assistant", "tool")
KWARGS = ()
MSG_STARTS = (enc.INST, enc.SYSTEM, enc.RESULTS)
OFF_CLOSES_THINK = False
SAMPLING = {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "min_p": 0.005}  # the card's; serve.model.toml [sampling]
# sets them at start (Chat.settings) — no generation_config.json in the checkpoint


class TemplateError(ValueError):
    pass


def template_vars(thinking, level):  # (the Jinja frame's hook; not used by this Chat)
    return {}


def tool_kwargs(body, kw):
    return kw


def normalize_tools(tools):
    """the request's tools as sent (the encoder converts and checks them, Tool.from_openai); an empty list is refused
    as vLLM refuses it"""
    if tools is None:
        return None
    if not isinstance(tools, list) or not tools:
        raise ValueError("`tools` must not be an empty array. Either provide at least one tool or omit the field "
                         "entirely.")
    for t in tools:
        f = (t or {}).get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise ValueError("each tool needs function.name")
    return tools


def normalize_messages(messages):
    """the request's messages as sent (the encoder converts them, ChatCompletionRequest.from_openai); input_text /
    output_text parts read as text parts"""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError(f"messages[{i}] must be an object")
        c = m.get("content")
        if isinstance(c, list):
            c = [dict(p, type="text") if isinstance(p, dict) and p.get("type") in ("input_text", "output_text") else p
                 for p in c]
            m = dict(m, content=c)
        out.append(m)
    return out


@dataclass(frozen=True)
class Rendered:
    """the encoder's runs (control ids, text pieces, image places), whether the reply's thinking is counted (thinking
    on: the scheduler counts inside the [THINK] blocks the reply opens, Chat.think_open), the image parts in prompt
    order"""
    runs: tuple
    reasoning: bool
    images: tuple = ()
    names: dict = None
    # the prompt's last tokens a next turn renders otherwise: the off form's [THINK][/THINK] (a next turn renders this
    # reply without it) — the server's prompt-end checkpoint (P146) goes before them, so the next turn reuses all else
    tail: int = 0

    @property
    def text(self):
        return "".join(self.names[x] if isinstance(x, int) else "<image>" if isinstance(x, enc.Image) else x
                       for x in self.runs)


class Chat:
    media_tokens = 0  # a request's image tokens at most (server.max_media_tokens, set by main.py; 0 = no cap)

    def __init__(self, model_dir, plain_specials=True):
        self.model_dir, self.plain, self._media = model_dir, plain_specials, None
        path = os.path.join(model_dir, "tekken.json")
        self.tk, self.ordinary, self.tok = tekken.build(path)  # tok: all specials (ids ↔ text)
        if self.tk.version != "v15":
            raise ValueError(f"{path}: tokenizer {self.tk.version}, this server speaks v15")
        sp = self.sp = self.tk.special_id
        self.names = {i: s for s, i in sp.items()}
        self.ids = {s: sp[s] for s in (enc.BOS, enc.EOS, THINK, THINK_END, enc.CALLS, enc.ARGS)}
        self.think, self.think_end = sp[THINK], sp[THINK_END]
        self.think_open, self.think_other, self.think_answer = sp[THINK], (sp[enc.CALLS],), None
        self.calls = self.calls_end = None
        self.call, self.call_end, self.args = sp[enc.CALLS], None, sp[enc.ARGS]
        self.markers = set(self.ids.values())
        self.msg_start = {sp[s] for s in MSG_STARTS}
        self.eos = {sp[enc.EOS]}
        self.bos = sp[enc.BOS]
        self.defaults = dict(SAMPLING)

    def settings(self, S):
        """main.py's hook: the server's sampling defaults from serve.model.toml [sampling] (the card's, a request's own
        values win)"""
        sm = S.get("sampling") or {}
        self.defaults.update({k: sm[k] for k in ("temperature", "top_k", "top_p", "min_p") if k in sm})

    def template_kwargs(self, body):
        return dict(body.get("chat_template_kwargs") or {})

    def render(self, messages, tools=None, thinking=True, level=EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """→ Rendered. thinking off: the default effort's prompt + [THINK][/THINK]. add_generation_prompt false with a
        last assistant message: that message is continued (continue_final_message: no </s>, the prefix's trailing
        spaces stripped)."""
        msgs = list(messages)
        cont = not add_generation_prompt and bool(msgs) and isinstance(msgs[-1], dict) and \
            msgs[-1].get("role") == "assistant"
        effort = level if thinking and level in enc.EFFORTS else EFFORT_DEFAULT
        try:
            runs, images = enc.encode_chat(msgs, tools, effort, self.sp, continue_final=cont)
        except (AssertionError, KeyError, TypeError, ValueError) as e:
            raise TemplateError(str(e) or type(e).__name__) from e
        off = not thinking and not cont
        if off:
            runs += [self.think, self.think_end]
        return Rendered(tuple(runs), bool(thinking) and not cont, tuple(images), self.names, 2 if off else 0)

    def _ids(self, runs):
        """runs → ids: a control id as it is, each text piece on its own (encode_ordinary), an image place → -1"""
        texts = [r for r in runs if isinstance(r, str)]
        t = self.ordinary if self.plain else self.tok
        it = iter(t.encode_batch(texts, add_special_tokens=False) if texts else ())
        out = []
        for r in runs:
            if isinstance(r, int):
                out.append(r)
            elif isinstance(r, str):
                out += next(it).ids
            else:
                out.append(-1)
        return out

    def encode_chat(self, rendered):
        ids = self._ids(rendered.runs)
        if not rendered.images:
            return ids
        import chat as frame  # (the common frame: media_items, Prompt; imported here — it imports this module)
        if frame.media is None:
            raise ValueError("image input needs server/media.py")
        if self._media is None:
            self._media = frame.media.Media(self.model_dir)
        items = frame.media_items(self._media, list(rendered.images), self.media_tokens)
        ex, spans = self._media.expand(ids, items, self.encode)
        p = frame.Prompt(ex)
        p.media = frame.media.Plan(items, spans)
        return p

    def force_ids(self, named=None):
        """tool_choice forcing, as the encoder writes a call: required — [TOOL_CALLS]; named — and the name (its own
        piece) and [ARGS]"""
        return [self.call] + (self.encode_text(named) + [self.args] if named else [])

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): <s> + the text as plain text, as vLLM's Mistral tokenizer
        (add_special_tokens: bos; a written "[INST]" stays text)"""
        return [self.bos] + self.encode_text(text)

    def encode_text(self, text):
        """Plain text, never a special id."""
        return self.ordinary.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


# ---- the reply parser ------------------------------------------------------------------------------------------------
_ALNUM = string.ascii_letters + string.digits
_rng = random.SystemRandom()


def call_id():
    """MistralToolCall.generate_random_id: 9 letters / digits"""
    return "".join(_rng.choice(_ALNUM) for _ in range(9))


def args_json(raw):
    """MistralParser._extract_args_json: the stripped text's first JSON value ("{}" when empty; the text when it does
    not start with one)"""
    s = raw.strip()
    if not s:
        return "{}"
    try:
        _, end = json.JSONDecoder().raw_decode(s)
    except json.JSONDecodeError:
        return s
    return s[:end]


def _coerce_value(value, schema):
    """ParserEngine._coerce_value → (value, changed)"""
    if isinstance(value, str):
        c = coerce(value, schema_types(schema))
        return (c, True) if c is not value else (value, False)
    if isinstance(value, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            return value, _coerce_dict(value, props)
        return value, False
    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            ch = False
            for i, x in enumerate(value):
                c, xc = _coerce_value(x, items)
                if xc:
                    value[i], ch = c, True
            return value, ch
        return value, False
    c = coerce(json.dumps(value, ensure_ascii=False), schema_types(schema))
    if type(c) is not type(value) or c != value:
        return c, True
    return value, False


def _coerce_dict(args, props):
    ch = False
    for k, v in args.items():
        p = props.get(k)
        if not isinstance(p, dict):
            continue
        c, vc = _coerce_value(v, p)
        if vc:
            args[k], ch = c, True
    return ch


def typed_args(text, name, tools):
    """ParserEngine._fix_arg_types: the arguments typed by the tool's schema (find_tool_properties) — dumped again only
    when a value changed"""
    if not tools or not name:
        return text
    try:
        a = json.loads(text)
    except (ValueError, RecursionError):
        return text
    if not isinstance(a, dict):
        return text
    props = next((((t.get("function") or {}).get("parameters") or {}).get("properties", {}) for t in tools
                  if (t.get("function") or {}).get("name") == name), {})
    if not props or not isinstance(props, dict):
        return text
    return json.dumps(a, ensure_ascii=False) if _coerce_dict(a, props) else text


class _Call:
    def __init__(self):
        self.name, self.args, self.sent, self.id, self.held = "", "", False, "", ""
        self.depth, self.instr, self.esc = 0, False, False


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). thinking: unused (the reply opens its own thinking); tools: the request's tool list (None: calls
    stay text); suppress: tool_choice "none" (a call the model writes anyway is dropped); max_calls: parallel_tool_calls
    false / named → the first call only; stream: content is emitted as it comes (vLLM's streaming rules) — else it is
    returned at the end (stripped when calls were made), or as soon as one of stops (the request's stop strings) is in
    it: app.py ends the reply there (no call can follow: content comes before the calls)."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None, stream=False, stops=()):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.max_calls, self.stream = max_calls, bool(stream)
        self.stops = tuple(s for s in stops if s)
        self.det = Detok(chat)
        self.state = "content"
        self.calls, self.ncall = [], 0
        self.out = []             # the calls' events, held to the reply's end (dropped if max_tokens cuts a call)
        self.r_hold = ""          # the reasoning's trailing whitespace, held
        self.c_buf = ""           # content held: whitespace only before any other (stream), or all of it (not stream)
        self.c_nonws = False

    # -- text into the current state
    def _text(self, ev, txt):
        if not txt:
            return
        st = self.state
        if st == "reasoning":
            t = self.r_hold + txt
            k = len(t.rstrip())
            self._emit(ev, "reasoning", t[:k])
            self.r_hold = t[k:]
        elif st == "content":
            if not self.stream:
                self.c_buf += txt
                if self.stops and any(s in self.c_buf for s in self.stops):
                    self._emit(ev, "content", self.c_buf)
                    self.c_buf = ""
            elif self.c_nonws:
                self._emit(ev, "content", txt)
            else:
                t = self.c_buf + txt
                if t.strip():
                    self.c_nonws, self.c_buf = True, ""
                    self._emit(ev, "content", t)
                else:
                    self.c_buf = t
        elif st == "name":
            i = txt.find("{")
            if i < 0:
                self.calls[-1].name += txt
                return
            self.calls[-1].name += txt[:i]
            self.state = "args"
            self._args(ev, txt[i:])
        else:
            self._args(ev, txt)

    def _emit(self, ev, kind, txt):
        if txt:
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    # -- tool calls
    def _active(self):
        return not self.suppress and (self.max_calls is None or len(self.calls) <= self.max_calls)

    def _args(self, ev, txt):
        """the streaming engine's argument flow (_feed_args_char): every character into the call's arguments, except a
        closing brace / bracket that brings the depth to 0, held (with any held before it) until another character
        follows or the call ends"""
        k = self.calls[-1]
        out = ""
        for ch in txt:
            if k.esc:
                k.esc = False
            elif k.instr:
                if ch == "\\":
                    k.esc = True
                elif ch == '"':
                    k.instr = False
            elif ch == '"':
                k.instr = True
            elif ch in "{[":
                k.depth += 1
            elif ch in "}]":
                k.depth = max(0, k.depth - 1)
                if k.depth == 0:
                    k.held += ch
                    continue
            out, k.held = out + k.held + ch, ""
        self._arg_chunk(ev, out)

    def _arg_chunk(self, ev, txt):
        self.calls[-1].args += txt  # (sent whole with the call: _end_call)

    def _start_call(self, ev):
        self.state = "name"
        if self.stream and not self.c_nonws and not self.suppress:
            self.c_buf = ""  # whitespace-only content before a call: dropped (no call slot when suppressed)
        self.calls.append(_Call())

    def _end_call(self, ev, cut=False):
        """the call ends (the next [TOOL_CALLS], the reply's end); cut: the reply ends by max_tokens → False when the
        call is unfinished (its arguments not one whole JSON value; none; a bare [TOOL_CALLS])"""
        k = self.calls[-1]
        if k.held:
            self._arg_chunk(ev, k.held)
            k.held = ""
        if cut:
            t = k.args.strip()
            try:
                json.JSONDecoder().raw_decode(t)
            except json.JSONDecodeError:
                return False
        if not self._active() or not (k.name or k.args):
            return True
        k.sent, k.id = True, call_id()
        self.out.append(("tool_delta", {"index": len(self.calls) - 1, "id": k.id, "type": "function",
                                        "function": {"name": k.name, "arguments": k.args}}))
        name = k.name.strip()
        a = typed_args(args_json(k.args) if k.args.strip() else "{}", name, self.tools)
        self.out.append(("tool", {"id": k.id, "type": "function", "function": {"name": name, "arguments": a}}))
        self.ncall += 1
        return True

    # -- tokens
    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            st = self.state
            if t in c.eos:
                continue
            term = t in (c.think, c.think_end, c.call, c.args)
            if not term:
                self._text(ev, self.det.add([t]))
                continue
            self._text(ev, self.det.flush())
            if st == "content":
                if t == c.think:
                    self.state = "reasoning"
                elif t == c.call:
                    if self.tools is not None:
                        self._start_call(ev)
                    else:
                        self._text(ev, enc.CALLS)
                elif t == c.args:
                    self._text(ev, enc.ARGS)
            elif st == "reasoning":
                if t == c.think_end:
                    self.state, self.r_hold = "content", ""
                elif t == c.call:
                    self.state, self.r_hold = "content", ""
                    if self.tools is not None:
                        self._start_call(ev)
                    else:
                        self._text(ev, enc.CALLS)
                elif t == c.args:
                    self._text(ev, enc.ARGS)
            elif st == "name":
                if t == c.args:
                    self.state = "args"
                else:
                    self._text(ev, self.c.names[t])
            else:  # args
                if t == c.call:
                    self._end_call(ev)
                    self._start_call(ev)
                else:
                    self._text(ev, self.c.names[t])
        if final:
            self._text(ev, self.det.flush())
            whole = True
            if self.state in ("name", "args"):
                whole = self._end_call(ev, cut=final == "length")
            if not whole:  # max_tokens cut a call: no calls (muse-inference atem.py detect_and_parse)
                self.out, self.ncall = [], 0
            self.state, self.r_hold = "content", ""
            if self.c_buf:
                txt = self.c_buf
                if not self.stream and (self.ncall or not whole):
                    txt = txt.strip()
                elif self.stream and self.calls and not self.suppress:
                    txt = ""
                self.c_buf = ""
                self._emit(ev, "content", txt)
            ev += self.out
            self.out = []
        return ev
