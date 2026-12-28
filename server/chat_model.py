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
written (streamed: as the fork streams them — below), returned as the first JSON value of the stripped text
("{}" when empty, the text when no JSON), typed by the tool's schema (vLLM's coerce_to_schema_type) and dumped again
only when typing changed a value; ids are 9 letters / digits (MistralToolCall). Without tools [TOOL_CALLS] ends the
thinking and the call stays text ("[TOOL_CALLS]name[ARGS]{…}", vLLM keeps the special tokens' text then). The
reasoning's trailing whitespace is dropped; content that is whitespace only before a call is dropped, and with calls the
returned content is stripped (not streamed: the content is returned when the reply ends). </s> (2, the only end token)
ends the reply.

A reply cut by max_tokens (finish "length") inside a call — its arguments not yet one whole JSON value, none yet, or a
bare [TOOL_CALLS] at the end — gives no calls at all (the calls before it dropped too) and only the content before the
calls (stripped), the finish reason staying "length": Meta's muse-inference rule (serving/tool_parsers/atem.py
detect_and_parse, as DeepSeek-V4.1's engine here; the fork returns the cut call with its raw text as arguments). The same
when the end token comes inside a call (a string, an object or an array of its arguments still open; finish "stop").
A call whose arguments are not one JSON object (text that is no JSON, a list, a number, NaN) — the fork returns them as
written, so the call would run with broken arguments — gives no calls: the calls' text as written ("[TOOL_CALLS]name
[ARGS]…") goes to content after the text before them, finish "stop" (the whole reply's calls, as vLLM's hermes parser
returns the whole output when it cannot read it). Everything else is the fork's: a name the request does not declare,
an empty one included, is returned as written (validate_tool_names off). Not streamed (or one call:
parallel_tool_calls false / named) the calls are held to the reply's end, each one delta (id, name, the arguments as
written). Streamed with tools, each call goes out as the fork streams it (common proto/stream.LiveCalls; the fork
vllm/parser/engine/parser_engine.py _handle_arg_chunk / _emit_name_delta 1062-1088, 1038-1060, mistral.py
_handle_arg_chunk 930-955, streaming_parser_engine.py _feed_args_char / _flush_safe_args 602-658, finish 296-308): its
header (id, name as written) with its first argument text, then the arguments as written in pieces as they decode — a
closing brace / bracket that brings the depth to 0 held until another character follows or the call ends —, nothing
more at its end (the fork's Mistral config has no arg_converter: its stream sends the text as written, not the typed
arguments, parser_engine.py _flush_arg_converter 1266-1268); the call itself (its typed arguments) at the reply's end.
A reply the rules above leave without calls (cut, left open, arguments not one object): no more pieces, a warning, the
parse's content (Mia's 0048 settle).

P808 tool_grammar (common server/grammar.py, xgrammar in the image): Chat.call_grammar / grammar_vocab give the calls
in the encoder's spelling — ([TOOL_CALLS] NAME [ARGS] JSON)+ then </s>, [TOOL_CALLS] and [ARGS] their token ids (no
text can make one), NAME a declared tool's, JSON its arguments. tool_choice required / named from the forced opening
(force_ids) on: the tool's parameters schema; auto: Chat.call_trigger = ([TOOL_CALLS], </s>) — the format has no call-end
token, so the arm runs from the [TOOL_CALLS] the model draws to the reply's end (one or more calls; the arguments any
JSON object, the schema where the tool says strict: true). The scheduler arms only outside the thinking, and a
[TOOL_CALLS] drawn inside it ends the thinking first (think_other) — so every call the parser reads is under the
grammar, as the parser reads a [TOOL_CALLS] in the thinking as a call."""
import json
import os
import random
import string
from dataclasses import dataclass

from m5n_proto import encoding as enc
from m5n_proto import tekken
from proto.glm47 import coerce, schema_types  # vLLM's extract_types_from_schema / coerce_to_schema_type (one port)
from proto.stream import Detok, LiveCalls, qlog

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
    output_text parts read as text parts. An assistant call's arguments that are not a JSON object are rendered as the
    official encoder renders them ("" / null → {}, text that is not JSON → a JSON string, a JSON list as it is:
    mistral_common _normalize_json_content / _parse_json_content — never a refusal), with a warning"""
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
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                f = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(f, dict) and not _history_object(f.get("arguments")) and qlog:
                    qlog.warn("chat", "a history tool call's arguments are not a JSON object: rendered as the official "
                              "encoder writes them (\"\" / null → {}, other text → a JSON string)",
                              key=("chat", "history-args"))
        out.append(m)
    return out


def _history_object(a):
    if isinstance(a, dict):
        return True
    if not isinstance(a, str):
        return False
    try:
        return isinstance(json.loads(a), dict)
    except (ValueError, RecursionError):
        return False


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
    tool_std = True   # P808: the tools' schemas through vLLM's type aliases; one that does not compile left loose (no 400)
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
        # P808 auto: the arm opens at the call's [TOOL_CALLS] and ends with the reply (no call-end token: call_end None)
        self.call_trigger = (self.call, sp[enc.EOS])
        self._gvocab = None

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

    # ---- P808 tool_grammar (common server/grammar.py) ---------------------------------------------------------------
    def call_grammar(self, tools, named=None, one=False, auto=False):
        """The reply's calls as an xgrammar structural tag, in the encoder's spelling (encoding.py: [TOOL_CALLS], the
        name, [ARGS], json.dumps of the arguments — a call a turn's tail, </s> after the last):
          CALL = [TOOL_CALLS] NAME [ARGS] JSON      ([TOOL_CALLS], [ARGS]: their token ids)
        from force_ids' first token: required — any of the tools, one or more calls (one: one); named — that tool once;
        the arguments under the tool's parameters schema (its properties, required ones, $defs, enum, pattern as
        xgrammar's JSON schema reads them). auto (call_trigger: from the [TOOL_CALLS] the model draws to the reply's
        end): any declared tool, one or more calls, the arguments any JSON object — the schema only when the tool says
        strict: true (vLLM's default tool strictness, as Ergo and DeepSeek-V4.1 here). After the last call the
        grammar ends: the end token (grammar_vocab's) is all it takes."""
        def tok(i):
            return {"type": "token", "token": int(i)}

        calls = []
        for t in tools:
            f = t.get("function", t)
            if named is not None and f.get("name") != named:
                continue
            p = f.get("parameters")
            schema = p if isinstance(p, dict) and p else {"type": "object", "properties": {}}
            if auto and f.get("strict") is not True:
                schema = {"type": "object"}
            calls.append({"type": "sequence", "elements": [
                {"type": "const_string", "value": f["name"]}, tok(self.args),
                {"type": "json_schema", "json_schema": schema, "style": "json"}]})
        if not calls:
            raise ValueError(f"tool_choice names {named!r}, which is not among the tools")
        call = {"type": "sequence", "elements": [
            tok(self.call), calls[0] if len(calls) == 1 else {"type": "or", "elements": calls}]}
        once = (named is not None or one) and not auto
        return {"type": "structural_tag", "format": call if once else {"type": "plus", "content": call}}

    def grammar_vocab(self):
        """P808: (each token id's bytes for xgrammar's raw vocabulary, the end ids) — a regular token its tekken bytes;
        every special id (0 … n_special − 1: [TOOL_CALLS], [ARGS], [THINK], </s> …) bytes no text has (0xff + its id,
        not UTF-8), so a text rule never takes one and the grammar names the ones it wants by id"""
        if self._gvocab is None:
            n = self.tk.n_special
            out = [b"\xff" + str(i).encode() for i in range(n)] + [b""] * len(self.tk.ranks)
            for b, r in self.tk.ranks.items():
                out[n + r] = b
            self._gvocab = (out, sorted(self.eos))
        return self._gvocab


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
        self.name, self.args, self.held = "", "", ""
        self.depth, self.instr, self.esc = 0, False, False
        self.idx = None  # its index once its header went out (live)


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def _open(t):
    """the end token inside a call's arguments: t (stripped) is no whole JSON value but the start of one — a string,
    an object or an array still open (text after a first whole value is the fork's trailing text, not read)"""
    try:
        json.JSONDecoder().raw_decode(t)
        return False
    except json.JSONDecodeError:
        pass
    if not t or t[0] not in '{["':
        return False
    depth, instr, esc = 0, False, False
    for ch in t:
        if esc:
            esc = False
        elif instr:
            if ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
                if depth == 0:
                    return False
        elif ch == '"':
            instr = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth <= 0:
                return False
    return True


def _object(text):
    """a call's returned arguments are one JSON object (strict: no NaN / Infinity — a client parses them)"""
    try:
        return isinstance(json.loads(text, parse_constant=_no_constant), dict)
    except (ValueError, RecursionError):
        return False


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
        self.done = []            # the finished calls (name, arguments as written, returned), held to the reply's end
        self.raw = ""             # the calls' text as written, from the first [TOOL_CALLS] (a broken call: content)
        self.r_hold = ""          # the reasoning's trailing whitespace, held
        self.c_buf = ""           # content held: whitespace only before any other (stream), or all of it (not stream)
        self.c_nonws = False
        # a streamed reply's calls as the fork streams them: tools offered, not suppressed, more than one call allowed
        self.live = LiveCalls(self.stream and self.tools is not None and not self.suppress and max_calls is None)

    # -- text into the current state
    def _text(self, ev, txt):
        if not txt:
            return
        st = self.state
        if st in ("name", "args"):
            self.raw += txt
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
        k = self.calls[-1]
        k.args += txt  # (not live: sent whole with the call at the reply's end)
        if txt and self.live.on:  # live: the header with the first text (the fork's _handle_arg_chunk), then pieces
            if k.idx is None:
                k.idx = len(self.done)  # (the calls before it each made one call: they are done)
                self.live.head(ev, k.idx, k.name, call_id())  # (MistralToolCall's 9-character id)
            self.live.piece(ev, k.idx, txt)

    def _start_call(self, ev):
        self.state = "name"
        self.raw += enc.CALLS
        if self.stream and not self.c_nonws and not self.suppress:
            self.c_buf = ""  # whitespace-only content before a call: dropped (no call slot when suppressed)
        self.calls.append(_Call())

    def _end_call(self, ev, end=None):
        """the call ends (the next [TOOL_CALLS], the reply's end); end: the reply's finish reason when it ends there →
        False when the call is still open — "length" (max_tokens): its arguments not one whole JSON value (none yet
        included, a bare [TOOL_CALLS]); the end token: arguments with a string, an object or an array still open (the
        fork would return the cut text as the arguments; a name alone is a call with no arguments, the fork's; balanced
        text that is no JSON is a broken call: _finish)"""
        k = self.calls[-1]
        if k.held:
            self._arg_chunk(ev, k.held)
            k.held = ""
        t = k.args.strip()
        if end == "length":
            try:
                json.JSONDecoder().raw_decode(t)
            except json.JSONDecodeError:
                return False
        elif end is not None and _open(t):
            return False
        if not self._active() or not (k.name or k.args):
            return True
        name = k.name.strip()
        a = typed_args(args_json(k.args) if t else "{}", name, self.tools)
        self.done.append((name, k.name, k.args, a))
        return True

    def _finish(self, whole):
        """the reply's end: the calls' events → (events, the content to append — a broken call's text —, whether the
        returned content is stripped: calls were read). The fork's rule wherever it runs no call with broken arguments;
        where it would, ours (the file's doc above):
          a call left open (whole false: cut by max_tokens, or the end token inside it) → no call at all, the text
          before the calls (the fork: the cut text as the call's arguments)
          a call whose arguments are not one JSON object (the fork returns them as written: text, a list, a number)
          → no call; the calls' text as written ([TOOL_CALLS]name[ARGS]…) in content, finish stop — the whole reply's
          calls, as vLLM's parsers return the whole output as content when they cannot read it (hermes)
          else every call, its name as written (stripped) — an undeclared or empty one too: the fork's
          validate_tool_names is off (parser_engine_config.py:147, mistral.py:915-919)"""
        done, self.done = self.done, []
        if not whole:
            self.live.drop("a call left open")
            return [], "", True
        if any(not _object(a) for _, _, _, a in done):
            self.live.drop("arguments that are not one JSON object")
            return [], self.raw, True
        out = []
        for name, wname, wargs, a in done:
            i = call_id()
            call = {"id": i, "type": "function", "function": {"name": name, "arguments": a}}
            if self.live.streamed(self.ncall):  # (its header and text went out as written: the call, its typed
                # arguments, under the header's id)
                self.live.tool(out, self.ncall, call, wargs)
            else:
                out.append(("tool_delta", {"index": self.ncall, "id": i, "type": "function",
                                           "function": {"name": wname, "arguments": wargs}}))
                out.append(("tool", call))
            self.ncall += 1
        return out, "", bool(done)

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
                    self.raw += enc.ARGS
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
                whole = self._end_call(ev, end="length" if final == "length" else "stop")
            out, raw, strip = self._finish(whole)
            self.state, self.r_hold = "content", ""
            txt, self.c_buf = self.c_buf, ""
            if not self.stream:
                txt += raw
                if strip:
                    txt = txt.strip()
            elif self.calls and not self.suppress:
                txt = raw  # (content before the calls: already sent; whitespace only: dropped)
            self._emit(ev, "content", txt)
            ev += out
        return ev
