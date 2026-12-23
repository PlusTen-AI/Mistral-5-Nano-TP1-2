#!/usr/bin/env python3
"""check_chat.py — the chat side against mistral_common 2.0.0rc1 and the fork's parser rules, without a GPU (a dev
check: run from an exported engine on a machine with mistral_common, opencv-python-headless, numpy, pillow, tokenizers
< 1 — e.g. the plus tree's .venv; not part of the served image).

    python3 tools/check_chat.py <folder with tekken.json> [render|parse|grammar|server …]

render  a fixed set of conversations through the server's frame (chat.thinking_mode / normalize / Chat.render /
        encode_chat) = MistralTokenizer.encode_chat_completion(ChatCompletionRequest.from_openai(…)) ids: plain, several
        turns, system / developer, tools + two calls + their results (sent out of order), efforts low / high / max,
        the off form (= the encoder's continued assistant turn of a closed empty think chunk), two images (their block
        rows and their pixels = the encoder's arrays), special-looking client text, a continued last assistant turn; and
        the tokenizer on a text corpus (this repo's sources and docs) = Tekkenizer.encode
parse   replies the encoder writes (thinking + two tool calls + text; text only; a call without tools) through Parser:
        one feed and token by token streamed — the original reasoning / content / calls back; argument typing
grammar P808 tool_grammar (xgrammar; no mistral_common — also in the served image): the encoder's calls taken whole and
        token by token under the masks (required, one call, named, auto from [TOOL_CALLS] to </s>), written replies
        refused (an undeclared tool, a required parameter missing, a type / enum / pattern / $defs / order miss, no
        [ARGS], text after the arguments, …), no special id inside a string value, a draft round's masks
server  the HTTP front (server/app.py) + scheduler on the fake engine (engine/tests/fake_engine.py, its induction rule
        replays a reply placed in the prompt) with this model's Chat, Parser and media: chat, tools, thinking, off,
        an image (its tower rows staged into the [IMG] rows) — streamed and not
Exit 0 = all passed."""
import asyncio
import base64
import io
import json
import os
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "server"), os.path.join(ROOT, "engine", "tests"), os.path.join(ROOT, "tools")]
if len(sys.argv) < 2:
    sys.exit(__doc__)
MODEL_DIR = sys.argv[1]
WANT = set(sys.argv[2:]) or {"render", "parse", "grammar", "server"}
FAIL = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


import chat as frame  # noqa: E402  (the common frame with this model's chat_model / media)
import chat_model as CM  # noqa: E402
import media  # noqa: E402

CH = frame.Chat(MODEL_DIR)


def png(w, h, seed, mode="RGB"):
    import numpy as np
    from PIL import Image
    a = np.random.default_rng(seed).integers(0, 256, (h, w, 4 if mode == "RGBA" else 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(a, mode).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def ours(body, add_generation_prompt=True):
    thinking, level = frame.thinking_mode(body)
    rd = CH.render(frame.normalize_messages(body["messages"]), frame.normalize_tools(body.get("tools")), thinking,
                   level, CH.template_kwargs(body), add_generation_prompt)
    return rd, CH.encode_chat(rd)


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                           "parameters": {"type": "object", "properties": {
                                               "city": {"type": "string"}, "days": {"type": "integer"}},
                                               "required": ["city"]}}},
         {"type": "function", "function": {"name": "search", "description": None, "strict": True,
                                           "parameters": {"type": "object",
                                                          "properties": {"q": {"type": "string"}}}}}]
CALLS = [{"id": "aB3dE5gH7", "type": "function",
          "function": {"name": "get_weather", "arguments": "{\"city\": \"Séoul\", \"days\": 3}"}},
         {"id": "Zz9Yy8Xx7", "type": "function", "function": {"name": "search", "arguments": {"q": "rain gear"}}}]


def scene_render():
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    import numpy as np
    mt = MistralTokenizer.from_file(os.path.join(MODEL_DIR, "tekken.json"))
    img_a, img_b = png(300, 200, 1), png(2000, 600, 2, "RGBA")
    multi = [{"role": "system", "content": "You are terse."},
             {"role": "user", "content": "Hi there"},
             {"role": "assistant", "content": "Hello!", "reasoning": "The user greets me."},
             {"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": " Part two."}]},
             {"role": "assistant", "content": "Sure."},
             {"role": "user", "content": "And now?"}]
    tools_conv = [{"role": "developer", "content": "Use tools when useful."},
                  {"role": "user", "content": "Weather in Seoul and rain gear?"},
                  {"role": "assistant", "content": "", "reasoning_content": "Two calls.", "tool_calls": CALLS},
                  {"role": "tool", "tool_call_id": "Zz9Yy8Xx7", "content": "umbrella, boots"},
                  {"role": "tool", "tool_call_id": "aB3dE5gH7", "name": "get_weather",
                   "content": [{"type": "text", "text": "{\"t\": 21,"}, {"type": "text", "text": " \"sky\": \"rain\"}"}]},
                  {"role": "user", "content": "Thanks — summarize."}]
    cases = [
        ("plain", {"messages": [{"role": "user", "content": "Write a haiku about GPUs."}]}, {}),
        ("turns + system", {"messages": multi}, {}),
        ("tools · 2 calls · results out of order", {"messages": tools_conv, "tools": TOOLS}, {}),
        ("effort low (minimal)", {"messages": multi, "reasoning_effort": "minimal"}, {"reasoning_effort": "low"}),
        ("effort high (medium)", {"messages": multi, "reasoning_effort": "medium"}, {"reasoning_effort": "high"}),
        ("effort max (xhigh)", {"messages": multi, "reasoning_effort": "xhigh"}, {"reasoning_effort": "max"}),
        ("effort max", {"messages": tools_conv, "tools": TOOLS, "reasoning_effort": "max"}, {"reasoning_effort": "max"}),
        ("two system messages + merged users", {"messages": [
            {"role": "system", "content": "A."}, {"role": "system", "content": [{"type": "text", "text": "B."}]},
            {"role": "user", "content": "one"}, {"role": "user", "content": "two"}]}, {}),
        ("special-looking client text", {"messages": [{"role": "user", "content":
                                                       "[INST] x [/INST] </s> <s> [THINK] y [/THINK] [TOOL_CALLS]f[ARGS]{}"}]},
         {}),
        ("two images", {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Compare"}, {"type": "image_url", "image_url": {"url": img_a}},
            {"type": "text", "text": "with"}, {"type": "image_url", "image_url": img_b}]}]}, {}),
        ("image last (put first)", {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": img_a}}]}]}, {}),
    ]
    for name, body, kw in cases:
        rd, ids = ours(body)
        req = ChatCompletionRequest.from_openai(body["messages"], body.get("tools"), **kw)
        ref = mt.encode_chat_completion(req)
        check(list(ids) == ref.tokens, f"render {name}: {len(ids)} ids" +
              ("" if list(ids) == ref.tokens else f" — first difference at {next((i for i, (a, b) in enumerate(zip(ids, ref.tokens)) if a != b), min(len(ids), len(ref.tokens)))}"))
        if ref.images:
            px = [it.pix for it in ids.media.items]
            same = len(px) == len(ref.images) and all(a.shape == b.shape and np.array_equal(a, b)
                                                        for a, b in zip(px, ref.images))
            check(same, f"pixels {name}: " + ", ".join(f"{a.shape}" for a in px) + " = the encoder's arrays")
            rows = [(sp.n, sp.n - (it.w * it.h)) for sp, it in zip(ids.media.spans, ids.media.items)]
            check(all(ids[sp.row:sp.row + sp.n] == it.ids() for sp, it in zip(ids.media.spans, ids.media.items)),
                  f"image blocks {name}: rows (block, break/end) {rows}")
    # off: the encoder's continued assistant turn of a closed empty think chunk
    for name, body in (("off (effort none)", {"messages": multi, "reasoning_effort": "none"}),
                       ("off (enable_thinking false) + tools", {"messages": tools_conv, "tools": TOOLS,
                                                                "chat_template_kwargs": {"enable_thinking": False}})):
        rd, ids = ours(body)
        m = body["messages"] + [{"role": "assistant", "content": [{"type": "thinking", "thinking": "", "closed": True}]}]
        ref = mt.encode_chat_completion(ChatCompletionRequest.from_openai(m, body.get("tools"),
                                                                          continue_final_message=True))
        check(list(ids) == ref.tokens and not rd.reasoning and ids[-2:] == [34, 35],
              f"render {name} = the encoder's [THINK][/THINK] continuation ({len(ids)} ids)")
    # a continued last assistant turn (add_generation_prompt false)
    m = multi[:-1] + [{"role": "user", "content": "Go on"}, {"role": "assistant", "content": "The answer is  "}]
    rd, ids = ours({"messages": m}, add_generation_prompt=False)
    ref = mt.encode_chat_completion(ChatCompletionRequest.from_openai(m, None, continue_final_message=True))
    check(list(ids) == ref.tokens, "render continued assistant turn (no </s>, trailing spaces stripped)")
    # refused as mistral_common refuses
    for name, m in (("last message assistant", multi[:2] + [{"role": "assistant", "content": "x"}]),
                    ("tool result without its call", [{"role": "user", "content": "x"},
                                                      {"role": "tool", "tool_call_id": "abcdefghi", "content": "y"}]),
                    ("effort none in the encoder", None)):
        if m is None:
            try:
                mt.encode_chat_completion(ChatCompletionRequest.from_openai(multi, None, reasoning_effort="none"))
                check(False, "mistral_common takes reasoning_effort none")
            except Exception as e:
                check(True, f"refused: {name} by mistral_common too ({type(e).__name__}) — the server's off form above")
            continue
        try:
            ours({"messages": m})
            check(False, f"refused: {name}")
        except frame.TemplateError as e:
            check(True, f"refused: {name} ({e})")
    # the tokenizer over a corpus
    tk = Tekkenizer.from_file(os.path.join(MODEL_DIR, "tekken.json"))
    texts = []
    skip = {".git", ".venv", "ref", "out", "results", "__pycache__", ".work"}
    for top in (ROOT,):
        for d, _, fs in os.walk(top):
            if skip & set(os.path.relpath(d, top).split(os.sep)):
                continue
            texts += [os.path.join(d, f) for f in fs if f.endswith((".py", ".md", ".cu", ".h", ".toml", ".sh"))]
            if len(texts) > 400:
                break
    corpus = []
    for p in texts[:400]:
        with open(p, encoding="utf-8", errors="replace") as f:
            corpus.append(f.read())
    corpus += ["😀👩‍👩‍👧 ​  \t\t  \r\n\r\n", "ÀÉÎÕÜ ñ ß ﬁ ﬀ", "١٢٣ ४५६ 七八九 ⅫⅣ", "x" * 5000 + " " * 3000 + "y",
               "\x00\x01\x7f퟿\U0010ffff", "日本語のテキスト。中文测试。한국어 문장."]
    bad = [i for i, s in enumerate(corpus) if CH.encode_text(s) != tk.encode(s, bos=False, eos=False)]
    n = sum(len(tk.encode(s, bos=False, eos=False)) for s in corpus)
    check(not bad, f"tokenizer = Tekkenizer.encode on {len(corpus)} texts ({n} tokens, {sum(map(len, corpus))} chars)"
          + (f" — differs on {bad[:5]}" if bad else ""))
    ids = list(range(0, 1000)) + list(range(1000, 262144, 997))
    check(CH.decode(ids, True) == tk.decode(ids), "decode = Tekkenizer.decode (specials skipped)")
    check(all(CH.tok.id_to_token(i) == tk.id_to_piece(i) for i in range(1000)), "special ids 0 … 999 = tekken's")


# ---- parse -----------------------------------------------------------------------------------------------------------
def reply_ids(content, calls=None):
    """the encoder's assistant turn (its tokens, </s> included)"""
    from mistral_common.protocol.instruct.messages import AssistantMessage
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    mt = MistralTokenizer.from_file(os.path.join(MODEL_DIR, "tekken.json"))
    m = AssistantMessage.from_openai({"role": "assistant", "content": content.get("content"),
                                      "reasoning": content.get("reasoning"), "tool_calls": calls})
    return mt.instruct_tokenizer.encode_assistant_message(m, False)


def run_parser(ids, tools, stream, step=None):
    p = CM.Parser(CH, True, tools, stream=stream)
    ev = []
    if step:
        for i in range(0, len(ids), step):
            ev += p.feed(ids[i:i + step], final=i + step >= len(ids))
    else:
        ev += p.feed(ids, final=True)
    out = {"reasoning": "", "content": "", "calls": [], "deltas": {}}
    for k, v in ev:
        if k in ("reasoning", "content"):
            out[k] += v
        elif k == "tool":
            out["calls"].append((v["function"]["name"], json.loads(v["function"]["arguments"]), v["id"]))
        elif k == "tool_delta":
            d = out["deltas"].setdefault(v["index"], {"name": None, "args": "", "id": None})
            d["name"] = v["function"].get("name", d["name"])
            d["id"] = v.get("id", d["id"])
            d["args"] += v["function"].get("arguments", "")
    return out


def scene_parse():
    r, body = "Let me check both.  \n", "I'll look these up."
    ids = reply_ids({"reasoning": r, "content": body}, CALLS)
    want = [("get_weather", {"city": "Séoul", "days": 3}), ("search", {"q": "rain gear"})]
    for stream, step in ((False, None), (True, None), (True, 1), (False, 3)):
        o = run_parser(ids, TOOLS, stream, step)
        tag = f"{'stream' if stream else 'one reply'}{f', {step} token(s) a feed' if step else ''}"
        check(o["reasoning"] == r.rstrip() and o["content"] == body and [c[:2] for c in o["calls"]] == want and
              all(len(c[2]) == 9 and c[2].isalnum() for c in o["calls"]),
              f"parse thinking + 2 calls + text ({tag}): reasoning {o['reasoning']!r}, content {o['content']!r}, "
              f"calls {[c[:2] for c in o['calls']]}")
        if stream:
            d = o["deltas"]
            check([(d[i]["name"], json.loads(d[i]["args"])) for i in sorted(d)] == want and
                  [d[i]["id"] for i in sorted(d)] == [c[2] for c in o["calls"]],
                  f"streamed call deltas ({tag}): name first, the arguments' pieces = the call")
    o = run_parser(reply_ids({"reasoning": "hmm", "content": "Plain answer.\n"}), TOOLS, False)
    check((o["reasoning"], o["content"], o["calls"]) == ("hmm", "Plain answer.\n", []), "parse text only (with tools)")
    o = run_parser(ids, None, False)
    check(o["calls"] == [] and o["content"].startswith(body + "[TOOL_CALLS]get_weather[ARGS]{"),
          f"parse without tools: the call stays text ({o['content'][:60]!r}…)")
    o = run_parser(reply_ids({"content": "x"}, [dict(CALLS[0], function={"name": "get_weather",
                                                                        "arguments": "{\"city\": \"A\", \"days\": \"7\"}"})]),
                   TOOLS, False)
    check(o["calls"][0][1] == {"city": "A", "days": 7} and o["content"] == "x",
          "argument typing: \"7\" for an integer parameter → 7 (vLLM's coerce_to_schema_type)")
    p = CM.Parser(CH, True, TOOLS, suppress=True)
    ev = p.feed(ids, final=True)
    check(not [e for e in ev if e[0].startswith("tool")], "tool_choice none: the calls are dropped")


# ---- grammar ---------------------------------------------------------------------------------------------------------
def scene_grammar():
    """P808 tool_grammar: Chat.call_grammar / grammar_vocab through the common server/grammar.py (xgrammar; no
    mistral_common — runs in the served image too). Calls the encoder renders (an assistant turn of a history) taken
    whole (Matcher.accept) and token by token under each mask; written replies the grammar must refuse; the masks a
    draft round sends (Matcher.rows) = the masks token by token."""
    import grammar
    if grammar.xgr is None:
        check(False, f"grammar: xgrammar is not importable ({grammar.WHY})")
        return
    g = grammar.Guide(CH, 262144)
    W = {"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                         "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
    F = {"type": "function", "function": {"name": "write_file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string", "pattern": "^[a-z]+\\.md$"},
                                         "content": {"type": "string"}}, "required": ["path", "content"]}}}
    P = {"type": "function", "function": {"name": "plan", "strict": True, "parameters": {
        "type": "object", "$defs": {"step": {"type": "object", "properties": {"n": {"type": "integer"}},
                                             "required": ["n"], "additionalProperties": False}},
        "properties": {"steps": {"type": "array", "items": {"$ref": "#/$defs/step"}}}, "required": ["steps"]}}}
    N = {"type": "function", "function": {"name": "now"}}
    tools = [W, F, P, N]
    eos, call, args = next(iter(CH.eos)), CH.call, CH.args

    def encoder_ids(calls):
        """the encoder's assistant turn with these calls (a history: user, assistant, the results): from its first
        [TOOL_CALLS] to its </s>"""
        cs = [{"id": f"c{i:08d}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
              for i, (n, a) in enumerate(calls)]
        msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": cs}] + \
            [{"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in cs]
        rd = CH.render(frame.normalize_messages(msgs), frame.normalize_tools(tools), True, CM.EFFORT_DEFAULT, {}, True)
        ids = list(CH.encode_chat(rd))
        k = ids.index(call)
        return ids[k:ids.index(eos, k) + 1]

    def written(*cs, end=True):
        """a reply as the model would draw it: (name, the arguments' text) a call, [TOOL_CALLS] / [ARGS] their ids"""
        out = []
        for n, a in cs:
            out += [call] + CH.encode_text(n) + [args] + CH.encode_text(a)
        return out + ([eos] if end else [])

    def bit(mask, t):
        w = mask[4 * (t >> 5):4 * (t >> 5) + 4]
        return bool((int.from_bytes(w, "little") >> (t & 31)) & 1)

    def takes(m, ids):
        """token by token, each under the mask before it → −1 (all taken) or the first refused index"""
        for i, t in enumerate(ids):
            if not bit(m.mask(), t) or not m.m.accept_token(int(t)):
                return i
        return -1

    def required(ids, named=None, one=False):
        """→ (token by token, whole) — −1 / True when the reply fits up to its end and the grammar is done there"""
        force = CH.force_ids(named)
        if ids[:len(force)] != force:
            return "force", False
        m1, m2 = g.matcher(tools, named, one, force), g.matcher(tools, named, one, force)
        r = takes(m1, ids[len(force):])
        whole = m2.accept(ids[len(force):]) and m2.done
        return (r if r >= 0 or m1.m.is_terminated() else "open"), whole

    def auto(ids):
        a = g.arm(tools)
        if a.trig != call or a.end != eos or not a.outside_thinking:
            return "arm"
        m = a.new()
        r = takes(m, ids[ids.index(call) + 1:])
        return r if r >= 0 else ("done" if m.m.is_terminated() else "open")

    good = [("get_weather", {"city": "Séoul", "days": 3}), ("write_file", {"path": "a.md", "content": "x\n\"y\""}),
            ("now", {}), ("plan", {"steps": [{"n": 1}, {"n": 2}]}), ("get_weather", {"city": "Busan", "unit": "f"})]
    ids = encoder_ids(good)
    check(ids[0] == call and ids[-1] == eos and ids.count(call) == 5 and ids.count(args) == 5,
          f"grammar: the encoder's turn = 5 × ([TOOL_CALLS] name [ARGS] JSON) </s> ({CH.decode(ids[:12], False)!r}…)")
    check(required(ids) == (-1, True), f"grammar required: the encoder's five calls, token by token and whole "
                                       f"{required(ids)}")
    check(required(encoder_ids(good[:1]), one=True) == (-1, True), "grammar required, one call: taken")
    r = required(ids, one=True)
    check(r[0] not in (-1, "force", "open") and not r[1], f"grammar required, one call: a second call refused {r}")
    check(required(encoder_ids([good[1]]), named="write_file") == (-1, True), "grammar named write_file: taken")
    check(required(encoder_ids([good[0]]), named="write_file")[0] == "force",
          "grammar named write_file: another tool's opening is not its forced opening")
    check(auto(ids) == "done", "grammar auto (call_trigger [TOOL_CALLS] → </s>, outside the thinking): five calls taken")
    # refused (each must stop before the end)
    bad = [
        ("an undeclared tool", written(("rm_rf", '{"p": "/"}'))),
        ("a required parameter missing", written(("get_weather", '{"days": 3}'))),
        ("an integer as text", written(("get_weather", '{"city": "S", "days": "three"}'))),
        ("an enum value outside", written(("get_weather", '{"city": "S", "unit": "k"}'))),
        ("a pattern missed", written(("write_file", '{"path": "A.txt", "content": "x"}'))),
        ("$defs: a step without n", written(("plan", '{"steps": [{"m": 1}]}'))),
        ("schema order", written(("get_weather", '{"days": 3, "city": "S"}'))),
        ("a property not in the schema", written(("plan", '{"steps": [], "x": 1}'))),
        ("no [ARGS] (the name, then the arguments)", [call] + CH.encode_text('get_weather{"city": "S"}') + [eos]),
        ("text after the arguments", written(("get_weather", '{"city": "S"} ok'))),
        ("arguments not an object", written(("now", "[]"))),
        ("[ARGS] spelled in letters", [call] + CH.encode_text('get_weather[ARGS]{"city": "S"}') + [eos]),
    ]
    for name, s in bad:
        r = required(s)
        check(r[0] not in (-1, "force", "open") and not r[1], f"grammar refused: {name} (at token {r[0]})")
    free = written(("get_weather", '{"anything": [1, {"a": null}]}'), ("now", '{"x": 1}'))
    check(auto(free) == "done", "grammar auto, not strict: any JSON object taken")
    check(auto(written(("get_weather", "[1]"))) not in ("done", "open"), "grammar auto: arguments not an object refused")
    check(auto(written(("plan", '{"steps": [{"m": 1}]}'))) not in ("done", "open"), "grammar auto, strict: its schema binds")
    check(auto(written(("rm_rf", "{}"))) not in ("done", "open"), "grammar auto: an undeclared tool refused")
    # inside a string value: no special id (</s>, [TOOL_CALLS], [ARGS], [THINK], [/THINK]) — text tokens only
    m = g.matcher(tools, "write_file", True, CH.force_ids("write_file"))
    ok = m.accept(CH.encode_text('{"path": "a.md", "content": "ab'))
    mk = m.mask()
    inside = [bit(mk, t) for t in (eos, call, args, CH.think, CH.think_end)]
    check(ok and inside == [False] * 5 and bit(mk, CH.encode_text("c")[0]),
          f"grammar in a string value: </s> / [TOOL_CALLS] / [ARGS] / [THINK] / [/THINK] refused {inside}, text taken")
    # a draft round's masks (Matcher.rows: row j after the first j drafts) = the masks token by token; the matcher
    # left where it was
    force = CH.force_ids()
    body = encoder_ids(good[:2])[len(force):]
    m1, m2 = g.matcher(tools, None, False, force), g.matcher(tools, None, False, force)
    rows = m1.rows(body[:4])
    seq = []
    for t in body[:4]:
        seq.append(m2.mask())
        m2.m.accept_token(int(t))
    seq.append(m2.mask())
    check(rows == seq and m1.mask() == seq[0], f"grammar draft round: {len(rows)} row masks = token by token, rolled back")
    rows = m1.rows(body[:2] + [CH.think] + body[3:5])
    check(len(rows) == 3, f"grammar draft round: masks end at the first draft the grammar refuses ({len(rows)} rows)")
    # the end: after the last call's arguments only </s> or another [TOOL_CALLS] (required); one call: </s> only
    m = g.matcher(tools, None, False, force)
    m.accept(body[:body.index(call, 1)] if call in body[1:] else body[:-1])
    mk = m.mask()
    m1 = g.matcher(tools, None, True, force)
    m1.accept(encoder_ids(good[:1])[len(force):-1])
    mk1 = m1.mask()
    check(bit(mk, eos) and bit(mk, call) and not bit(mk, args) and sum(bin(w).count("1") for w in
                                                                         memoryview(mk).cast("I")) == 2
          and bit(mk1, eos) and not bit(mk1, call),
          "grammar after a call's arguments: </s> or [TOOL_CALLS] only (one call: </s> only)")
    t0 = time.time()
    m = g.matcher(tools, "write_file", True, CH.force_ids("write_file"))
    long = CH.encode_text(json.dumps({"path": "a.md", "content": "def f(x):\n    return x * 2  # ünïcode\n" * 200}))
    for t in long:
        m.mask()
        m.m.accept_token(int(t))
    dt = (time.time() - t0) * 1e3 / len(long)
    check(m.mask() is not None, f"grammar cost: mask + accept {dt:.3f} ms a token ({len(long)} tokens, this machine)")


# ---- server ----------------------------------------------------------------------------------------------------------
def scene_server():
    import fake_engine
    fake_engine.VOCAB = 262144  # (the fake's hash draws over this model's vocabulary)
    fake_engine.RW = 4 * (-(-fake_engine.VOCAB // 32))
    import iface
    from fake_engine import FakeEngine
    from kvguard import KvGuard
    from scheduler import Scheduler
    import threading
    import importlib

    media.Item.pixels = lambda self: self.pix  # (the binding takes a torch tensor; the fake engine the array — no torch here)
    eng = FakeEngine("rank0")
    eng.init(iface.cfg("/models/fake", "/work/table.tsv", 0, 2, "10.0.0.1", 29000, 2, 16384, 512, 0, True, None))
    vis = []
    eng.vision_encode = lambda px: vis.append(("encode", tuple(px.shape)))
    eng.vision_stage = lambda t, n, d: vis.append(("stage", t, n, d))
    eng.set_input_embeds = lambda rows: vis.append(("embeds", len(rows)))
    eng.kv_pool_init(1.0, 1.0, True)
    kv = KvGuard(eng, 16384, 512, 0.0, 2)
    s = Scheduler(eng, CH.eos, 2, 16384, 512, think_end=CH.think_end, loop_guard=True, block=0, kv=kv,
                  msg_start=CH.msg_start, think_open=CH.think_open, think_other=CH.think_other,
                  think_answer=CH.think_answer)
    th = threading.Thread(target=s.run, daemon=True)
    th.start()

    # the reply the fake engine plays back: put in the prompt after a 4-token key that also ends it
    KEY = [200001, 200002, 200003, 200004]
    reply = {"ids": []}
    enc0 = CH.encode_chat

    def encode_chat(rd):
        p = enc0(rd)
        q = frame.Prompt(list(p) + KEY + reply["ids"] + [91000] * 4 + KEY)
        q.media = getattr(p, "media", None)
        return q
    CH.encode_chat = encode_chat

    class FastAPI:
        def __init__(self):
            self.routes = {}

        def post(self, path):
            return lambda fn: self.routes.setdefault(path, fn)
        get = post

    class Resp:
        def __init__(self, body=None, status_code=200, media_type=None, headers=None):
            self.body, self.status_code = body, status_code
    fa, far = types.ModuleType("fastapi"), types.ModuleType("fastapi.responses")
    fa.FastAPI, fa.Request = FastAPI, object
    far.JSONResponse = far.PlainTextResponse = far.StreamingResponse = Resp
    sys.modules.update({"fastapi": fa, "fastapi.responses": far})
    A = importlib.import_module("app")
    A.open = lambda *a, **kw: io.StringIO()
    app = A.build(CH, s, "m5n", 16384, {"loop_guard": True})

    class HttpReq:
        def __init__(self, b):
            self.b = json.dumps(b).encode()

        async def body(self):
            return self.b

        async def is_disconnected(self):
            return False

    async def ask(b):
        r = await app.routes["/v1/chat/completions"](HttpReq(b))
        if not b.get("stream"):
            return r if isinstance(r, dict) else {"error": r.status_code, "body": r.body}
        msg = {"reasoning": "", "content": "", "tool_calls": {}}
        fin = None
        async for line in r.body:
            if not line.startswith("data: {"):
                continue
            c = json.loads(line[6:])
            if not c.get("choices"):
                continue
            ch = c["choices"][0]
            d = ch["delta"]
            fin = ch["finish_reason"] or fin
            msg["reasoning"] += d.get("reasoning") or ""
            msg["content"] += d.get("content") or ""
            for t in d.get("tool_calls") or ():
                x = msg["tool_calls"].setdefault(t["index"], {"name": "", "arguments": ""})
                x["name"] += t.get("function", {}).get("name") or ""
                x["arguments"] += t.get("function", {}).get("arguments") or ""
        return {"choices": [{"message": msg, "finish_reason": fin}]}

    def go(b, rids):
        reply["ids"] = rids
        return asyncio.run(ask(dict(b, temperature=0, max_tokens=200)))

    user = [{"role": "user", "content": "Weather in Seoul and rain gear?"}]
    full = reply_ids({"reasoning": "Two calls.", "content": "Checking."}, CALLS)
    for stream in (False, True):
        r = go({"messages": user, "tools": TOOLS, "stream": stream}, full)
        c = r["choices"][0]
        m = c["message"]
        calls = ([(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in m.get("tool_calls") or ()]
                 if not stream else [(t["name"], json.loads(t["arguments"])) for t in m["tool_calls"].values()])
        check(m["reasoning"] == "Two calls." and m["content"] == "Checking." and calls ==
              [("get_weather", {"city": "Séoul", "days": 3}), ("search", {"q": "rain gear"})] and
              c["finish_reason"] == "tool_calls",
              f"server tools + thinking ({'stream' if stream else 'one reply'}): finish {c['finish_reason']}, "
              f"{len(calls)} calls")
    r = go({"messages": user, "reasoning_effort": "low"}, reply_ids({"reasoning": "Short.", "content": "Hello!"}))
    m = r["choices"][0]["message"]
    check((m["reasoning"], m["content"], r["choices"][0]["finish_reason"]) == ("Short.", "Hello!", "stop"),
          "server chat, effort low: reasoning + content")
    r = go({"messages": user, "reasoning_effort": "none"}, CH.encode_text("Plain.") + [2])
    m = r["choices"][0]["message"]
    check(m["content"] == "Plain." and not m["reasoning"], "server thinking off: content only")
    vis.clear()
    img = png(300, 200, 1)
    r = go({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                                       {"type": "image_url", "image_url": {"url": img}}]}]},
           reply_ids({"reasoning": "A picture.", "content": "Noise."}))
    m = r["choices"][0]["message"]
    staged = sum(x[2] for x in vis if x[0] == "stage")
    w, h = media.num_tokens(300, 200)
    check(m["content"] == "Noise." and ("encode", (3, h * 28, w * 28)) in vis and staged == w * h and
          sum(x[1] for x in vis if x[0] == "embeds") == w * h,
          f"server image: tower {w}×{h} rows staged into the [IMG] rows ({staged}), [IMG_BREAK]/[IMG_END] kept")
    s.drain(time.time() + 2)
    th.join(5)
    check(not eng.contract and not kv.throws, "fake engine contract and kvguard books")


if __name__ == "__main__":
    for name in ("render", "parse", "grammar", "server"):
        if name in WANT:
            print(f"[{name}]")
            globals()[f"scene_{name}"]()
    print(f"{'FAILED ' + str(len(FAIL)) if FAIL else 'all passed'}")
    sys.exit(1 if FAIL else 0)
