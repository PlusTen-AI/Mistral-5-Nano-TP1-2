#!/usr/bin/env python3
"""chat_check.py — the reply parser streaming its tool calls as the Mistral fork streams them, without a GPU
(tokenizers; the rest of the chat side: tools/check_chat.py):
  python3 engine/tests/chat_check.py --model <dir>     (<dir>: the checkpoint's tekken.json)
Replies are written as ids the way the model draws them: [THINK], [/THINK], [TOOL_CALLS], [ARGS] and </s> as their
token ids, every other letter BPE.
  C. live tool-call streaming (stream= on; the fork's streaming — vllm/parser/engine/parser_engine.py
     _handle_arg_chunk, streaming_parser_engine.py _feed_args_char; common server/toolcheck.py): a call, a long call,
     arguments the schema types ("7" → 7: the stream sends the text as written, the call its typed arguments), two
     calls, a call without arguments, text after the arguments, a call cut by max_tokens, arguments that are not an
     object, the end token inside a string — streamed id by id and three ids at a time: the same parse as not
     streamed, each call's pieces joined = its arguments as written (what the fork's stream sends), no text between
     a call's header and its last piece; one call (max_calls) and not streamed: whole, as before.
  R. response_format's grammar (xgrammar): the answer after [/THINK] is the schema's JSON.
  --part C|R runs one part."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # the model folder (or an export)
SERVER = os.path.join(ROOT, "server")
COMMON = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "common", "server")  # (tree layout; absent in an export)
sys.path[:0] = [SERVER] + ([COMMON] if os.path.isdir(COMMON) else [])
import proto  # noqa: E402  (the model's proto/ first; the tree's common proto/ joined to it)

if os.path.isdir(os.path.join(COMMON, "proto")):
    proto.__path__.append(os.path.join(COMMON, "proto"))
import chat_model as M  # noqa: E402
import toolcheck  # noqa: E402

FAILS = []
TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}]


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def ids_of(c, parts):
    """a written reply: a list of strings — THINK, THINK_END, CALLS, ARGS, EOS the token ids, the rest BPE"""
    sp = {"THINK": c.think, "THINK_END": c.think_end, "CALLS": c.call, "ARGS": c.args, "EOS": next(iter(c.eos))}
    out = []
    for p in parts:
        out += [sp[p]] if p in sp else c.encode_text(p)
    return out


def part_c(c):
    big = json.dumps({"path": "a/b.md", "content": "".join(
        f'line {i}: "q" \\ {{x}} [y] <b>{chr(0x4e00 + i % 50)}</b>\t\n' for i in range(600))}, ensure_ascii=False)
    runs = [  # (name, parts, finish, live calls, {index: the arguments as written} — what the fork streams)
        ("a call", ["THINK", "plan", "THINK_END", "Sure.", "CALLS", "write_file", "ARGS", '{"path": "a.md"}', "EOS"],
         "stop", 1, {0: '{"path": "a.md"}'}),
        (f"a long call ({len(big)} characters)", ["CALLS", "write_file", "ARGS", big, "EOS"], "stop", 1, {0: big}),
        ("typed arguments (\"7\" → 7)", ["CALLS", "write_file", "ARGS", '{"path": "x", "mode": "7"}', "EOS"], "stop", 1,
         {0: '{"path": "x", "mode": "7"}'}),
        ("two calls", ["CALLS", "write_file", "ARGS", '{"path": "a"}', "CALLS", "ls", "ARGS", "{}", "EOS"], "stop", 2,
         {0: '{"path": "a"}', 1: "{}"}),
        ("a call without arguments (its header, arguments \"\")", ["CALLS", "ls", "EOS"], "stop", 1, {0: ""}),
        ("text after the arguments", ["CALLS", "write_file", "ARGS", '{"path": "a"} and more', "EOS"], "stop", 1,
         {0: '{"path": "a"} and more'}),
        ("cut by max_tokens inside the arguments", ["Sure.", "CALLS", "write_file", "ARGS", '{"path": "a', ],
         "length", 1, None),
        ("arguments that are not an object", ["CALLS", "write_file", "ARGS", "[1, 2]", "EOS"], "stop", 1, None),
        ("the end token inside a string", ["CALLS", "write_file", "ARGS", '{"path": "a', "EOS"], "stop", 1, None),
    ]
    for name, parts, fin, want_live, streamed in runs:
        ids = ids_of(c, parts)
        for step in (1, 3):
            bad, st = toolcheck.stream_check(M.Parser, c, ids, tools=TOOLS, step=step, final=fin, streamed=streamed)
            ok = not bad and st["live"] == want_live
            check(ok, f"C {name} (step {step}): {st}" + ("" if ok else f" — {bad[:2]}"))
        if name.startswith("a long"):
            check(st["pieces"] > 100, f"C long call: {st['pieces']} argument pieces (live, not one)")
    ids = ids_of(c, ["CALLS", "write_file", "ARGS", '{"path": "a"}', "EOS"])
    bad, st = toolcheck.stream_check(M.Parser, c, ids, tools=TOOLS, max_calls=1)
    check(not bad and st["live"] == 0 and st["whole"] == 1, f"C one call (parallel_tool_calls false): whole {st}")
    bad, st = toolcheck.stream_check(M.Parser, c, ids, tools=TOOLS, suppress=True)
    check(not bad and st["live"] == 0 and st["whole"] == 0, f"C tool_choice none: no call {st}")
    ev = toolcheck.feed(M.Parser, c, ids, False, TOOLS, False, 1)
    check([k for k, _ in ev] == ["tool_delta", "tool"], f"C not streamed: the call whole {[k for k, _ in ev]}")


def part_r(c):
    """R. response_format's grammar on the real vocabulary (common toolcheck.rf_check, xgrammar): the answer — after
    [/THINK] with thinking, as the fork's structured output waits for the reasoning's end (parser_engine.py
    is_reasoning_end 793-812, wait_for_reasoning) — the schema's JSON and the end token taken, other text refused"""
    cases = [("the JSON", ids_of(c, ['{"a": 5}', "EOS"]), True),
             ("JSON without the required key", ids_of(c, ['{"b": 5}', "EOS"]), False),
             ("text", ids_of(c, ["Hello", "EOS"]), False)]
    for name, ok in toolcheck.rf_check(c, len(c.grammar_vocab()[0]), cases):
        check(ok, f"R {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--part", choices=("C", "R"), help="one part only")
    a = ap.parse_args()
    c = M.Chat(a.model)
    if a.part in (None, "C"):
        part_c(c)
    if a.part in (None, "R"):
        part_r(c)
    print(f"[chat_check] {'FAIL ' + str(len(FAILS)) if FAILS else 'all passed'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
