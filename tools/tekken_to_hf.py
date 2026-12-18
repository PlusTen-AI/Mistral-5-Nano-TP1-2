#!/usr/bin/env python3
"""tekken_to_hf.py — the checkpoint's tekken.json as a Hugging Face tokenizer.json (the same ids: server/m5n_proto/
tekken.py, which the server builds in memory at start), for a tool that wants a tokenizer.json file. The checkpoint
folder stays as it is (read-only): the file goes where OUT says.

    python3 tools/tekken_to_hf.py <checkpoint>/tekken.json OUT/tokenizer.json"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server"))
from m5n_proto import tekken  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    js = tekken.tokenizer_json(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write(js)
    print(f"{sys.argv[2]}: {len(js) / 2**20:.1f} MiB")
