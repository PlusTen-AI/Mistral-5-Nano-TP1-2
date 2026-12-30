#!/bin/bash
# draft_lr_make.sh — P3306 mtp_lrhead / P3307 dfl_lrhead's factor, made on one GB10 inside the engine's container (cwd =
# the engine tree, the checkpoint at /models, the DFlash-2 drafter at /draft when it is used): calibration replies at
# world 1 with the draft-head inputs dumped (engine/tests/step_prof.py --replies, the served sampling, the drafter
# chooser; M5N_PROF_GDUMP), then tools/draft_lowrank.py → <out> (lr.json, lr_a.bin, lr_b.bin; the engine reads it from
# draft_lr/ beside the tensor table, or M5N_DRAFT_LR). Derived data: made once per checkpoint, nothing downloaded.
#   tools/draft_lr_make.sh <out dir> <work dir> <contents> [unit json] [tokens a reply]
#   contents: step_prof --content's list — the model's own answers plus ~15–30 % general text (e.g. chat requests at
#   the default and low effort, "continue this text" requests of general text, engine/tests/prose_ko_prompt.json)
#   unit json: engine/tests/test_lrhead.py --json's µs table (the shortlists' slices picked from it; none: 2 / 2)
set -euo pipefail
out=${1:?out dir}; w=${2:?work dir}; content=${3:?contents}; unit=${4:-}; nrep=${5:-512}
mkdir -p "$w"
rm -f "$w"/gd.r0.bin "$w"/gd.dfl.r0.bin
python3 tools/tensor_table.py /models "$w/table1.tsv" --world 1 >/dev/null
M5N_WORLD=1 M5N_PROF_GDUMP="$w/gd" M5N_PROF_GDUMP_CAP=98304 M5N_DRAFT_LR=off \
  python3 engine/tests/step_prof.py --seqs 1 --ctx 0 --replies "$nrep" --model /models --table "$w/table1.tsv" --rank 0 \
    --prompts engine/tests/prof_prompts.json --content "$content" --variants 'cal='
python3 tools/draft_lowrank.py /models "$out" --states "$w/gd.r0.bin" --dstates "$w/gd.dfl.r0.bin" --holdout 8 \
  ${unit:+--unit "$unit"} --alt '1024/2,4096/2,2048/32,128/2,512/2,256/16,256/32' \
  --note "draft_lr_make.sh: step_prof --replies $nrep at world 1 over: $content"
rm -f "$w"/gd.r0.bin "$w"/gd.dfl.r0.bin
