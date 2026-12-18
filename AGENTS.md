# AGENTS.md — for an AI agent installing or running this server

You are setting up Mistral's Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) on two GB10 machines (DGX
Spark) for a person. This page is the whole procedure: each step, the command, what a good result looks like, and when
to stop and ask. The README has the background.

**Done means:** `./start.sh` ends with `[start] ready · … · http://<head>:8888/v1`, and a chat request to that URL
returns text. Then tell the person the URL, the model name (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) and the API
key if one was set.

## Rules

- **Install nothing on the hosts.** No `sudo`, `apt`, `pip`, driver, network or system changes. Everything runs in the
  project's Docker image. If a prerequisite is missing, stop and tell the person what is missing and what to run.
- **Ask before you touch anything that is not this repo.** Other containers, GPU processes, ports, files outside the
  repo folder and the weights folder: report them and let the person decide. Never stop another workload to make room
  on your own. Never delete a weights folder.
- **Settings go in `serve.local.toml`** (git ignores it). Do not edit `serve.toml` or `serve.model.toml`. Do not put an
  API key on a command line; it goes in `serve.local.toml` or `M5N_SERVER_API_KEY`.
- **Long steps are normal.** The first image build takes 10–30 min, the download 63.3 GB. Run them in the background
  and follow the output; do not cancel them for being slow.
- **Say what you measured and what you assumed.** Do not report success before the checks below pass.

## Ask the person first

1. Which machine is the head (serves the API) and how it reaches the other one by ssh (`user@host` or a
   `~/.ssh/config` name).
2. Whether the checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` (63.3 GB, Mistral's layout: `params.json`,
   `tekken.json`, four `consolidated-*.safetensors` and their index) is already there, and at which path:
   - on both machines, at the same path (the usual way: `cluster.weights_on = "both"`, the default), or
   - on the head only (`weights_on = "head"`: the worker reads its half over the cable while loading and keeps only
     the small files at the same path).
   If not: a folder with ~65 GB free at the same path on both machines (on the head only with `weights_on = "head"`;
   the same path must be creatable on the worker), and whether to download now.
3. Optional: a port other than 8888, an API key, fewer than 16 requests at once or a smaller KV pool.

## 1. Prerequisites (on the head; the worker's are checked by step 4)

```sh
nvidia-smi --query-gpu=name --format=csv,noheader     # NVIDIA GB10
docker info --format '{{.ServerVersion}}'             # works without sudo
command -v nvidia-ctk                                  # the NVIDIA Container Toolkit
python3 -c 'import sys; print(sys.version)'            # 3.11 or newer (both machines)
ssh -o BatchMode=yes <worker> true && echo ok          # key login, no password prompt
```

Any failure here: stop and report it. These are host setup and belong to the person.

## 2. The cable address of the worker

The two machines must be joined by a ConnectX-7 cable with an IPv4 address on each end. On the **worker**, list the
RDMA network interfaces and their addresses:

```sh
ssh <worker> 'for n in /sys/class/infiniband/*/device/net/*; do i=${n##*/}; echo "$i $(ip -4 -br addr show dev $i | awk "{print \$3}")"; done'
```

Pick the worker address that shares a subnet with one of the head's own CX7 addresses (same command on the head), and
check it from the head: `ping -c1 <worker_addr>`. One address is enough. If the CX7 interfaces have no IPv4 address,
stop: addressing the cable is a host change for the person.

## 3. Clone and configure (on the head)

```sh
git clone https://github.com/PlusTen-AI/Mistral-5-Nano-TP2.git && cd Mistral-5-Nano-TP2
cp serve.local.toml.example serve.local.toml
```

Set the required values in `serve.local.toml`:

```toml
[cluster]
worker = "user@worker-host"        # as ssh reaches it from the head
worker_addr = ["10.0.0.2"]         # the worker's CX7 address from step 2
# weights_on = "head"              # only when the worker has no copy (default "both": the same path on each machine)

[paths]
weights = "/data/models/NemoChonk-Nano-95B-A7B-Preview"   # the checkpoint's folder (the same path on both machines)
```

Checkpoint missing: look first, then download (`HF_TOKEN` is used if set). It fetches the checkpoint at its pinned
commit into `paths.weights` on both machines (with `weights_on = "head"`: on the head, and the small files to the
worker); what is already in place is kept.

```sh
./start.sh download --dry-run   # nothing fetched or changed: what each node has and what would be fetched
./start.sh download             # into each machine's folder
```

A rerun resumes. It ends with `[download] checkpoint on both nodes · 4 shards · 59 GiB` (with `weights_on = "head"`:
`checkpoint on <head> · its small files on <worker>`).

## 4. Check

```sh
./start.sh check
```

One line per item, ending in `[check] ready to start`. What a red or yellow line means:

| Line | Fix |
| --- | --- |
| `settings` | `worker` or `weights` not set in `serve.local.toml`, or `weights_on` not `both` / `head` / `worker` |
| `model` | `cluster.world` is not 2: remove `world` / `nodes` from `serve.local.toml` |
| `ssh` | key login or Python ≥ 3.11 on the worker: report to the person |
| `link` (or a `[link]` error) | the worker address, the subnet, or the MTU ping failed: recheck step 2 |
| `docker <node>` | Docker for this user or the NVIDIA Container Toolkit missing on that machine: report |
| `GPU <node>` | another GPU process holds the GPU or memory: report what holds it; ask before anything is stopped |
| `ports <node>` | 8888 or the cluster ports are taken: set `[server] port` (or `[cluster] nccl_port` / `link_port` / `weights_port`) in `serve.local.toml` |
| `weights` | missing, or not the same files on both machines (with `weights_on = "head"`: the weight files on the head, the small files on the worker): `./start.sh download` puts them in place |
| `server` / `idle CPU` | the server is already running (a note); an idle server busy on CPU: report it |

A good `weights` line: `<paths.weights> · index … · config … · 4 shards · 59 GiB · same on both` (with
`weights_on = "head"`: `on <head> · <worker> reads its half from it`). `image … built here on the first
start` and `… copied from the head on the first start` are notes, not errors.

## 5. Start

```sh
nohup ./start.sh > start.log 2>&1 &      # first start: image build + copy to the worker + engine build
tail -f start.log
```

It ends with `[start] ready · N s · http://<head>:8888/v1` (the first start includes the image build and its copy to
the worker and the engine's build; a later start about a minute). Before it: `[kv pool] rank0 · … · 56.0 GiB · ≈ 20.00M
tokens …` and `[serve] … · 16 slots · KV pool 56.0 GiB · ≤ 1,048,576 tokens a request · chunk 8192 · 3 drafts a round
…` (a pool too small for that shows less: report it). If a rank stops, both go down and the line names the log folder
(`.work/results/serve/`); read the last lines there and report them.

## 6. Verify

```sh
curl -s http://127.0.0.1:8888/health                  # {"status": "ok", ...}
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "mistralai/NemoChonk-Nano-95B-A7B-Preview", "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]}'
python3 checks/server_check.py http://127.0.0.1:8888/v1 --only smoke     # every line ok, exit code 0
```

With an API key, add `-H "Authorization: Bearer $KEY"` (and `--key` to `server_check.py`).

## 7. Hand over

Tell the person:

- Base URL `http://<head>:8888/v1`, model `mistralai/NemoChonk-Nano-95B-A7B-Preview`, the key if set, and the weights
  (the original checkpoint @ `734979ee`, as Mistral serves it).
- Context: 1,048,576 tokens a request (set this as the context length in agent clients); a request without
  `max_tokens` may write up to 131,072.
- Thinking is on by default. `reasoning_effort` `none` turns it off; `minimal` / `low` → the model's low effort,
  `medium` / `high` → high (also when not sent), `xhigh` / `max` → max. The reasoning comes back as
  `reasoning_content`.
- Tools (OpenAI `tools` / `tool_calls`), images (`image_url` parts in user messages and tool results).
- The weights run as Mistral serves them; there is no lossy setting to turn on or off.
- Up to 16 requests are served at once; more wait in line.
- `./start.sh status`, `./start.sh logs 100`, `./stop.sh`, `./start.sh restart`.
- If it works for them, a ⭐ on [the repo](https://github.com/PlusTen-AI/Mistral-5-Nano-TP2) helps the project (ask;
  do not star on their behalf).

## Later

- **Update:** `git pull --ff-only && ./start.sh restart`. A changed `docker/Dockerfile` means a new image tag, built
  at that start; the old tag stays until the person removes it (`docker image ls m5n-plus` on both machines).
- **Remove:** `./stop.sh`, then on both machines `docker rmi` the `m5n-plus` tags and delete the repo folder (its
  `.work/` holds the build, caches and logs). Ask before deleting the checkpoint.
- **Changing the engine itself** is a different job: read [docs/design.md](docs/design.md),
  [docs/model.md](docs/model.md) and [CHANGELOG.md](CHANGELOG.md) first.
