# Harbor parity runs

This branch adds what is needed to compare TavernBench on its original harness with the
[Harbor adapter](https://github.com/mingyin1/adapters/tree/tavernbench-adapter/src/tavernbench)
([harbor-index/adapters#34](https://github.com/harbor-index/adapters/pull/34)) under the same conditions.
The benchmark's tasks, labels and scorer are unchanged: every file under `tavernbench/data/` and
`tavernbench/tavernbench/score.py` is identical to tag `v1.0.0`, the release the adapter pins.

## Why a new runner

The released runners ask a model once per task. `run_claude` already uses the Claude Code CLI, but as a single
call without tools and with the benchmark's system prompt. Harbor runs Claude Code as an agent: it works in a
container, may use its tools, and writes the answer to `/app/answer.json`. Comparing a tool-less call with an
agent would measure the agent setting, not the harness.

`tavernbench/run_agent.py` therefore runs, on the original side, exactly what Harbor's `claude-code` agent runs
(Harbor 0.27.0):

| | Harbor | This runner |
|---|---|---|
| Instruction | the task's `instruction.md` | the same file, read from `--harbor-tasks` |
| Environment | the task image (`python:3.13-slim` plus a few packages) | the same image definition plus Claude Code (`Dockerfile.agent`) |
| Agent | `claude-code` at a pinned version, `disable_web_search=true` | the same version; the same setup and launch scripts, each run with `docker exec ... bash -c` behind Harbor's pipefail prefix, with the same environment and CLI flags (`--cli-flags` takes the flags Harbor builds, e.g. with `reasoning_effort`) |
| Limits | 600 s, 1 CPU, 2 GB | the same |
| Network | while the agent runs, only the model API host: the tasks set `[agent] network_mode = "allowlist"` and Harbor adds the agent's inference host (that of `ANTHROPIC_BASE_URL`), enforced by Harbor's Docker egress-control sidecar | the same sidecar, built from Harbor's own files, with the same host (`--egress-image`; `--check-network` checks it) |
| Answer | `/app/answer.json` | the same |
| Failed runs | a timeout or a non-zero exit is graded on the answer left; a run that ended in a model-API error (rate limit, overload, lost connection, authentication) gets no valid reward and counts as 0 | the same: before scoring, each failed run is classified with Harbor's own classifier and those rows get an `error` field, which the scorer counts as 0 |
| Scoring | `tests/score.py`, a port of `tavernbench.score` | `tavernbench.score`, unchanged |

Both sides leave out the scorer's per-call checks (token budget, cut-off calls); they describe one model call and
have no meaning for an agent run.

## Results

Parity ran on the adapter's 30-task `parity` subset of the evaluation set, with Claude Code 2.1.330 and
`deepseek-v4.1-flash` through the Harbor team's parity API, three runs per side, the agent limited to the model API
on both sides. Accuracy (%), mean ± SEM: original 68.89 ± 4.84 (runs 60.00, 76.67, 70.00), Harbor 64.44 ± 1.11
(runs 66.67, 63.33, 63.33). The run ranges overlap. Details are in the adapter README's parity section; results and
logs are on the [`parity-results`](https://github.com/mingyin1/adapters/tree/parity-results/runs/parity-isolated)
branch.

The first runs on this branch were made before the network limit existed. The agents' containers had open
internet access, some agents used it, and one copied its task's label from this repository. Those runs (original
67.78 ± 2.94, Harbor 72.22 ± 4.84) are withdrawn and kept on the results branch under `runs/parity` only for the
record.

## Reproduce

The parity runs were made by a GitHub Actions workflow on the `parity-ci` branch of
[mingyin1/adapters](https://github.com/mingyin1/adapters/tree/parity-ci) (see `parity/README.md` there). Before
any run it checks, with Harbor's own code, that this runner sends the same scripts and environment as Harbor's
`claude-code` agent and that both sides give the agent the same instruction for every task. It then runs both
sides on GitHub-hosted runners, applies Harbor's error policy to this side, scores it with `tavernbench.score`,
and publishes the results and a summary to the `parity-results` branch.

By hand: generate the Harbor tasks in a checkout of the adapters repository. This side needs the `eval` tasks
(it reads their instructions); the Harbor side runs the `parity` subset.

```bash
cd src/tavernbench
uv run tavernbench --output-dir ../../datasets/tavernbench                                  # eval, for this side
uv run tavernbench --split parity --output-dir ../../datasets/tavernbench-parity            # the 30 parity tasks
cd ../..
```

Build the agent image and run one pass over the 30 parity tasks (in this repository, from `tavernbench/`):

```bash
docker build -f harbor_parity/Dockerfile.agent --build-arg CLAUDE_CODE_VERSION=2.1.330 \
  -t tavernbench-agent:2.1.330 harbor_parity
# Harbor's egress-control sidecar, from the build context Harbor 0.27.0 uses (uv tool install harbor==0.27.0)
docker build -t tavernbench-egress:harbor-0.27.0 "$("$(uv tool dir)/harbor/bin/python" -c \
  'from harbor.environments.docker import EGRESS_CONTROL_SIDECAR_CONTEXT_PATH as p; print(p)')"

export ANTHROPIC_API_KEY=<parity API key> ANTHROPIC_BASE_URL=https://app.ppapi.ai
python -m tavernbench.run_agent --check-network --image tavernbench-agent:2.1.330 \
  --egress-image tavernbench-egress:harbor-0.27.0      # only app.ppapi.ai may answer
python -m tavernbench.run_agent --set data/eval \
  --harbor-tasks /path/to/adapters/datasets/tavernbench \
  --image tavernbench-agent:2.1.330 --egress-image tavernbench-egress:harbor-0.27.0 \
  --model deepseek-v4.1-flash --jobs 4 --keep-logs \
  --ids "$(ls /path/to/adapters/datasets/tavernbench-parity | tr a-z A-Z | paste -sd,)" \
  --out answers/original_run1/answers.jsonl
```

Apply Harbor's error policy (`parity/error_policy.py` on the adapters fork's `parity-ci` branch, run with Harbor's
Python) and score:

```bash
"$(uv tool dir)/harbor/bin/python" /path/to/adapters/parity/error_policy.py \
  --run-agent tavernbench/run_agent.py \
  --answers answers/original_run1/answers.jsonl --out answers/original_run1/graded_answers.jsonl
python -X utf8 -m tavernbench.score --set data/eval --answers answers/original_run1/graded_answers.jsonl
```

Repeat with `original_run2` and `original_run3`. The printed `accuracy` is the score of the run.

The Harbor side, from the adapters repository, with the same two variables set:

```bash
harbor run -p datasets/tavernbench-parity -a claude-code -m anthropic/deepseek-v4.1-flash \
  --ak version=2.1.330 --ak disable_web_search=true -n 4
```
