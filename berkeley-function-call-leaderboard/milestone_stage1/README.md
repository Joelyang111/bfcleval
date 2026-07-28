# BFCL Turn-Level Milestone Stage-1 Experiment

Chinese run guide: [`RUN_GUIDE.md`](RUN_GUIDE.md)

Detailed experiment flow: [`achieve_datail.md`](achieve_datail.md)

This package implements the stage-1 experiment described in the project notes:

- build a turn-level milestone graph from one BFCL multi-turn ground-truth case;
- store a Situation Summary and Tool Summary on each edge;
- permit parallel edges between the same node pair when their situations differ;
- run the same case repeatedly while keeping graph memory between episodes;
- select the nearest milestone by embedding, then validate that selected
  node with the official BFCL state checker;
- update an edge only after BFCL turn validation and correct graph selection;
- store each failed attempt on the last confirmed milestone node and, by
  default, start the next episode immediately.

The package imports BFCL datasets, backend classes, and official state/response
checkers. It does not modify BFCL source files.

## Design invariants

1. Ground-truth calls are used only for offline graph construction and teacher
   validation. Online milestone extraction receives the agent's actual calls.
2. Milestones are generated once per user turn, not per tool step.
3. `NO_NEW_MILESTONE` is represented by a self-loop.
4. Embedding ranks all milestone nodes first. The BFCL state checker then
   validates only the nearest node; a mismatch is not allowed to update edges.
5. A successful trajectory updates an existing edge only when its Situation
   Summary has cosine similarity at least `situation_merge`; otherwise a new
   parallel edge is created.
6. A failed attempt is stored on the current node. By default it ends the
   episode; setting `terminate_on_first_failure=false` enables same-turn
   retries within the cumulative BFCL step limit.
7. Every episode resets the BFCL environment and chat state. Only graph memory
   persists.

## Providers

The default memory generator uses an OpenAI-compatible LLM:

- `generator.provider=openai_compatible`
- `embedding.provider=sentence_transformers`
- `embedding.model=all-MiniLM-L6-v2`
- `agent.provider=gt`

Real experiments should use semantic providers:

```json
{
  "generator": {
    "provider": "openai_compatible",
    "model": "YOUR_CHAT_MODEL",
    "base_url": "https://YOUR_ENDPOINT/v1",
    "api_key_env": "OPENAI_API_KEY",
    "temperature": 0.0
  },
  "embedding": {
    "provider": "openai_compatible",
    "model": "YOUR_EMBEDDING_MODEL",
    "base_url": "https://YOUR_ENDPOINT/v1",
    "api_key_env": "OPENAI_API_KEY"
  },
  "agent": {
    "provider": "model",
    "model": "gpt-4o-mini-2024-07-18"
  }
}
```

The default embedding model runs locally and produces normalized
384-dimensional vectors.

## Build the ground-truth graph

Run commands from the BFCL repository root:

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.example.json \
  build-gt \
  --case-id multi_turn_base:multi_turn_base_0 \
  --output milestone_stage1/artifacts/base_0_graph.json
```

## Validate the repeated-episode flow without API calls

```bash
python3 -m milestone_stage1.cli \
  --config milestone_stage1/config.example.json \
  run \
  --graph milestone_stage1/artifacts/base_0_graph.json \
  --case-id multi_turn_base:multi_turn_base_0 \
  --episodes 3 \
  --mode full \
  --agent gt \
  --output-dir milestone_stage1/artifacts/base_0_validation
```

## Run the three experiment groups

Use the same immutable GT graph as the input to each group:

```bash
python3 -m milestone_stage1.cli --config real.json run \
  --graph milestone_stage1/artifacts/base_0_graph.json \
  --mode baseline --agent model --output-dir milestone_stage1/artifacts/baseline

python3 -m milestone_stage1.cli --config real.json run \
  --graph milestone_stage1/artifacts/base_0_graph.json \
  --mode milestone_only --agent model --output-dir milestone_stage1/artifacts/milestone

python3 -m milestone_stage1.cli --config real.json run \
  --graph milestone_stage1/artifacts/base_0_graph.json \
  --mode full --agent model --output-dir milestone_stage1/artifacts/full
```

Never feed a graph mutated by the full experiment into the baseline or
milestone-only group.

## Outputs

Each run writes:

- `config.json`
- `graph.json`
- `episode_traces.jsonl`
- `episode_metrics.csv`
- `edge_metrics.csv`
- `success_trajectories.jsonl`
- `failure_trajectories.jsonl`
- `summary.json`
- `learning_curve.svg`

## Tests

```bash
python3 -m unittest discover -s milestone_stage1/tests -v
```
