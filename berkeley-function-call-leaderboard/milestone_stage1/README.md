# BFCL Turn-Level Milestone Stage-1 Experiment

Chinese run guide: [`RUN_GUIDE.md`](RUN_GUIDE.md)

Detailed experiment flow: [`achieve_datail.md`](achieve_datail.md)

This package implements the stage-1 experiment described in the project notes:

- build a turn-level milestone graph from one BFCL multi-turn ground-truth case;
- store a Situation Summary and Tool Summary on each edge;
- permit parallel edges between the same node pair when their situations differ;
- run the same case repeatedly while keeping graph memory between episodes;
- select the nearest outgoing edge by Situation Summary and inject that edge's
  Tool Summary;
- validate the current BFCL turn, then navigate to the selected edge's target;
- evolve an edge's Tool Summary from both successful and failed trajectories;
- associate each failed attempt with the situation-selected transition edge
  and, by default, start the next episode immediately.

The package imports BFCL datasets, backend classes, and official state/response
checkers. It does not modify BFCL source files.

## Design invariants

1. Ground-truth calls are never provided to the acting agent or online
   milestone extractor. The failure-memory Writer may compare a failed agent
   trajectory with the same turn's stored GT successful trajectory before the
   Merger updates Tool Summary.
2. Milestones are generated once per execution attempt, not per tool step.
3. `NO_NEW_MILESTONE` is represented by a self-loop.
4. Online milestone text is trajectory evidence, not a navigation key. Before
   execution, Situation Summary similarity selects one of the current node's
   outgoing edges. The immutable turn timeline supplies the target milestone
   to the Situation Summary prompt; it is used to generate
   `pending_objective` and is not emitted as a summary field.
5. A trajectory updates an existing edge only when its Situation Summary has
   cosine similarity at least `situation_merge`; otherwise it creates a
   parallel edge.
6. A failed attempt is stored on the selected transition edge and immediately
   evolves that edge's Tool Summary through a trajectory Writer followed by
   JSON `ADD`/`REFINE`/`EDIT` merge operations. By
   default it ends the episode; setting `terminate_on_first_failure=false`
   enables same-turn retries with the updated summary.
7. Every episode resets the BFCL environment and chat state. Only graph memory
   persists.
8. BFCL validates the active turn's calls, state, and response. On success,
   graph navigation follows the situation-selected edge target; if no edge
   passes retrieval, the immutable GT timeline target is the fallback.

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
