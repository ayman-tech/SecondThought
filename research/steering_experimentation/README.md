# Steering experimentation

Start with the [final report](../../reports/final/report.md#33-synthetic-workplace-benchmark) for the results and the [frozen benchmark dataset](../../data/workplace_eval/formality-synthetic-v1.jsonl) for the 40 development and 119 test messages. The website runs Qwen activation steering. The browser extension runs the separate, fine-tuned T5 rewrite service.

## How the website uses steering

1. The Explore page sends the input, task and selected vector strengths to `POST /api/v2/lab/runs/stream`. [Frontend](../../website/frontend/assets/steering.js) · [API](../../website/api/server.py)
2. The backend resolves the vector IDs through the [Qwen runtime catalog](../../artifacts/catalog/qwen2_5_0_5b.json). The catalog points at the versioned tensors in the repository's root [artifacts directory](../../artifacts/README.md).
3. [ExploreRewriter](../../website/api/layers.py) runs frozen Qwen2.5-0.5B-Instruct. The [steering hooks](../../src/secondthought/lab/interventions.py) add the selected vectors, scaled by alpha, to the chosen decoder blocks for that request. Alpha zero leaves the activations unchanged and still runs the rewrite prompt.

The website reads the root catalog and its tensors at runtime. The notebooks and scripts here produce, verify or evaluate those assets offline. For a fresh checkout, use the [website setup](../../website/README.md#run).

## What lives here

| Location | Purpose |
| --- | --- |
| [benchmarks/](benchmarks/) | Reproduce the current formality sweep and guarded T5 comparison. Also contains the earlier layer-11 sweep and its shared scoring helpers. |
| [All-layer extraction and publication](ALL_LAYER_CATALOG.md) | Prepare paired feature data, extract vectors with `extract_lab_vectors.py`, and publish or verify a catalog with `promote_lab_catalog.py` and `verify_lab_catalog.py`. |
| [empathy/](empathy/) and [synthetic workbench](../../docs/SYNTHETIC_EXPERIMENTS.md) | Synthetic pair preparation and isolated experiments. These workflows can call a teacher model when explicitly requested. |
| [historical/](historical/) | The original GYAFC and ParaDetox exploration, extraction, and generation notebooks. Some cells use paths from the original machine. |
| [artifacts/](artifacts/) | Research outputs and extraction staging, including `lab_v1/` and historical results. Runtime tensors are promoted separately to the repository's root `artifacts/`. |

The model-agnostic [research runner](run_experiment.py) can extract and compare directions for other paired datasets or models. Use the [feature preparation guide](../../docs/FEATURE_EXTRACTION.md) for the pinned Qwen catalog, including the required data sources and splits.

## Reproduce the report benchmark

Run these commands from the repository root after [setting up the evaluation dependencies](../../website/README.md#run). The frozen dataset already contains the accepted messages, reference rewrites and required terms. Reusing it avoids teacher calls. The references are synthetic and the inputs passed structural checks. There was no independent human review.

```bash
dataset=data/workplace_eval/formality-synthetic-v1.jsonl
qwen_run=evaluation/submission-qwen
t5_run=evaluation/submission-t5

uv run --locked --extra evaluation python -m research.steering_experimentation.benchmarks.formality_benchmark \
  --stage sweep --dataset "$dataset" --output "$qwen_run" --device mps
uv run --locked --extra evaluation python -m research.steering_experimentation.benchmarks.formality_benchmark \
  --stage score --output "$qwen_run"
uv run --locked --extra evaluation python -m research.steering_experimentation.benchmarks.formality_benchmark \
  --stage plot --output "$qwen_run"
```

The reported Qwen run used MPS with float32 and equal-token-length batches. The sweep checks batched generation against single-request generation before running. Use `--device cpu` if MPS is unavailable. Run time depends on hardware. The sweep varies one of 24 layers and eight nonzero strengths, plus one shared prompt-only result per input, for 30,687 rewrites. Layer 11 at α = +0.5 was fixed before the benchmark. The rest of the grid is exploratory.

For the T5 run, install the local `both-t5`, `formalize-t5` and `t5-small-paradetox` checkpoints under `models/`. The runner includes comparison configurations. The report's **Fine-Tuned-T5** result uses only `joint_guarded`: the extension's `both-t5` checkpoint, running detoxification and formalization with a value check after each pass. This evaluates rewriting after a request, outside browser trigger selection.

```bash
uv run --locked --extra evaluation python -m research.steering_experimentation.benchmarks.finetuned_benchmark \
  --dataset "$dataset" --output "$t5_run"
uv run --locked --extra evaluation python -m research.steering_experimentation.benchmarks.formality_insights \
  --output "$qwen_run" --t5-output "$t5_run"
```

Read `summary.csv` for formality, source similarity, recognized-value recall and required-term recall. The comparison checks that the datasets match and uses scenario-family bootstrap intervals. The analysis screens for a setting on development data and reports how it held up on test families. Those screening rules were chosen after an interim look at test results.

Keep raw generations, scorer caches, teacher responses and working plots in the ignored `evaluation/` directory. The selected submission figures are under [reports/final/images/](../../reports/final/images/). Use a fresh output directory when changing benchmark code, model settings or inputs, since run manifests bind those settings to the recorded results.
