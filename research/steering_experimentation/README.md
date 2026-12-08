# Model-agnostic activation steering

For the website's pinned Qwen catalog pipeline, use `extract_lab_vectors.py`
and `promote_lab_catalog.py`. Fluency now uses that same all-layer pipeline;
see [dataset preparation and reproduction](../../docs/FLUENCY_EXTRACTION.md).
The [expanded feature pipeline](../../docs/FEATURE_EXTRACTION.md) adds pinned
adapters for simplification, conciseness, empathy and politeness using the same
mean-difference extraction and catalog publication workflow.
The general research runner below produces separate experimental artifacts.

For configurable synthetic low/high pairs, use the
[synthetic experiment workbench](../../docs/SYNTHETIC_EXPERIMENTS.md). It plans
scenario splits, generates or imports teacher responses, prepares pairs, extracts
all layers, and publishes an isolated catalog for website testing.

Start the current feature-by-feature experiment with
[the empathy notebook](empathy_synthetic_steering.ipynb): a fixed empathy contrast,
50 fixed original messages, teacher-generated empathetic rewrites, pair review,
JSONL/CSV export, all-layer extraction, and an isolated website catalog. The source
is checked verbatim; these are parallel rewrites, not prompt/reply pairs. Exact
teacher prompts from the earlier three-pair pilot can be reused with provenance.
Set the teacher model and credentials before running its generation cell. It does
not generate paid teacher calls until the generation cell is run. The final cells
load Qwen to extract 48 vectors and print commands for the test website on port
8004, while preserving the normal serving catalog.

For the quickest **100 synthetic empathy pairs → all-layer vectors → website**
test, use the existing CLI's `empathy-generate` and `empathy-extract --activate`
commands. See [the two-command guide](empathy/README.md) for `.env` setup,
automatic pair preparation and synthetic-only/mixed-data selection. This path
uses all valid synthetic pairs for extraction and the existing EPITOME held-out
split for ordering diagnostics, without a mandatory manual-review stage.

For the reviewed **original → empathetic rewrite** workflow, use
[the empathy follow-up notebook](empathy_controlled_steering.ipynb) and its
[design/run guide](empathy/README.md). The active `original-v3` recipe keeps the
source verbatim and generates only the empathetic target. Pair review, all-layer
extraction and isolated website publication are separate steps. Both empathy
notebooks share `data/synthetic/empathy/responses.sqlite3`, with one combined
`pairs.csv` export; experiment recipes and splits remain separate.

`run_experiment.py` learns a target-minus-source direction from any paired-text
dataset, ranks every decoder layer with mean and final-token pooling on a disjoint
holdout, saves a reusable artifact, and generates/analyzes outputs with the final
candidate.

GYAFC example (the restricted corpus stays outside the repository):

```bash
PYTHONPATH=src .venv/bin/python research/steering_experimentation/run_experiment.py \
  --model HuggingFaceTB/SmolLM2-135M \
  --dataset-loader gyafc \
  --dataset /path/to/GYAFC_Corpus \
  --feature formality \
  --extraction-pairs 8000 \
  --heldout-pairs 2000 \
  --artifact research/steering_experimentation/artifacts/smollm2_135m_gyafc_formality.pt \
  --candidate-report research/steering_experimentation/artifacts/smollm2_135m_gyafc_candidates.csv \
  --generation-input data/workplace_eval/input.jsonl \
  --generation-output research/steering_experimentation/artifacts/smollm2_135m_formality_outputs.csv \
  --summary-output research/steering_experimentation/artifacts/smollm2_135m_formality_summary.csv \
  --alphas 1 2
```

ParaDetox uses the same engine; only the adapter and paired columns change:

```bash
PYTHONPATH=src .venv/bin/python research/steering_experimentation/run_experiment.py \
  --model MODEL_ID \
  --dataset-loader huggingface \
  --dataset s-nlp/paradetox \
  --source-column en_toxic_comment \
  --target-column en_neutral_comment \
  --feature detoxification \
  --artifact research/steering_experimentation/artifacts/MODEL_paradetox.pt \
  --candidate-report research/steering_experimentation/artifacts/MODEL_paradetox_candidates.csv
```

CSV and JSONL pair files are supported with `--dataset-loader file`. Set
`--source-column`, `--target-column`, and optionally `--group-column`; no code
changes are required. Alpha multiplies the raw average target-minus-source delta,
matching the original Qwen formality experiment.

Use `--reuse-artifact` with the same arguments to regenerate or analyze another
sample without repeating direction extraction and candidate selection.
Add `--candidate layer16_final_token` to test a specific saved candidate instead
of the artifact's automatically selected candidate.
# Synthetic formality layer–alpha benchmark

`formality_benchmark.py` reuses the existing synthetic teacher generator and
SQLite response store, the website's intervention resolver/hooks, and the shared
evaluation functions. It does not extract or activate new vectors. Configure
`OPENAI_API_KEY` and `SYNTHETIC_TEACHER_MODEL` in the local `.env`, then run:

```bash
uv run --locked --extra evaluation python -m research.steering_experimentation.formality_benchmark --stage all --device mps
```

The versioned recipe proposes 160 workplace source/reference pairs in 20
scenario families. Five families are development data and fifteen are test data;
already-formal controls occur in both. Checks reject invalid output, missing
required terms, invented numeric surfaces and exact overlap with the earlier
workplace set. Structural acceptance is explicitly **not human semantic review**.
The synthetic reference is not treated as a gold answer or used to train vectors.

Accepted inputs are swept across 24 layers and nine strengths, holding the
neutral rewrite prompt, raw formality scaling, final-token pooling and greedy
decoding fixed. Each input's alpha-zero output is reused across layers. Layer 11
at alpha +0.5 is the prespecified comparison; the full layer–alpha surfaces are
exploratory. Confidence intervals resample scenario families rather than treating
every generated output as independent.

Stages `plan`, `teacher`, `prepare`, `sweep`, `score` and `plot` can be run
separately. Teacher successes are not requested again; sweep rows and evaluator-
bound pair metrics are cached. Changed recipes/settings require a new output
directory. Default outputs are local and ignored under
`evaluation/formality-synthetic-v1/`. The complete run can take hours.

GPU batching uses equal token-length buckets after padded MPS attention failed
single-request parity. A parity preflight runs before the sweep. Preserve its
manifest, teacher usage records, responses, input specifications, rejection log,
scorer identities and CSV/JSONL results when sharing an experiment. Fresh teacher
generation can produce a different dataset even with the same recipe.

## Fine-tuned model comparison on the same inputs

Once the synthetic benchmark has prepared `inputs.jsonl`, reuse it without
additional teacher calls:

```bash
uv run --locked --extra evaluation python -m research.steering_experimentation.finetuned_benchmark
```

This evaluates the local `formalize-t5`, `t5-small-paradetox`, and `both-t5`
checkpoints through `T5Rewriter`, with an unchanged-input baseline. The joint
checkpoint is tested with the formality prefix alone, both rewriting stages,
and both stages with the extension's facts guard. Install these checkpoints in
`models/` first; the experiment records file checksums and does not train or
modify models. It bypasses browser trigger selection.

Outputs stay local under `evaluation/finetuned-synthetic-v1/`: raw responses,
per-response metrics, failures, summaries with scenario-family bootstrap
intervals, and PNG/PDF comparison graphs. Main graphs compare common successful
inputs and show generation coverage separately. `summary.csv` also reports every
input, with missing learned scores identified by `n_scored`. The formality-only
checkpoint retains its 64-token sentence budget; other systems use 128. Input
rejections are retained rather than silently truncated or omitted.

Stages `generate`, `score`, and `plot` can be resumed separately with `--stage`.
Use a new `--output` directory if checkpoint files or generation settings change.
T5 uses four-beam CPU decoding, while the Qwen experiment uses greedy GPU
decoding: this compares complete systems, not the isolated causal effect of
fine-tuning versus steering. Automatic similarity and value checks do not
replace semantic review; generated references are not human-validated gold.

## Product insights after the complete sweep

After the full benchmark has produced `completion.json`, run:

```bash
uv run --locked --extra evaluation python -m research.steering_experimentation.formality_insights
```

This writes `evaluation/formality-synthetic-v1/insights/product-insights.md`,
style-versus-preservation graphs, paired family-bootstrap comparisons, register
breakdowns, and flagged responses for review. It compares the prespecified
layer-11/alpha-0.5 condition with prompt-only rewriting and selects additional
candidates using development data. The additional decision rules were defined
after interim test inspection and are explicitly descriptive, not preregistered
or validated safety thresholds. If no setting meets the proposed preservation
criteria, the report says so. The completed fine-tuned comparison is included
only when its dataset identity matches. No serving defaults are changed.
