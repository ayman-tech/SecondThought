# Empathy: generate 100 pairs and test the vectors

The fast path uses the **existing `synthetic_pipeline.py` CLI**, existing all-layer
extractor and catalog publication logic. No notebook or separate trainer is needed.
The pair is always **unchanged original → empathetic rewrite**.

## 1. Set the teacher credentials

In the repository root `.env` (already Git-ignored), set:

```dotenv
OPENAI_API_KEY=your-full-secret-key
SYNTHETIC_TEACHER_MODEL=your-accessible-text-model-id
```

Use your actual teacher model ID, not the tracking ID. These two settings can
also come from your environment. `--env-file /path/to/file` selects another file;
explicit file values take precedence. The loader treats values as data, never
executes them, and never prints the API key. Keep `.env` local.

The original empathy pairs must already exist at
`data/lab_features/empathy_pairs.jsonl`. They supply the extractor's held-out
ordering diagnostics. If missing, run the existing source adapter first:

```bash
uv run --locked python -m research.steering_experimentation.prepare_feature_pairs --features empathy --download
```

The pinned Qwen snapshot must be cached before extraction, as for the existing
lab pipeline; starting the normal website once downloads it if needed.

## 2. Generate 100 original/empathetic pairs

From the repository root:

```bash
uv run --locked python -m research.steering_experimentation.synthetic_pipeline empathy-generate
```

This makes up to 100 teacher calls, resumes saved requests without charging for
them again, and automatically prepares the extractor input when all attempts
have finished. There is no mandatory human-approval spreadsheet. The 100 fixed
originals cover 20 scenario families, including boundaries, feedback, customer
service, scheduling, uncertainty and positive events. The original endpoint must
be copied exactly; only the empathetic target is generated.

Storage and prepared files:

- Shared raw responses: `data/synthetic/empathy/responses.sqlite3`.
- Shared readable pairs: `data/synthetic/empathy/pairs.csv`.
- Extractor input: `data/synthetic/empathy-quick-100-v1/dataset/synthetic/pairs.jsonl`.
- Rejection reasons and counts: `rejected.jsonl` and `summary.json` alongside it.

The automatic checks reject invalid JSON, changed originals/numbers, missing
required terms, copies and excessive length changes. Stock-prefix/courtesy issues
are retained as warnings for this rapid experiment. Thus **100 generation
attempts need not produce 100 accepted pairs**. The summary reports the actual
counts. A generated API error is recorded and stops the batch, rather than issuing the
remaining calls blindly or silently retrying. Inspect the recorded error type/status
before continuing. Failed attempts do not count as completed pairs. After fixing
credentials or a temporary API failure, rerun the same command: failed samples are
retried and their error history is preserved in shared storage. Successful pairs
are never regenerated. For a changed recipe or teacher model, use a fresh run folder
(e.g. `--run data/synthetic/empathy-quick-100-v2`) on both commands. The folder name
identifies its recipe version, preserving the previous shared response history.

All valid synthetic pairs enter extraction. We do not reserve 40 of these 100
for the notebook review workflow. Existing EPITOME held-out pairs remain outside
extraction and supply ordering statistics; they are an external-domain diagnostic,
not proof of synthetic empathy quality or generation reliability.

To try only a few calls first, use `--max-requests 3`, then rerun without that flag
to finish. Run only one generating process at a time.

## 3. Extract and activate all layers

```bash
uv run --locked python -m research.steering_experimentation.synthetic_pipeline empathy-extract --activate
```

This loads the prepared file directly, computes **24 layers × mean/final-token
pooling = 48 vectors**, validates the artifact and switches the normal local
website catalog's empathy entries to it. All other feature vector specifications
stay unchanged. Automatic device selection is MPS, CUDA, then CPU; use
`--device cpu` (or `mps`/`cuda`) to override.

**Restart the website process and refresh Explore.** Select Empathy, a layer and
pooling, then compare alpha zero with positive/negative strengths on fresh text.
The application loads its catalog at startup, so a running server keeps the old
vectors until restarted. Remove old `SECONDTHOUGHT_LAB_CATALOG` /
`SECONDTHOUGHT_LAB_ARTIFACT_ROOT` overrides if they point to another experiment.

No synthetic empathy vectors have been extracted merely by adding this code.
The command above performs extraction and activation on your machine. It reuses
an existing matching artifact on rerun instead of extracting it again.

## Optional: mix with the original empathy data

```bash
uv run --locked python -m research.steering_experimentation.synthetic_pipeline empathy-extract --mode mixed --activate
```

Mixed mode pools the original EPITOME extraction pairs with all accepted synthetic
pairs and recomputes the mean direction. With the current corpus, that means
**417 original + up to 100 synthetic extraction pairs**, with the original 105
held-out pairs unchanged. This is sample-weighted, not a 50/50 blend of directions.
The original span-ablation data and synthetic rewrites have different contrasts;
comparison with synthetic-only mode is exploratory. Re-running with
`--mode synthetic --activate` switches back without regenerating teacher data.

## Activation, rollback and provenance

Activation writes a new content-addressed `.pt` under `artifacts/` and atomically
updates `artifacts/catalog/qwen2_5_0_5b.json` only after validation. Old artifact
bytes are preserved. The previous catalog is saved under `artifacts/catalog/history/`;
the command prints the exact backup path. To restore it, copy that saved JSON to
`artifacts/catalog/qwen2_5_0_5b.json`, then restart the website. Do not combine a
catalog from one extraction with an artifact from another.

Without `--activate`, the extraction command publishes an isolated catalog under
its run directory and leaves the normal website untouched. Data, shared storage,
activation history and new synthetic artifacts are ignored by Git. The existing
tracked catalog changes locally when activated; do not publish that manifest
without its matching artifact. Prepared datasets and existing versioned artifacts
are never silently overwritten when their inputs change.

## Notebook workflow

The [follow-up notebook](../empathy_controlled_steering.ipynb) remains available
for detailed pair review and its 30/10/10 split. It shares the same response store
but is separate from the quick 100-pair extraction recipe. Historical experiment
IDs, recipes and split assignments are kept; shared storage is not permission to
concatenate every old response into training data.

Tests (mock teacher and extractor for the quick end-to-end check; no paid calls):

```bash
uv run --locked pytest tests/lab/test_empathy_quick.py tests/lab/test_synthetic_store.py
```
