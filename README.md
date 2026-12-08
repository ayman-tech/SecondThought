# SecondThought

SecondThought helps people rewrite harsh or informal messages before sending them. The free Chrome extension uses a local T5 model to suggest edits. The Steering Lab lets teams compare how activation steering changes a Qwen model's written responses.

## Quick start

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Use Chrome if you want to try the extension. Run the commands below from a terminal:

```bash
git clone https://github.com/ayman-tech/second-thought.git
cd second-thought
```

Then run the setup for your system:

| System | Command |
|---|---|
| Windows | `.\setup` (or double-click `setup.cmd`) |
| macOS / Linux | `make setup` |

Both run `uv sync --python 3.12 --locked --extra evaluation`, which also installs Python 3.12 if it is missing. You can run that command directly on any system.

The first setup needs internet access to install dependencies and download model weights. The website and extension can run on CPU and require no API key. You can run either one independently. Keep each server running in its own terminal.

### Website and Steering Lab

```bash
uv run --locked --extra evaluation python -m website.api.check_setup
uv run --locked --extra evaluation python -m website.api.server
```

Open [SecondThought Home](http://127.0.0.1:8001/). For live experiments, open [Explore](http://127.0.0.1:8001/explore), wait for Qwen to load, and enter a draft. Try **Formality**, **Fluency**, **Empathy**, and **Politeness** individually or together. The lab lets you choose layers, pooling, and strengths. [Evaluation](http://127.0.0.1:8001/evaluation) shows the recorded results for the extension's T5 model.

The first website launch may download `Qwen/Qwen2.5-0.5B-Instruct`. If Explore stays unavailable, check the server terminal and the [readiness endpoint](http://127.0.0.1:8001/health/ready). The [local testing guide](docs/LOCAL_TESTING.md) covers artifact checks and troubleshooting. For remote demo hosting, see the [EC2 deployment guide](deploy/README.md).

### Chrome extension

**Without a terminal:** download `SecondThought-Setup-Windows.cmd` or `SecondThought-Setup-macOS.zip` from the [latest release](https://github.com/ayman-tech/SecondThought/releases/latest) (or the website's Community page) and double-click it. It installs everything, downloads the model and adds **Start SecondThought** to the Desktop. The [extension guide](extension/README.md#install) has the details.

**From this checkout:**

```bash
uv run --locked --extra evaluation python scripts/get_model.py
uv run --locked --extra evaluation python -m extension.api.server
```

1. Confirm [the extension API](http://127.0.0.1:8000/health) reports `"status": "ok"`.
2. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension/frontend/`, the folder containing `manifest.json`.
3. Open the SecondThought popup, paste a draft, and click **Second thought?**. You can also reload a supported webpage to try suggestions while typing.

The download script installs the `both-t5` model in `models/both-t5/`. If you already have the team's exported checkpoint, put its model and tokenizer files in that folder. The optional tone check downloads classifier weights on first use or startup. After the required models are cached, rewrites run locally and drafts stay on your device. See the [extension guide](extension/README.md) for setup options and troubleshooting.

## Reproducibility

- **Extension evaluation.** The dashboard reports recorded `both-t5` results on the 35-message [workplace evaluation set](data/workplace_eval/input.jsonl). See the [dashboard data](website/frontend/assets/eval-results.json), [formality results](research/outputs/formality/both_detox_formalize_formality.csv), and [evaluation method and commands](docs/FORMALITY_EVALS.md). The [training notebook](research/notebooks/train_both.ipynb) records the model setup.
- **Steering Lab.** The setup checker validates the vector files against the versioned [artifact catalog](artifacts/catalog/qwen2_5_0_5b.json). To repeat an experiment, use the same checkout and record the model, input, task or system prompt, feature, pooling, layer, and strength. Compare with the same prompt and all features disabled. See the [website guide](website/README.md), [fluency extraction](docs/FLUENCY_EXTRACTION.md), and [feature extraction](docs/FEATURE_EXTRACTION.md).
- **Course submission.** See the [final README](reports/final/README.md) for the demo entry point and setup checklist.

## Try the saved model

Open [research/notebooks/inference_detox.ipynb](research/notebooks/inference_detox.ipynb) in VS Code and choose **Select Kernel → Python Environments → .venv/bin/python**. Run the cells in order, then type a sentence when the last cell prompts you. Rerun that cell for each new sentence; no retraining is needed.

Set `MODEL_DIR` to your extracted model folder, using an absolute path if necessary (relative paths are resolved from the notebook kernel’s working directory). The notebook can also extract a matching ZIP whose top-level folder has the same name. Inference uses the local CPU and local model files; no NVIDIA GPU is required. Review outputs for neutral tone and preservation of meaning.

`pyproject.toml` and `uv.lock` manage local dependencies. The training notebook keeps its separate Colab installation cell.

## Fine-tune T5-small

Open [research/notebooks/train_detox.ipynb](research/notebooks/train_detox.ipynb) in [Google Colab](https://colab.research.google.com/) using **File → Upload notebook**, or Colab's GitHub tab. Select **Runtime → Change runtime type → GPU** and run the cells in order. Use a fresh Python 3.10+ runtime; the first cell installs pinned dependencies alongside Colab's existing PyTorch.

The notebook fine-tunes `google-t5/t5-small` on [ParaDetox](https://huggingface.co/datasets/s-nlp/paradetox), mapping toxic comments to neutral rewrites. It explains data preparation, tokenization, training, evaluation, and inference. Repeated toxic inputs stay in the same split to prevent leakage.

- Start with `SMOKE_TEST = True` in the configuration cell to check five training steps, evaluation, saving, reloading, and generation on a small subset.
- For full training, set `SMOKE_TEST = False` and rerun from the configuration cell onward. Current settings are 5 epochs, learning rate `3e-4`, batch size 8, and gradient accumulation 2, using full precision.
- If GPU memory is insufficient, lower `BATCH_SIZE` to 4 or 2. Training time depends on the assigned GPU. CPU execution is supported but much slower.
- The best checkpoint is selected by validation loss. Test loss and input/reference/output examples are shown afterward; loss alone does not establish toxicity reduction or meaning preservation.

The final model and tokenizer are exported to `./epoch5`; the last cell downloads a ZIP. Smoke runs use separate folders ending in `-smoke` and `-smoke-checkpoints`. Download your model before the Colab session ends. Training checkpoints live separately in `./epoch5-checkpoints`.

The notebook includes a reusable `detoxify(text)` function and instructions for loading the exported model later. Training runs locally within your Colab runtime; the notebook does not publish the model to Hugging Face or enable external experiment tracking.

## Run the Qwen steering demo

Launch the local Gradio interface from the repository root:

```bash
secondthought-app
```

The app loads `Qwen/Qwen2.5-0.5B-Instruct` and the saved directions from
`artifacts/`. It displays one Qwen rewrite with the
raw GYAFC mean-pooled direction applied at decoder layer 11 by alpha
(`negative_layer11_mean`, the historical control promoted in the formality
notebook's causal results) and the unit-normalized ParaDetox final-token
direction applied at decoder layer 22 by beta (`best_final`, neutral minus toxic,
without sign reversal). Layer indices are zero-based.

Both controls range from `-2` to `+2` in `0.5` increments. The combined response
uses the notebooks' fixed neutral rewrite prompt, while alpha and beta independently control
the two activation interventions in the same generation. Values above `+1`
remain experimental because strong interventions can alter meaning or drift off
topic.

The chat template contains exactly a system rewrite instruction and the source
sentence as the user message, matching `activation_steering.ipynb` and
`paradetox_activation_steering.ipynb`. At alpha=beta=0 the model still rewrites:
this is a prompt baseline, not an identity/copy baseline. Compare steering
against that baseline. The notebooks evaluate each direction separately;
simultaneous steering is experimental and can change meaning.

Verify the application against the actual notebook generation functions:

```bash
uv run python research/steering_experimentation/verify_qwen_integration.py --device cpu
# Apple Silicon: check the MPS device path.
uv run python research/steering_experimentation/verify_qwen_integration.py --device mps \
  --output research/outputs/qwen_notebook_parity_mps.json
```

This checks generated token equality for isolated and combined interventions,
measures real layer-output shifts, checks hook cleanup, and runs Gradio's
registered callbacks through the real model. Results include vector checksums
and per-setting outputs. Run `uv run pytest tests/test_steering_app.py` for
lightweight Gradio regression checks.

The first launch may download the Qwen model from Hugging Face. Later launches use
the local cache. Apple Silicon uses MPS automatically; CUDA is used when available,
with CPU as the fallback. The steering demo does not require an OpenAI API key.

## Run the OpenAI baseline

Set `OPENAI_API_KEY` in your environment to use the hosted baseline. The local website and extension do not need this key. Rewrite one message:

```bash
secondthought rewrite "This implementation is careless. Fix the timeout before merging."
```

To run the extension against the hosted baseline, follow the [extension configuration guide](extension/README.md).

Generate baseline predictions for the sample dataset:

```bash
secondthought batch \
  --dataset data/workplace_eval/sample.jsonl \
  --output research/outputs/baseline.csv
```

Run the deterministic metrics, including typed critical-value preservation:

```bash
secondthought evaluate \
  --predictions research/outputs/baseline.csv \
  --output research/outputs/baseline_evaluated.csv
```

To include the two optional learned evaluators, install their dependencies and add
the flag:

```bash
uv sync --extra evaluation

secondthought evaluate \
  --predictions research/outputs/baseline.csv \
  --output research/outputs/baseline_evaluated.csv \
  --with-learned-metrics
```

The learned metrics use Detoxify's `original` toxicity classifier and
`sentence-transformers/all-mpnet-base-v2` by default. The first run downloads the
model weights; later runs use the local cache. `--toxicity-model`,
`--similarity-model`, and `--device` can override these defaults.

The evaluated CSV contains input/output toxicity, absolute and relative toxicity
reduction, semantic cosine similarity, and critical-value counts and details. The
critical-value implementation normalizes numbers and number words, dates, times,
money, percentages, measurements, URLs, email addresses, mentions, ticket IDs,
and technical identifiers. Missing and newly introduced values are serialized as
JSON columns. If a prediction CSV has a `critical_values` column, it must be a JSON
list and is used as the source-of-truth preservation list; this is the recommended
way to cover names, projects, or other literal values that deterministic extraction
cannot identify safely. Semantic similarity remains the proxy for broader intent
and requested-action preservation.

Detoxify and Sentence-Transformers are separate learned models, not ground truth.
The toxicity classifier is trained on internet-comment data and can be biased or
miscalibrated for workplace language. High embedding similarity can miss changed
negation, urgency, deadlines, or requested actions. Always inspect the individual
preservation columns and calibrate learned-score thresholds on human-labeled
development records. Neither learned score is currently converted to a pass/fail
decision by the CLI.

The CSV retains the original and rewritten messages, request latency, and token
usage. Model information and the UTC timestamp remain the last two columns.

## Change the experiment

- Model and generation settings: `config/default.toml`
- Baseline instructions: `prompts/constrained.txt`
- Evaluation inputs: `data/workplace_eval/*.jsonl`
- Provider implementation: `src/secondthought/rewriter.py`
- Metrics: `src/evaluation/evaluation.py` (and `src/evaluation/evaluation_v2.py`, which adds formality)

Environment variables override the main settings:

```bash
export SECONDTHOUGHT_MODEL="another-model-id"
export SECONDTHOUGHT_PROMPT="prompts/another-prompt.txt"
```

## Repository layout

Each product has a frontend and its own backend. Both backends use the shared core
in `src/secondthought/` and never import each other.

```text
extension/              The Chrome extension (see extension/README.md)
  frontend/               the extension itself: load this folder as "unpacked" in Chrome
  api/                    its local backend, runs on the user's machine (config.toml picks the model)
scripts/                Extension installers, double-click setup files, and the model download (get_model.py)
website/                Website, Steering Lab, and evaluation dashboard (see website/README.md)
  frontend/               static HTML/CSS/JS, automatically generated rewrites
  api/                    FastAPI, streaming, cancellation, bounded model scheduling
src/secondthought/      Shared inference/evaluation core; app.py retains the legacy Gradio UI
config/  prompts/       Shared baseline config and model instructions (default.toml, constrained.txt)
artifacts/              Runtime assets the code loads (steering vectors); see artifacts/README.md
data/workplace_eval/    Versioned evaluation inputs
tests/                  Offline unit tests
infra/                  Deployment and CI definitions (not configured yet)
research/               Not shipped: notebooks/, steering_experimentation/, reports/, outputs/
models/                 Exported model weights (ignored by Git)
```

A quick way to see where a change belongs: UI code goes in a `frontend/`, HTTP code in
that product's `api/`, and anything both backends need goes in `src/secondthought/`.

## Test

Most tests use small fakes and do not load models. The existing real-model
formality-ranker test may download weights from Hugging Face. The explicit
notebook-parity script and optional website browser QA also use real models;
see [website/README.md](website/README.md). Tests do not call the OpenAI API.

```bash
uv run --locked --extra evaluation pytest
```
