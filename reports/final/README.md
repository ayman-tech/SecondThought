# SecondThought · Final project

SecondThought helps people revise harsh or informal writing while keeping the details that matter. The Chrome extension runs a fine-tuned T5-small model locally. The Steering Lab uses Qwen2.5-0.5B-Instruct to compare formality, fluency, empathy, and politeness interventions.

## Run the demo

The current demo runs locally at [http://127.0.0.1:8001/](http://127.0.0.1:8001/) after you start the website. The project documentation does not list a public deployment URL.

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Internet access is needed for the initial dependency and model downloads. The local demo needs no API key or GPU.

```bash
git clone https://github.com/ayman-tech/SecondThought.git
cd SecondThought
```

Then run the setup for your system:

| System | Command |
|---|---|
| Windows | `.\setup` (or double-click `setup.cmd`) |
| macOS / Linux | `make setup` |

Both run `uv sync --python 3.12 --locked --extra evaluation`, which also installs Python 3.12 if it is missing. You can run that command directly on any system.

Then check the setup and start the website:

```bash
uv run --locked --extra evaluation python -m website.api.check_setup
uv run --locked --extra evaluation python -m website.api.server
```

Keep the server running. Open [Explore](http://127.0.0.1:8001/explore) and wait for the model to load. Try a draft such as “hey can you send me the report by Friday?” and compare a rewrite with Formality enabled and with all features off. The [readiness endpoint](http://127.0.0.1:8001/health/ready) reports when the model is ready.

### Run the Chrome extension

From the repository root in a separate terminal:

```bash
uv run --locked --extra evaluation python scripts/get_model.py
uv run --locked --extra evaluation python -m extension.api.server
```

Check [the extension API](http://127.0.0.1:8000/health) for `"status": "ok"`. Open `chrome://extensions`, enable **Developer mode**, choose **Load unpacked**, and select `extension/frontend/`. Open the extension popup and paste a draft to try a rewrite, or type `This stupid invoice for $4,500 is due on March 3.` in a Gmail draft and click the **SecondThought?** bubble. If the model download fails, place the exported `both-t5` model and tokenizer files in `models/both-t5/`. Without a terminal, the double-click setup files on the [latest release](https://github.com/ayman-tech/SecondThought/releases/latest) do all of this. See the [extension setup guide](../../extension/README.md) for details.

## Reproducibility

- The [Evaluation page](http://127.0.0.1:8001/evaluation) displays recorded results for the same `both-t5` checkpoint family used by the extension. It covers the 35-message [workplace evaluation set](../../data/workplace_eval/input.jsonl). See the [dashboard data](../../website/frontend/assets/eval-results.json), [scored outputs](../../research/outputs/formality/both_detox_formalize_formality.csv), and [scoring commands and limitations](../../docs/FORMALITY_EVALS.md).
- The report's synthetic formality benchmark (Section 3.3) uses the [benchmark dataset](../../data/workplace_eval/formality-synthetic-v1.jsonl) of 40 development and 119 test messages. The commands to rerun the layer sweep and the T5 comparison are in [Reproduce the report benchmark](../../research/steering_experimentation/README.md#reproduce-the-report-benchmark).
- The lab setup checker validates its saved vectors against the [catalog](../../artifacts/catalog/qwen2_5_0_5b.json). For a repeatable comparison, use the same checkout and record the input, task or system prompt, and the feature, pooling, layer, and strength for each intervention. The extension's evaluation scores do not measure the Qwen lab.
- See the [project README](../../README.md) and [local testing guide](../../docs/LOCAL_TESTING.md) for troubleshooting and research workflows.
