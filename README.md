# SecondThought

SecondThought helps people revise harsh or informal workplace messages before sending them. The **Chrome extension** runs a fine-tuned T5 model locally, shows what changed, and lets the writer decide whether to use the suggestion. The **Steering Lab** lets you explore how changing the feature, layer, pooling, or strength affects rewrites from Qwen2.5-0.5B-Instruct.

[Final report](reports/final/report.md) · [Extension setup](extension/README.md#install) · [Benchmark reproduction](research/steering_experimentation/README.md#reproduce-the-report-benchmark)

![SecondThought Chrome extension showing a suggested rewrite with highlighted changes and controls to replace, copy, or dismiss it](reports/final/images/extension-response.png)

## Run locally

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). In a terminal, run these commands to download the project, enter its folder, and install Python 3.12 and the packages the project uses. The evaluation extras also install the packages used to score rewrites.

```bash
git clone https://github.com/ayman-tech/SecondThought.git
cd SecondThought
uv sync --python 3.12 --locked --extra evaluation
```

Choose the website, the Chrome extension, or both. Each runs on your computer, and either can run on its own. You'll need internet access for the initial setup and model downloads. You can use the default setup with a CPU and without an API key.

### Run the website and Steering Lab

This command starts the entire SecondThought website on port `8001`, including the Steering Lab on Explore. Leave the terminal open while you use the site. The first launch downloads the Qwen model if it isn't already on your computer.

```bash
uv run --locked --extra evaluation python -m website.api.server
```

Open [Explore](http://127.0.0.1:8001/explore) and wait for the model to load. Enter a draft, then compare a rewrite with **Formality** enabled and with all features disabled. The latter uses the same rewrite prompt with no steering intervention. See the [website guide](website/README.md#run) for model setup and troubleshooting.

### Run the Chrome extension

The extension has a browser interface and a local service that generates rewrites. If you're only trying the website, you can skip these steps. Run the commands below from the project folder.

1. **Download the rewrite model.** This saves the extension's fine-tuned T5 model in `models/both-t5/`. You usually only need to do this once.

   ```bash
   uv run --locked --extra evaluation python scripts/get_model.py
   ```

2. **Start the local rewrite service.** This opens the service on port `8000` so the extension can ask it for a rewrite. Start it each time you want to use the extension and leave the terminal open while you use it.

   ```bash
   uv run --locked --extra evaluation python -m extension.api.server
   ```

3. **Load the extension in Chrome.** Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension/frontend/`. This adds the extension to Chrome. Open its popup, paste a draft, and request a rewrite.

For Windows and macOS installers, see the [extension setup guide](extension/README.md#install).

## Evaluation

The [final report](reports/final/report.md#33-synthetic-workplace-benchmark) compares Qwen steering with the extension's **Fine-Tuned-T5** rewrite pipeline on a shared [synthetic workplace dataset](data/workplace_eval/formality-synthetic-v1.jsonl). It contains 40 development messages and 119 held-out test messages, split by scenario family.

On the test set, steering at layer 11 and α = +0.5 increased the mean formality score by **0.071** over prompting alone, while recognized-value recall fell by **5.3 percentage points**. The extension's guarded T5 pipeline retained **95.1%** of recognized values and **98.9%** of required terms. These are automated measurements on synthetic inputs. They do not establish that a rewrite preserves the writer's full intent.

The [benchmark guide](research/steering_experimentation/README.md#reproduce-the-report-benchmark) gives the commands for the full 24-layer, nine-strength sweep and the T5 comparison using the published inputs. The website's [Evaluation page](http://127.0.0.1:8001/evaluation) displays the earlier 35-message extension evaluation. See the [website guide](website/README.md#pages-and-layer-controls) for details on that dashboard.

## Repository structure

```text
extension/
  frontend/                    Chrome extension
  api/                         Local T5 rewrite service
website/
  frontend/                    Explore, Community, and evaluation dashboard
  api/                         FastAPI server and streaming Qwen generation
src/
  secondthought/               Model execution, steering, and CLI
  evaluation/                  Shared evaluation metrics
artifacts/                     Runtime steering tensors and versioned catalog
data/workplace_eval/           Versioned evaluation datasets
research/
  notebooks/                   Training and inference notebooks
  steering_experimentation/
    benchmarks/                Current evaluation and analysis scripts
    historical/                Earlier steering notebooks
reports/final/                 Final report, figures, and submission guide
docs/                          Setup, testing, and methods documentation
scripts/                       Extension installers and model download
deploy/                        Optional deployment configuration
```

## Developer checks

From the repository root, validate the Steering Lab catalog and vector files:

```bash
uv run --locked --extra evaluation python -m website.api.check_setup
```

The [local testing guide](docs/LOCAL_TESTING.md#6-automated-checks) covers the frontend and real-model checks. For model training and vector extraction, start with the [research notebooks](research/notebooks/) and [steering experimentation guide](research/steering_experimentation/README.md).

## Project submission

**Team:** Nandan Prince, Ayman Sayed, Sai Rahul Meda, and Mohamed Ziyadh.

[Submission guide](reports/final/README.md) · [Final report](reports/final/report.md)
