# SecondThought for Chrome

A Chrome extension that notices heated or overly casual wording while you type
and offers a calmer, clearer version before you send it. A small
**SecondThought?** bubble appears in the text box; click it to see the
suggestion, what changed, and which facts were kept, then Replace, Copy or
Undo. It works in Gmail, Slack and any other site, and also from the popup.

Everything runs on your own computer. The extension sends text to a small local
service, which runs our fine-tuned `both-t5` model on the CPU. No API key is
needed, and nothing is sent anywhere else.

```text
extension/
  frontend/    the extension itself: load this folder in Chrome
  api/         its local service on 127.0.0.1:8000 (server.py, config.toml)
```

## Install

**The easy way.** Open the website's Community page
(http://127.0.0.1:8001/community when the website runs locally) or the
[latest release](https://github.com/ayman-tech/SecondThought/releases/latest),
download the setup file for your computer and double-click it:

- `SecondThought-Setup-Windows.cmd` on Windows. If Windows says it protected
  your PC, click **More info**, then **Run anyway**.
- `SecondThought-Setup-macOS.zip` on a Mac. Unzip it and double-click
  **SecondThought Setup**. If macOS won't open it, go to **System Settings →
  Privacy & Security** and click **Open Anyway**.

It installs everything in `~/SecondThought` without admin rights, downloads
the model, adds **Start SecondThought** to the Desktop and opens the browser's
extensions page. Then:

1. Switch on **Developer mode** (top right) and click **Load unpacked**.
2. Pick the `extension/frontend` folder it opened.
3. Double-click **Start SecondThought** and leave its window open.

Run the setup again any time to update. The setup file only runs one of these,
which also work on their own (the second one covers Linux):

```powershell
irm https://raw.githubusercontent.com/ayman-tech/SecondThought/master/scripts/install.ps1 | iex   # Windows
```

```bash
curl -fsSL https://raw.githubusercontent.com/ayman-tech/SecondThought/master/scripts/install.sh | sh   # macOS / Linux
```

**From this repo.** With the project installed as in the main README:

```bash
uv run python scripts/get_model.py          # downloads both-t5 into models/both-t5 (once)
uv run python -m extension.api.server        # or: make
```

Then load `extension/frontend/` (the folder with `manifest.json`) with **Load
unpacked** in `chrome://extensions`. To check the service:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","model":"both-t5: detox -> formal","tone_check":"ready"}
```

If it says `"status":"error"`, the detail says why, usually a missing model
folder. Already have the model? Copy it to `models/both-t5/`, or set
`SECONDTHOUGHT_MODEL` to its folder or zip before running an installer.

## How it works

```text
page ──(bubble click)──▶ background.js ──POST /rewrite──▶ extension/api/server.py
                                                           both-t5 "detoxify: " ──▶ both-t5 "formalize: "
```

- **Spotting is local.** `triggers.js` checks your text inside the page about
  0.6 s after you stop typing: swearing (including the open LDNOOBW list in
  `badwords.js`, CC BY 4.0), harsh words, texting shorthand and shouting.
  Nothing leaves the page until you click the bubble.
- **Only the flagged lines are rewritten.** Signatures, quoted replies and
  every other line stay exactly as they are. Select part of a message first to
  rewrite just that part.
- **Two steps, one model.** `both-t5` is a T5-small trained on ParaDetox and
  GYAFC together (`research/notebooks/train_both.ipynb`). Each sentence goes
  through it twice: `detoxify:` drops insults and swearing, then `formalize:`
  fixes the wording and register.
- **A facts guard runs after each step.** If a step drops or changes a number,
  date, amount or similar ("2.5%" → "2,5%", "12" → "twelve"), that sentence
  keeps its previous wording. On the 35 workplace messages every critical value
  is kept as written (45/45).
- **"Check tone?"** catches what the word lists miss. After about 5 seconds
  without typing, if the lists found nothing, a second bubble offers to check
  the text with two local classifiers (`POST /check`): Detoxify for toxicity
  and a RoBERTa formality ranker trained on GYAFC. A check takes about 0.2 s on
  CPU. Flagged lines get the same rewrite, diff and Undo.
- **The page talks to the service through `background.js`**, because websites
  can't call `127.0.0.1` directly.

The steps, the facts guard and the tone-check models and thresholds are all in
`extension/api/config.toml`.

## The popup and settings

- **The popup** rewrites pasted or selected text and shows the suggestion with
  removed words struck out and new ones highlighted, a **Spotted** row with
  what was flagged, and a **Kept as written** row with the facts it kept. Its
  dot turns green or red as the service starts or stops, and it can pause the
  bubble on the current site.
- **The settings page** (**More settings**, or Chrome's extension options) has
  a live status card for the service, switches for the bubble and the tone
  check, which kinds of wording to look out for, paused sites, and links to
  the setup guide and the Steering Lab.
- All of these share `settings.js`, so a change in one shows up everywhere at
  once. The website's address is `SITE_URL` in `settings.js`.

## Quick test (about a minute)

Start the service, then type these into a Gmail draft and click the bubble.
These are real outputs from the current model.

| Type this | You should get |
|---|---|
| `This report is garbage. Fix it before the meeting.` | This report is not good. Fix it before the meeting. |
| `hey, can u send me the numbers before the meeting tbh` | Hello, can you send me the numbers before the meeting? |
| `This stupid invoice for $4,500 is due on March 3.` | This invoice for $4,500 is due on March 3. (kept: $4,500, March 3) |
| `The damn report has 12 errors and is due Friday at 5pm.` | The report has 12 errors and is due Friday at 5pm (kept: 12, Friday, 5pm) |

- `Shut up and do your job.` isn't on the word lists. Wait about 5 seconds for
  **Check tone?**, and the check flags it as toxic.
- `This function silently drops failed records. Please add error handling
  before approving the pull request.` comes back unchanged, and the popup says
  it's already professional.
- Stop the service, and the settings card and popup dot turn amber or red
  within a few seconds; start it again and they go green.

## The API

| Method | Path       | Body                              | Returns |
|--------|------------|-----------------------------------|---------|
| GET    | `/health`  | nothing                           | `{"status": "ok", "model", "tone_check"}` or `{"status": "error", "detail"}` |
| POST   | `/rewrite` | `{"message": "..."}` (1–4000 chars) | `{"original_text", "rewritten_text", "model_info", "latency_ms", "kept_values"}` |
| POST   | `/check`   | `{"lines": ["...", ...]}` (1–50 lines) | `{"flagged", "lines": [{"text", "toxicity", "informality", "toxic", "informal"}], "model_info"}` |

`tone_check` is `ready`, `loading`, `off` or `error`. Errors come back as
`{"detail": "..."}`: 400 for a blank message or a sentence over the T5 limit
(128 tokens), 422 for a malformed body, 502 when the model fails and 503 when
the service couldn't load its models. CORS allows the extension and the local
website (`SECONDTHOUGHT_WEBSITE_ORIGINS`, default `http://127.0.0.1:8001`).

Tests: `uv run pytest tests/extension_api tests/test_facts_guard.py`.

## Known limits

- The T5 model makes word-level edits, so rhetorical jabs and passive
  aggression get through: "Did you even test this?" comes back unchanged, and
  the tone check scores "Did you even read my email?" as fine. Its thresholds
  (0.5 toxic, 0.8 informal) were picked from a handful of examples, not
  labelled data.
- The word lists are hand-written, so expect misses on new kinds of hostility.
- A message that's only an insult ("IDIOT!") gets an odd answer. When the
  message says something else too, the insult sentence is dropped.
- The facts guard protects values it can extract (numbers, dates, amounts,
  links…). Meaning changes in plain words can still slip through.
- Sentences are split on punctuation, so "e.g." can split one in the wrong
  place.
- The bubble suggests; it doesn't intercept the Send button. Because it can
  run on every site, Chrome warns at install that it can read data on all
  websites.
- Replace was checked in live Gmail. Slack and other sites were tested on a
  stand-in page.
- The service address is fixed at `127.0.0.1:8000`, and it has to be running
  (the Start SecondThought window) for rewrites to work.

## Using OpenAI instead

To compare against the GPT baseline, start the service with the default config
and an `OPENAI_API_KEY` in your shell or `.env`:

```bash
SECONDTHOUGHT_CONFIG=config/default.toml uv run python -m extension.api.server
```

## For maintainers

**Hosting the model.** `scripts/get_model.py` downloads `both-t5` from the
Hugging Face repo
[`SaiRahul5/secondthought-both-t5`](https://huggingface.co/SaiRahul5/secondthought-both-t5),
then falls back to `both-t5.zip` on the latest GitHub release. Point it at
another repo with `SECONDTHOUGHT_MODEL_REPO`. To upload a new version (needs a
write token from https://huggingface.co/settings/tokens):

```bash
uv run hf auth login
uv run hf upload SaiRahul5/secondthought-both-t5 models/both-t5 . --exclude training_args.bin
```

**Making a release.** `.github/workflows/release-extension.yml` builds one
whenever an `extension-v*` tag is pushed. It checks the tag against
`manifest.json`, then attaches the extension zip (this folder's `frontend/`
plus `HOW TO INSTALL.txt`), both installers and both setup files. The website's
zip link always points at the latest release.

1. Bump `"version"` in `frontend/manifest.json` and merge that through a PR.
2. Tag the merged commit on master and push the tag:

   ```bash
   git checkout master && git pull
   git tag extension-v0.4.0
   git push origin extension-v0.4.0
   ```

3. Optionally attach the model as a backup to Hugging Face:

   ```powershell
   Compress-Archive models/both-t5 both-t5.zip    # macOS/Linux: cd models && zip -r ../both-t5.zip both-t5
   gh release upload extension-v0.4.0 both-t5.zip
   ```
