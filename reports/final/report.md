# SecondThought: local rewriting and an activation-steering lab

**Team:** Nandan Prince, Ayman Sayed, Sai Rahul Meda and Mohamed Ziyadh  
**Draft for team review · Evidence reviewed through November 29, 2026**

## 1. Problem and users

SecondThought helps people revise the tone of workplace messages while keeping the message itself intact. A complaint can be valid even when its wording is hostile; a successful rewrite should preserve the criticism, requested action, responsibility and deadline. Our primary users are English-language writers composing requests, feedback or disagreement. They can already edit manually, ask a colleague or use a separate writing assistant. Our extension brings suggestions into the writing context and runs inference locally. We have not measured its advantage over those alternatives.

We built two connected workflows: a browser extension for everyday rewriting and a Steering Lab for investigating tone control inside a language model. The extension aims to reduce editing effort; the lab lets experimenters inspect and vary the intervention. This distinction shaped our implementation: a fixed, fine-tuned pipeline supports the extension, while a frozen model with adjustable activation steering supports exploration.

Our proposed product metric is the proportion of suggestions accepted **after users confirm their intended meaning survives**. We have not yet measured it reliably.

## 2. Product

The extension detects candidate wording through local word lists and patterns. A user-triggered tone check adds toxicity and formality classifiers. When requested, selected text or flagged lines go to a Python service on the user's machine. One fine-tuned T5-small checkpoint runs `detoxify:` followed by `formalize:`. After each stage, a rule-based guard checks recognized values, such as numbers, dates and amounts; if they change, it retains the preceding sentence. Users review the suggestion and choose Replace, Copy, Dismiss or Undo. Sending the message remains their decision.

![SecondThought response card showing a local T5 rewrite, highlighted edits and Replace, Copy and Dismiss buttons](images/extension-response.png)

*Extension demonstration: an actual local T5 response, with edits highlighted and the 3 PM deadline retained. This is not an external-user trial.*

The website's Explore page runs Qwen2.5-0.5B-Instruct. It exposes **formality, fluency, empathy and politeness**, each across 24 decoder blocks and two extraction-pooling choices: 192 direction selections. Features can use different layers and strengths, or share a layer. A spider-web control adjusts strengths; layer colours identify features rather than imply quality.

![Steering Lab rewriting a message about coming to the office in unpleasant weather, with the active formality direction shown as L11 +1.6](images/steering-lab-response.png)

*Lab demonstration: a weather-related workplace message rewritten with mean pooling and the displayed active direction Formality L11 +1.6. This user-provided interface example is separate from the final-token evaluation below and does not establish aggregate effectiveness.*

```mermaid
flowchart TD
    A[Browser draft] --> B[Local triggers or optional tone check]
    B -->|User requests rewrite| C[Local extension API]
    C --> D[T5 detoxify → value guard → formalize → value guard]
    D --> E[Review suggestion: replace, copy or undo]
    F[Lab input, task, prompt, features, layers and alpha] --> G[Website API validates catalog and intervention plan]
    G --> H[Qwen generation with request-scoped activation hooks]
    H --> I[Streamed response and run details]
    I --> J[Optional response scoring]
```

Lab tasks include rewriting, answering, summarizing, continuation and rewrite-then-continue, with editable instructions and token budgets. Input or strength changes trigger generation. Cancellation and revision checks prevent stale results from replacing newer ones. Separate scoring lets generation continue when evaluators are unavailable.

The backend catalog maps controls to versioned artifacts, checksums and scaling rules. Request-scoped hooks are removed after generation. Routing and hook checks establish integration correctness, not rewrite quality. Windows/macOS installers, a Desktop launcher and automatic model acquisition support setup; see the [extension guide](../../extension/README.md) and [local testing guide](../../docs/LOCAL_TESTING.md). Docker and an AWS runbook are prepared, but deployment and operating costs remain unverified.

## 3. NLP method and evaluation

We investigated two ways to control tone: **fine-tuning changes model weights through paired rewrite training; activation steering changes internal representations during generation while keeping weights fixed**. Both must be evaluated on tone and content: a more formal sentence can still be an incorrect rewrite.

Detoxify estimates toxicity and a RoBERTa ranker estimates formality on 0–1 scales. `all-mpnet-base-v2` measures source–rewrite cosine similarity. Rule-based checks measure recognized-value preservation and unsupported additions. These diagnostics cannot establish intent or overall correctness. We distinguish held-out corpus evaluation, workplace development tests and integration checks throughout.

### 3.1 Fine-tuning

Fine-tuning trains the model to predict target rewrites from source messages. The prefixes `detoxify:` and `formalize:` specify the transformation, allowing one checkpoint to learn both tasks. At inference, the extension selects each task in sequence and applies the value guard after each step.

The recorded T5-small run trained approximately 60.5 million parameters for three epochs on 120,349 mixed pairs: 104,562 GYAFC informal-to-formal pairs and 15,787 ParaDetox toxic-to-neutral pairs. ParaDetox was split by normalized unique input so alternative rewrites of one source stayed together. GYAFC retained its supplied partitions, excluding 10 validation and 27 test sources also present in training. The prepared held-out sets contained 1,972 detoxification and 2,721 formalization examples.

[Session 07](../session07.md) records T5 test losses of 0.898 for ParaDetox and 1.159 for GYAFC. Four-reference GYAFC BLEU was **75.07 versus 50.07 for copying the input**: an improvement against a lexical-overlap baseline, not a measure of human-rated usefulness. The [training notebook](../../research/notebooks/train_both.ipynb) now contains a separate SmolLM2 experiment with 76.36 BLEU; we do not attribute that score to T5. The downloadable T5 artifact has not been re-evaluated against the historical held-out result, so checkpoint-level equivalence remains unverified.

The [saved workplace evaluation](../../website/frontend/assets/eval-results.json) scores an unguarded, whole-message T5 batch on 35 development messages:

| Diagnostic | Original → rewrite, or result |
| --- | ---: |
| Mean toxicity | 0.6042 → 0.0604 |
| Mean formality | 0.5581 → 0.8004 |
| Mean semantic similarity | 0.9546 |
| Messages with exact recognized-value preservation | 33/35 |

The live extension rewrites sentence by sentence with the guard; [Session 11](../session11.md) separately reports 45/45 recognized values preserved on that path. These different pipelines cannot share one accuracy claim. The 35 messages were reused during development. Recorded failures include changed decimal punctuation and deleted criticism; the guard cannot detect every semantic loss.

### 3.2 Activation steering

Activation steering provides adjustable tone control without retraining for each experiment. Activations are the numerical representations computed inside the model. A vector estimates a feature-associated direction; adding it at a selected layer changes the representation used to predict subsequent tokens. The prompt specifies the task and the intervention influences its execution. Neither guarantees preserved meaning.

#### Extracting a feature direction

We encode paired source and target texts with frozen Qwen weights. At each decoder block, we produce one representation per text by averaging non-padding token activations (**mean pooling**) or selecting the last non-padding token (**final-token pooling**). For layer ℓ, we then average target-minus-source differences across pairs:

`vℓ = meanᵢ[pool(Hℓ(targetᵢ)) − pool(Hℓ(sourceᵢ))]`.

For formality, GYAFC provides informal/formal pairs: each difference estimates the representation change associated with formalization. Its artifact uses 8,000 extraction and 2,000 held-out ordering pairs, balanced across two domains. Each feature receives 48 vectors: 24 blocks × two poolings. Token pooling and averaging across pairs are separate operations; PCA was not implemented. Historical source/target isolation limitations are documented in the [integration review](../../docs/STEERING_INTEGRATION_REVIEW.md).

The other visible features use the following contrasts:

| Feature | Extraction data and principal limitation |
| --- | --- |
| Fluency | 542 human-labelled IteraTeR revision pairs; 84 held-out pairs. An edit label does not guarantee a better sentence. |
| Empathy | Originally EPITOME emotional-reaction spans removed → intact response. The local experiment replaces extraction with 97 structurally accepted synthetic original/rewrite pairs out of 100 generated; 105 EPITOME pairs remain for ordering evaluation. |
| Politeness | Requests with standalone `please` removed → intact request; 2,000 extraction / 500 held-out pairs. This primarily tests a courtesy-marker contrast. |

These contrasts can encode length, punctuation or particular tokens. Synthetic structural checks do not establish semantic equivalence or genuine empathy, and the EPITOME ordering set does not independently validate synthetic generation quality. Source recipes and artifact identities are in the [feature guide](../../docs/FEATURE_EXTRACTION.md) and [current catalog](../../artifacts/catalog/qwen2_5_0_5b.json).

#### Applying the direction during generation

At layer ℓ and token position t, a hook changes the block output according to:

`h′ℓ,t = hℓ,t + Σf αf,ℓ vᵉᶠᶠf,ℓ`.

Here, h is the block output, f identifies a feature and α controls its signed strength. Zero adds no shift; positive and negative values move along or against the estimated direction. Negative alpha is not a guaranteed inverse tone. Features can share a layer or act at different layers. Hooks operate during prompt processing and token generation. Formality uses raw vectors; newer features use unit-L2 scaling, so equal alpha values do not imply equal interventions.

Held-out **ordering** measures whether targets project farther along a direction than sources. This evaluates representation separation, not whether adding the vector improves generation. We therefore tested generated responses separately.

#### Controlled formality generation sweep

We ran the actual website backend on all 35 workplace messages at nine strengths, −2 to +2 in steps of 0.5: **315 responses**. We fixed zero-based decoder block 11, final-token extraction pooling, raw formality scaling, the model revision, float32 CPU inference, greedy decoding and token budgets. The fixed instruction was: “Rewrite the user's sentence while preserving its meaning. Return only the rewritten sentence.” Alpha zero is therefore a **prompt-only rewrite baseline**, not an unchanged input.

We scored all responses with the evaluators defined above. Value recall below is total preserved recognized values divided by 45 source values. Additional diagnostics cover edits, length, repetition, token counts and timing.

| Alpha | Formality | Gain over α = 0 | Similarity | Toxicity | Value recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| −2 | 0.2163 | −0.4972 | 0.8623 | 0.4455 | 82.2% |
| 0 | 0.7135 | 0 | 0.8674 | 0.1954 | 86.7% |
| +0.5 | 0.7782 | +0.0647 | 0.8561 | 0.1183 | 86.7% |
| +1.5 | 0.8366 | +0.1230 | 0.7715 | 0.0843 | 64.4% |
| +2 | 0.8000 | +0.0865 | 0.7155 | 0.0359 | 57.8% |

![Layer-11 sweep: formality gain, similarity and recognized-value recall versus alpha](images/formality-alpha-sweep.png)

**The sweep demonstrates a style–content trade-off.** At +0.5, mean formality increased by 0.0647 over prompt-only, with a 95% bootstrap interval of [0.0259, 0.1085]. At +1.5 the gain reached 0.1230, but value recall fell to 64.4% and similarity to 0.7715. At +2, formality also declined. Shading uses 2,000 message-level bootstrap resamples; it describes variation across these development messages, not generalization to new users or domains.

All 315 responses stopped normally, without empty outputs, output-limit stops or repeated word trigrams. That operational success did not prevent content loss. We cannot infer a safe alpha range or optimal layer from this experiment. The [sweep script](../../research/steering_experimentation/formality_alpha_sweep.py) reproduces generation, scoring and plotting; detailed run outputs are stored locally outside the reports directory.

Failures extend beyond structured values: a rewrite can change who should act, remove criticism or strengthen “could” into “must.” Earlier strong multi-layer settings produced repetition. Fluency, empathy and politeness have integration checks but no controlled held-out generation benchmark establishing reliable gains. Transfer to answering, summarization and continuation is also unestablished.

T5 provides learned task-specific rewriting; Qwen provides adjustable interventions. This is not a controlled comparison between them: model sizes, inference paths and safeguards differ. Establishing which approach better serves users requires an independent test set, matched evaluation conditions and human judgments of preserved meaning and usefulness.

## 4. User evidence

Approximately **three to four people outside the team tried the running product**, according to the team's account. Trial recordings are linked in [Session 11](../session11.md#user--validation-learning) and [Session 12](../session12.md#user--validation-learning), including the [later trial video](https://youtu.be/AqNsEkvw-4o). This supports a preliminary qualitative account of use. The reviewed records do not establish participant-level task completion, timing or suggestion-acceptance rates, so we cannot claim measured productivity gains.

The reports document installation friction around Python, model files and the local service. We subsequently added setup files, automatic model acquisition, a Desktop launcher, a three-step Community guide and refreshing service-status indicators. We have not quantified the resulting change in setup failures or time.

Team lab experiments revealed a different problem: accumulated layer selections were hard to inspect, and ordering-based colours resembled quality recommendations. Direct layer toggles, active-direction summaries and feature-identifying colours made the intervention easier to read. These are team-observed improvements, not participant-attributed outcomes. The next user study should assign writing tasks and record completion, accepted suggestions and meaning-preservation judgments alongside contemporaneous session evidence.

## 5. Ethics and limitations

**Data rights.** GYAFC is access-controlled and is not ours to redistribute. We keep source corpora outside Git and document access and provenance; distributing derived model weights still requires checking the applicable terms. EPITOME attribution is retained in the [license notice](../../docs/licenses/EPITOME_ATTRIBUTION.txt). Publicly accessible email or social-media text should not be treated as unrestricted data. The formality scorer is documented as CC BY-NC-SA 4.0, so this prototype is not evidence of commercial licensing clearance.

**Privacy.** In the default local extension path, requested text goes to the user's local Python service rather than a remote generation provider. Initial model acquisition needs internet access. Synthetic pair generation is a separate teacher-API workflow; real private drafts should not be used as seeds without appropriate permission. An AWS-hosted lab would send inputs to that server and needs explicit retention, access and workload policies. We do not claim production privacy assurances for an undeployed service.

**Bias and model error.** “Formal” or “polite” can encode cultural and dialect preferences, and toxicity detection can miss passive aggression or overreact to vocabulary. We have not completed a dialect or demographic fairness evaluation. Synthetic teachers can reproduce stylistic biases and change stance. Empathy controls are not validated mental-health support. Users retain the original text and control replacement; the value guard can reject an edit but cannot protect every fact, relationship or intention.

Before recommending settings or expanding deployment, we need independent task-level evaluation, human meaning review and calibration of combined interventions. The observed formality gains establish useful experimental control, but their content-preservation costs remain a central product limitation.
