# SecondThought: local rewriting and an activation-steering lab

**Team:** Nandan Prince, Ayman Sayed, Sai Rahul Meda and Mohamed Ziyadh  
**Draft for team review · Evidence reviewed through November 30, 2026**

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

Detoxify estimates toxicity and a RoBERTa ranker estimates formality on 0–1 scales. `all-mpnet-base-v2` measures source–rewrite cosine similarity. Rule-based checks measure recognized-value preservation and unsupported additions. We use these diagnostics alongside held-out corpus scores, workplace development tests and a separate synthetic benchmark. Assessing whether a rewrite preserves intent requires human judgment.

### 3.1 Fine-tuning

Fine-tuning teaches one T5-small model to predict target rewrites for two tasks. Each source sentence carries a task prefix, and the paired target supplies the wording the model learns to produce.

```mermaid
flowchart TD
    G["GYAFC · 104,562 training pairs<br/>Informal → formal"] --> F["Prefix source with formalize:"]
    P["ParaDetox · 15,787 training pairs<br/>Toxic → neutral"] --> D["Prefix source with detoxify:"]
    F --> T["Fine-tune T5-small · 60.5M parameters<br/>120,349 pairs · three epochs"]
    D --> T
    T --> C["One multitask checkpoint · both-t5"]
    C --> R["Extension · detoxify → value check → formalize → value check"]
```

ParaDetox was split by normalized unique input so alternative rewrites of one source stayed together. GYAFC retained its supplied partitions, excluding 10 validation and 27 test sources also present in training. The prepared held-out sets contained 1,972 detoxification and 2,721 formalization examples.

[Session 07](../session07.md) records T5 test losses of 0.898 for ParaDetox and 1.159 for GYAFC. Four-reference GYAFC BLEU was **75.07 versus 50.07 for copying the input**: an improvement against a lexical-overlap baseline, not a measure of human-rated usefulness. The [training notebook](../../research/notebooks/train_both.ipynb) now contains a separate SmolLM2 experiment with 76.36 BLEU; we do not attribute that score to T5. The downloadable T5 artifact has not been re-evaluated against the historical held-out result, so checkpoint-level equivalence remains unverified.

### 3.2 Activation steering

Activation steering provides adjustable tone control without retraining for each experiment. Activations are the numerical representations computed inside the model. A vector estimates a feature-associated direction; adding it at a selected layer changes the representation used to predict subsequent tokens. The prompt specifies the task and the intervention influences its execution. Neither guarantees preserved meaning.

#### Extracting a feature direction

```mermaid
flowchart TD
    A["GYAFC · 8,000 informal/formal extraction pairs"] --> B["Frozen Qwen2.5-0.5B-Instruct<br/>Record activations at each of 24 decoder blocks"]
    B --> C["Pool each text's activations<br/>Mean tokens or final token"]
    C --> D["Subtract informal from formal<br/>Average the differences across pairs"]
    D --> E["48 formality vectors · 24 layers × 2 pooling choices"]
    E --> O["Ordering check · 2,000 held-out GYAFC pairs"]
    E --> S["Generation · select a layer and multiply its vector by α"]
    I["Workplace input + rewrite prompt"] --> H["Add the scaled vector to the chosen block during generation"]
    S --> H
    H --> R["Steered rewrite · Qwen weights stay frozen"]
```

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

### 3.3 Synthetic workplace benchmark

We generated 160 workplace examples from team-written scenarios and retained 159 after structural checks. The [benchmark dataset](../../data/workplace_eval/formality-synthetic-v1.jsonl) is split by scenario family, with 40 development and 119 test messages, including already-formal controls. We swept all 24 Qwen layers at nine α values from −2 to +2 in steps of 0.5. Each run changed one layer and used the same rewrite prompt and raw, final-token-pooled formality vectors. The eight nonzero strengths gave 192 settings, plus a shared prompt-only baseline at α = 0, for 30,687 rewrites.

#### How layer and strength affect the rewrite

**Steering increased formality beyond what the prompt achieved on its own.** At layer 11 and α = +0.5, the setting fixed before the benchmark, the mean formality gain was 0.071 (95% scenario-family bootstrap interval 0.035–0.110). At that setting, source similarity fell from 0.946 to 0.917 and recognized-value recall fell by 5.3 percentage points.

![Formality, source similarity and recognized-value recall curves for all 24 layers across nine strengths, with layers 3, 11 and 12 highlighted](images/synthetic-layer-alpha-sweep.png)

The full sweep shows that both choices matter. Negative strengths generally reduced formality. Positive strengths produced the largest gains in the middle layers, where stronger settings often also reduced similarity and value recall. Formality fell at least once as positive strength increased in 20 of the 24 layers. The raw vectors have different norms across layers, so a shared α can apply different-sized changes.

![Nine steering strengths at layers 11 and 12, showing formality, source similarity and recognized-value recall on the synthetic test set](images/synthetic-formality-alpha.png)

At the same α = +0.5, layer 12 scored 0.731 for formality versus 0.723 at layer 11, with slightly higher value recall (89.0% versus 87.6%). Across layer 12, formality rose to 0.887 at +1.0 and peaked at **0.921 at +1.5**, the setting that scored highest on the development split. At that peak, test similarity dropped to 0.810 and value recall to 71.4%. Going to +2.0 reduced both formality and recall further. These layer 12 comparisons are exploratory. They show how strongly the model responds to the intervention and why the highest formality score alone is a poor guide to choosing a setting.

#### Choosing a setting that preserves content

We screened the development results for settings that gained at least 0.02 formality over prompt-only while losing at most 0.02 on each of three measures: similarity, recognized-value recall and required-term recall. We also required zero empty or truncated outputs. Two settings passed. **Layer 3 at α = −0.5** had the higher formality score, gaining 0.038 on development with a 1.2-point loss in value recall. On the test split, the gain shrank to 0.009 (95% interval −0.009 to +0.025) and value recall fell 4.9 points below prompt-only. This sweep gave us a way to screen settings for preservation, but it did not establish a default. The selection rules were set after an interim look at test results, and the candidate needs a fresh test.

#### How the lab compares with the extension

![Formality versus recognized-value recall for all 192 nonzero Qwen settings and Fine-Tuned-T5 on the same synthetic test messages](images/synthetic-system-tradeoffs.png)

| System on the same 119 test messages | Formality | Similarity | Recognized-value recall | Required-term recall |
| --- | ---: | ---: | ---: | ---: |
| Qwen, prompt only | 0.652 | 0.946 | 92.9% | 92.7% |
| Qwen, layer 11 at α = +0.5 | 0.723 | 0.917 | 87.6% | 90.3% |
| Qwen, layer 12 at α = +1.5 | 0.921 | 0.810 | 71.4% | 75.9% |
| Fine-Tuned-T5 | 0.808 | 0.984 | 95.1% | 98.9% |

**Fine-Tuned-T5 scored 0.808 for formality while retaining 95.1% of recognized values and 98.9% of required terms.** This is the extension's `both-t5` checkpoint with both passes and the value guard enabled. Across the full sweep, no Qwen steering setting matched or exceeded it on all four metrics in the table. The lab showed how far the formality score could move. The extension paired a higher formality score than prompt-only Qwen with stronger preservation on these messages.

The extension benchmark tested rewriting after a request, bypassing browser triggers. The systems differed in model, decoding and safeguards, so the comparison evaluates each as configured. The messages had little toxicity and were scored automatically without independent human review. Detoxification, other steering features and tasks beyond rewriting need their own generation evaluations.

## 4. User evidence

Approximately **three to four people outside the team tried the running product**, according to the team's account. Trial recordings are linked in [Session 11](../session11.md#user--validation-learning) and [Session 12](../session12.md#user--validation-learning), including the [later trial video](https://youtu.be/AqNsEkvw-4o). This supports a preliminary qualitative account of use. The reviewed records do not establish participant-level task completion, timing or suggestion-acceptance rates, so we cannot claim measured productivity gains.

The reports document installation friction around Python, model files and the local service. We subsequently added setup files, automatic model acquisition, a Desktop launcher, a three-step Community guide and refreshing service-status indicators. We have not quantified the resulting change in setup failures or time.

Team lab experiments revealed a different problem: accumulated layer selections were hard to inspect, and ordering-based colours resembled quality recommendations. Direct layer toggles, active-direction summaries and feature-identifying colours made the intervention easier to read. These are team-observed improvements, not participant-attributed outcomes. The next user study should assign writing tasks and record completion, accepted suggestions and meaning-preservation judgments alongside contemporaneous session evidence.

## 5. Ethics and limitations

**Data rights.** GYAFC is access-controlled and is not ours to redistribute. We keep source corpora outside Git and document access and provenance; distributing derived model weights still requires checking the applicable terms. EPITOME attribution is retained in the [license notice](../../docs/licenses/EPITOME_ATTRIBUTION.txt). Publicly accessible email or social-media text should not be treated as unrestricted data. The formality scorer is documented as CC BY-NC-SA 4.0, so this prototype is not evidence of commercial licensing clearance.

**Privacy.** In the default local extension path, requested text goes to the user's local Python service rather than a remote generation provider. Initial model acquisition needs internet access. Synthetic pair generation is a separate teacher-API workflow; real private drafts should not be used as seeds without appropriate permission. An AWS-hosted lab would send inputs to that server and needs explicit retention, access and workload policies. We do not claim production privacy assurances for an undeployed service.

**Bias and model error.** “Formal” or “polite” can encode cultural and dialect preferences, and toxicity detection can miss passive aggression or overreact to vocabulary. We have not completed a dialect or demographic fairness evaluation. Synthetic teachers can reproduce stylistic biases and change stance. Empathy controls are not validated mental-health support. Users retain the original text and control replacement; the value guard can reject an edit but cannot protect every fact, relationship or intention.

Before recommending default steering settings or expanding deployment, we need independent workplace examples, human review of meaning preservation and tests of combined interventions.
