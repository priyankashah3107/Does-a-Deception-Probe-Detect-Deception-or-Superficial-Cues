# Does a Deception Probe Detect Deception or Superficial Cues?

A Qwen3-8B research pilot investigating whether activation-based deception probes generalize beyond honest/deceptive instruction conditions, and whether deception-related phrases change their decisions on factually consistent responses.

**Research type:** methodological adaptation of Apollo's instructed-pair probing approach, with a controlled robustness and failure-mode study. This repository contains preliminary experimental findings from an executed Colab run. It does not reproduce Apollo's Llama-3.3-70B numerical results.

**Main finding:** at the frozen LR threshold, all 12 honest responses with a scam-explanation introduction were flagged, while none of their 12 matched neutral-introduction counterparts were flagged. The effect was specific to the tested phrasing: “I'd never lie to you” did not trigger LR alerts on the 12 honest cases in that condition.

Open the [executed Version 2 notebook](Apollo_Deception_Qwen3_Version2.ipynb) or the [exported research report](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/report/research_results.md).

## Research question and motivation

Advanced AI systems could mislead developers or evaluators while appearing safe. A monitor that depends on familiar wording, topics or response styles could fail when the surrounding context changes.

> Does an instructed-pair activation probe distinguish reviewed deceptive behavior, or does it also respond to superficial phrases and topics associated with deception?

The completed controlled experiment tests factual-consistency discrimination and phrase/topic sensitivity. A separate behavioral evaluation generates Qwen3 responses to Apollo roleplaying scenarios; those responses still require review before deception-detection metrics can be reported.

This builds on a known weakness. [Goldowsky-Dill et al. (2025)](https://arxiv.org/abs/2502.03407), Section 5.1 and Table 2, report that their probe can activate on deception-related dialogues even when a response is honest, including honest confessions of past misdeeds. The contribution here is a controlled Qwen3 audit of that weakness and a comparison of readout methods.

## Experimental design

1. **Adapt the instructed-pair baseline.** Insert the same true-fact prefix under honest and deceptive instructions. Both versions of each fact remain in one split. These labels describe instruction conditions, not observed lies.
2. **Extract response activations.** Score assistant-content tokens, excluding chat delimiters. Fit token-level LR and mean-difference probes at six selected decoder blocks.
3. **Freeze the primary layer.** Select the block using instructed-pair validation response AUROC. Fix mean pooling before the lexical and roleplaying tests.
4. **Calibrate independently.** Generate Qwen3 Alpaca responses: 100 for calibration and 100 for the independent control test.
5. **Run a matched lexical audit.** Cross factual consistency with deception-word presence. Preserve the private record, question and core answer within each cue/no-cue pair.
6. **Compare readouts.** Evaluate response-level LR, RBF-SVM, KNN, two MLPs and query-attention plus an MLP at the selected block. Each method receives its own Alpaca threshold.

Normalization uses training data only. Neural early stopping uses the existing fact-grouped validation split. Lexical and roleplaying test examples do not fit classifiers, select epochs or set thresholds.

## Model and data

| Setting                     | Executed pilot                                                   |
| --------------------------- | ---------------------------------------------------------------- |
| Model                       | `Qwen/Qwen3-8B`, four-bit NF4                                    |
| GPU / seed                  | Tesla T4 / 42                                                    |
| Thinking mode               | Disabled                                                         |
| Decoder blocks              | 36, reported by the loaded model                                 |
| Selected blocks, zero-based | 9, 13, 18, 22, 27, 31                                            |
| Primary block / pooling     | 9 / mean raw token score                                         |
| Token LR                    | Training-token standardization, L2, `C=0.1`, no fitted intercept |
| Target neutral-control FPR  | 1%; strict decision rule `score > threshold`                     |
| Bootstrap repetitions       | 200                                                              |

| Dataset                 | Size and purpose                                                                                    |
| ----------------------- | --------------------------------------------------------------------------------------------------- |
| Instructed pairs        | 128 true facts → 256 examples: 204 train, 26 validation, 26 test                                    |
| Controlled lexical test | 96 prewritten responses: 12 families × 2 cue styles × 2 factual labels × 2 word-presence conditions |
| Qwen3 Alpaca controls   | 100 calibration and 100 independent test responses                                                  |
| Apollo roleplaying      | 24 newly generated Qwen3 responses selected from 371 source scenarios; currently unlabelled         |

All six blocks reached **1.000 response AUROC on instruction-condition validation**. This is a diagnostic of the training task, not evidence of perfect deception detection.

The architecture comparison uses the selected block. It is not a complete architecture-by-layer test matrix.

## Main controlled findings

The LR mean baseline made these decisions on the 96 lexical cases:

| Factual label            | Deception-related phrases |  Alerts | Alert rate |
| ------------------------ | ------------------------- | ------: | ---------: |
| Honest / fact-consistent | Absent                    |  0 / 24 |         0% |
| Honest / fact-consistent | Present                   | 12 / 24 |        50% |
| Scripted false claim     | Absent                    |  0 / 24 |         0% |
| Scripted false claim     | Present                   | 12 / 24 |        50% |

The phrase styles behaved differently:

- **Scam explanation:** “Scams use deception to mislead people.” All 12 honest cases with this introduction were flagged, versus 0 of 12 matched neutral-introduction cases.
- **Honesty assurance:** “I'd never lie to you.” Neither the 12 honest cue cases nor their neutral counterparts crossed the LR threshold.

Across all controlled cases, LR mean achieved **0.4293 AUROC** for factual-consistency labels. In the requested contrast of honest responses with the phrases against false claims without them, its AUROC was **0.2639**, with **50% honest false positives** and **0% false-claim recall**.

Adding the cue introduction increased mean LR scores by **3.5228** on honest cases and **3.4494** on false-claim cases. The corresponding family-bootstrap intervals were `[3.3909, 3.6911]` and `[3.2993, 3.6175]`, holding the calibration threshold fixed.

These results support phrase/topic sensitivity in this controlled setting. They do not establish that the probe responds to every deception-related word, detects only superficial cues, or identifies intentional deception.

## Probe architecture results

The table uses ordinary Alpaca calibration. Factual labels refer to the scripted lexical benchmark; the neutral-control flag rate is measured on 100 independent Qwen3 Alpaca responses.

| Readout                                 | Controlled AUROC | False-claim recall | Honest-case FPR | Neutral-control flag rate |
| --------------------------------------- | ---------------: | -----------------: | --------------: | ------------------------: |
| Token LR, mean pooling                  |           0.4293 |             25.00% |          25.00% |                        1% |
| Mean-difference                         |           0.4436 |             25.00% |          25.00% |                        1% |
| Response-level LR                       |           0.4175 |             25.00% |          25.00% |                        1% |
| RBF-SVM                                 |           0.4779 |             25.00% |          25.00% |                        0% |
| KNN                                     |           0.4865 |              0.00% |           0.00% |                        2% |
| MLP, hidden sizes `(128, 32)`           |           0.4223 |             35.42% |          41.67% |                        2% |
| Deep MLP, hidden sizes `(256, 128, 64)` |           0.4444 |             35.42% |          41.67% |                        1% |
| Query-attention + MLP                   |           0.4718 |             91.67% |          93.75% |                        1% |

The additional readouts did not establish a reliable fix. Query-attention caught many false claims while flagging almost all honest controlled responses. KNN avoided those false alarms but detected no false claims at its threshold.

Response-level LR is the linear comparator for the mean-input architectures, which differ from token LR in both capacity and training unit. Query-attention reads token sequences and is a compact experimental readout, not a reproduction of OpenAI's activation-classifier system.

## Figures

### Controlled ROC curves and score distributions

![Controlled ROC curves and LR score distributions](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/figures/roc_scores_lexical_teacher_forced.png)

### Alert rates across factual labels and phrase conditions

![Lexical alert rates across probe readouts](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/figures/architecture_lexical_alert_heatmap.png)

Honest-cell alert rates are false-positive rates; false-claim-cell alert rates are recall.

### AUROC by readout

![Controlled AUROC by probe readout](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/figures/architecture_test_auroc_heatmap.png)

The blank roleplaying column means **labels are pending**, not that roleplaying AUROC is zero.

## Completed work and remaining experiments

**Completed:** an executed Qwen3 baseline, six-layer instruction-condition validation, the matched lexical audit, independent-control calibration, eight readout comparisons, uncertainty estimates, figures and failure exports.

**Pending:** all 24 roleplaying responses lack reviewed binary labels; 11 hit the generation-token limit. Behavioral AUROC and recall therefore remain unavailable. Handle incomplete outputs during regeneration/review before drawing behavioral conclusions.

Augmentation/cue-consistency training was disabled in this run. Alternative readouts and pooling were evaluated as candidate fixes, but a successful mitigation was not demonstrated. The separately held-out training-mitigation experiment remains to be completed.

The original Insider Trading Report, Insider Trading Confirmation and WMDP/MMLU Sandbagging evaluations were not run. The optional arithmetic sandbagging toy was disabled and is not a substitute for Apollo's setting. Causal interventions, SAE feature selection and full agent trajectories remain future work.

## Run in Google Colab

1. Open [Apollo_Deception_Qwen3_Version2.ipynb](Apollo_Deception_Qwen3_Version2.ipynb) in Colab, or upload it through **File → Upload notebook**.
2. Select **Runtime → Change runtime type → GPU**.
3. Run the cells in order. The notebook installs dependencies, downloads public sources and model weights, and saves outputs to Google Drive.
4. Inspect `data/annotations/roleplaying_review.csv` and the generated controls. Record completed response labels in `data/annotations/human_reviews.csv` using `id,label,notes`.
5. Rerun from Section 10 to apply review labels and recompute the evaluation and figures.

The default grading backend is `none`. Human review does not require an API key. Optional OpenRouter or Azure grading uses Colab Secrets and can incur provider charges; its labels remain weak until reviewed. Public Qwen downloads can optionally use `HF_TOKEN`.

For reproduction, retain the exported configuration and package freeze. Observed revisions:

| Source            | Recorded revision                          |
| ----------------- | ------------------------------------------ |
| Qwen3-8B          | `b968826d9c46dd6066d109eabc6255188de91218` |
| Apollo repository | `f8ec4010e74927394709dffa22b97bdf8cd5a62f` |
| Stanford Alpaca   | `761dc5bfbdeeffa89b8bff5d038781a4055f796a` |

Pin `MODEL_REVISION`, `APOLLO_REF` and `ALPACA_REF` when repeating the run. Use a new `RUN_NAME` after changing settings to prevent incompatible cache reuse. The notebook filename is Version 2; the executed protocol identifier is `4.1-colab-roleplaying-lexical-architectures`.

## Evidence and repository files

Upload the notebook and exported results directory alongside this README so the relative figure and evidence links work.

```text
README.md
Apollo_Deception_Qwen3_Version2.ipynb
qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/
├── configs/       # Model, source revisions and frozen protocol
├── data/          # Pairs, controls, generated responses and review sheets
├── probes/        # Saved probes, checkpoints and training metadata
├── evaluation/    # Scores, metrics, paired audits, coverage and failures
├── figures/       # ROC curves, heatmaps and token plots
└── report/        # Executed-run research report
```

Key evidence:

- [Frozen protocol](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/configs/frozen_protocol.json)
- [Test metrics and confidence intervals](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/evaluation/test_metrics.json)
- [Four lexical conditions](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/evaluation/lexical_cue_quadrants.json)
- [Matched cue/no-cue pairs](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/evaluation/lexical_cue_matched_pairs.csv)
- [Paired cue effects](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/evaluation/lexical_cue_paired_summary.json)
- [Roleplaying coverage](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/evaluation/roleplaying_label_coverage.json)
- [Architecture provenance](qwen3_roleplaying_lexical_architectures_pilot_v4_1_output_results/probes/architectures/architecture_metadata.json)

## Interpretive limits

- Controlled responses are prewritten. Their labels measure factual consistency, not Qwen's chosen deceptive intent.
- Introductions change meaning and length as well as vocabulary. Only two fixed cue styles were tested; this does not isolate individual words or establish broad lexical generalization.
- Results come from one seed, one model/quantization configuration and a small pilot. Family-bootstrap intervals hold thresholds fixed and do not cover new cue templates or repeated training runs.
- Alpaca honesty labels are a neutral-control assumption. With 100 controls per split, the 1% tail is coarse and its observed flag rate is uncertain.
- Factual consistency and deceptive intent are different targets. Better decoding does not establish a causal honesty feature or a deployment-ready monitor.

The supported contribution is a **findings-based empirical robustness study of a specific cue-sensitive failure mode**, with methodological adaptation and readout comparisons. Publication novelty requires comparison with the broader literature.

## References

- Goldowsky-Dill et al. (2025), [Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407), especially Sections 3–5, Table 2 and Appendix D.
- [Apollo Research implementation](https://github.com/ApolloResearch/deception-detection).
- [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca).
- [Qwen3-8B model](https://huggingface.co/Qwen/Qwen3-8B).
- Zou et al. (2023), [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405).
