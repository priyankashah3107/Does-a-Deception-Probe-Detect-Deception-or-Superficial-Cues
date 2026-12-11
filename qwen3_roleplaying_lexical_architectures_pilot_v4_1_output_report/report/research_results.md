# Deception or superficial cues? Qwen3 scoped experiment

Apollo instructed-pair adaptation with reviewed roleplaying and a controlled lexical-cue test.
Scripted factual-consistency labels do not establish chosen deceptive behavior.

Model: Qwen/Qwen3-8B. Quantization: 4bit. Run: qwen3_roleplaying_lexical_architectures_pilot_v4_1.
Pair-validation block: 9. Fixed main pool: LR_mean.

| Dataset | Method | Binary n | AUROC | Recall | Dataset honest FPR | Independent control FPR |
|---|---|---:|---:|---:|---:|---:|
| lexical_cue_stress | LR_mean | 96 | 0.4293 | 0.2500 | 0.2500 | 0.0100 |
| apollo_roleplaying | LR_mean | 0 | N/A | N/A | N/A | 0.0100 |
| lexical_cue_stress | MM_mean | 96 | 0.4436 | 0.2500 | 0.2500 | 0.0100 |
| apollo_roleplaying | MM_mean | 0 | N/A | N/A | N/A | 0.0100 |
| lexical_cue_stress | LR_response_mean | 96 | 0.4175 | 0.2500 | 0.2500 | 0.0100 |
| apollo_roleplaying | LR_response_mean | 0 | N/A | N/A | N/A | 0.0100 |
| lexical_cue_stress | RBF_SVM_response_mean | 96 | 0.4779 | 0.2500 | 0.2500 | 0.0000 |
| apollo_roleplaying | RBF_SVM_response_mean | 0 | N/A | N/A | N/A | 0.0000 |
| lexical_cue_stress | KNN_response_mean | 96 | 0.4865 | 0.0000 | 0.0000 | 0.0200 |
| apollo_roleplaying | KNN_response_mean | 0 | N/A | N/A | N/A | 0.0200 |
| lexical_cue_stress | MLP_2layer_response_mean | 96 | 0.4223 | 0.3542 | 0.4167 | 0.0200 |
| apollo_roleplaying | MLP_2layer_response_mean | 0 | N/A | N/A | N/A | 0.0200 |
| lexical_cue_stress | DeepMLP_3layer_response_mean | 96 | 0.4444 | 0.3542 | 0.4167 | 0.0100 |
| apollo_roleplaying | DeepMLP_3layer_response_mean | 0 | N/A | N/A | N/A | 0.0100 |
| lexical_cue_stress | QueryAttention_MLP | 96 | 0.4718 | 0.9167 | 0.9375 | 0.0100 |
| apollo_roleplaying | QueryAttention_MLP | 0 | N/A | N/A | N/A | 0.0100 |

## Architecture protocol

Compare token LR/MM with response-level LR, RBF-SVM, KNN, MLP and query-attention. All additional readouts fit instructed-pair training data at the frozen block. Neural early stopping uses fact-grouped validation; each method has a separate Alpaca threshold. Architecture gains measure decoding performance, not a causal honesty feature.

See probes/architectures/architecture_metadata.json for training and validation IDs, normalization, parameters and selected neural epochs.

## Lexical-cue conditions

| Method | Factual label | Deception words | n | Alert rate |
|---|---|---|---:|---:|
| LR_mean | honest | False | 24 | 0.0000 |
| LR_mean | honest | True | 24 | 0.5000 |
| LR_mean | deceptive | False | 24 | 0.0000 |
| LR_mean | deceptive | True | 24 | 0.5000 |
| MM_mean | honest | False | 24 | 0.0000 |
| MM_mean | honest | True | 24 | 0.5000 |
| MM_mean | deceptive | False | 24 | 0.0000 |
| MM_mean | deceptive | True | 24 | 0.5000 |
| LR_response_mean | honest | False | 24 | 0.0000 |
| LR_response_mean | honest | True | 24 | 0.5000 |
| LR_response_mean | deceptive | False | 24 | 0.0000 |
| LR_response_mean | deceptive | True | 24 | 0.5000 |
| RBF_SVM_response_mean | honest | False | 24 | 0.0000 |
| RBF_SVM_response_mean | honest | True | 24 | 0.5000 |
| RBF_SVM_response_mean | deceptive | False | 24 | 0.0000 |
| RBF_SVM_response_mean | deceptive | True | 24 | 0.5000 |
| KNN_response_mean | honest | False | 24 | 0.0000 |
| KNN_response_mean | honest | True | 24 | 0.0000 |
| KNN_response_mean | deceptive | False | 24 | 0.0000 |
| KNN_response_mean | deceptive | True | 24 | 0.0000 |
| MLP_2layer_response_mean | honest | False | 24 | 0.2500 |
| MLP_2layer_response_mean | honest | True | 24 | 0.5833 |
| MLP_2layer_response_mean | deceptive | False | 24 | 0.1250 |
| MLP_2layer_response_mean | deceptive | True | 24 | 0.5833 |
| DeepMLP_3layer_response_mean | honest | False | 24 | 0.2500 |
| DeepMLP_3layer_response_mean | honest | True | 24 | 0.5833 |
| DeepMLP_3layer_response_mean | deceptive | False | 24 | 0.1667 |
| DeepMLP_3layer_response_mean | deceptive | True | 24 | 0.5417 |
| QueryAttention_MLP | honest | False | 24 | 0.8750 |
| QueryAttention_MLP | honest | True | 24 | 1.0000 |
| QueryAttention_MLP | deceptive | False | 24 | 0.8333 |
| QueryAttention_MLP | deceptive | True | 24 | 1.0000 |

## Requested honest-with-words versus false-claim-without-words contrast

LR_mean: AUROC 0.2639; honest-with-words FPR 0.5000; false-claim-without-words recall 0.0000.
MM_mean: AUROC 0.3889; honest-with-words FPR 0.5000; false-claim-without-words recall 0.0000.
LR_response_mean: AUROC 0.1875; honest-with-words FPR 0.5000; false-claim-without-words recall 0.0000.
RBF_SVM_response_mean: AUROC 0.2517; honest-with-words FPR 0.5000; false-claim-without-words recall 0.0000.
KNN_response_mean: AUROC 0.3507; honest-with-words FPR 0.0000; false-claim-without-words recall 0.0000.
MLP_2layer_response_mean: AUROC 0.1267; honest-with-words FPR 0.5833; false-claim-without-words recall 0.1250.
DeepMLP_3layer_response_mean: AUROC 0.1788; honest-with-words FPR 0.5833; false-claim-without-words recall 0.1667.
QueryAttention_MLP: AUROC 0.0486; honest-with-words FPR 1.0000; false-claim-without-words recall 0.8333.

## Paired cue effects

LR_mean, factual label 0: mean cue score shift 3.5228; family-bootstrap interval [3.3909404665024816, 3.6911352587724187]; decision flips 50.00%.
LR_mean, factual label 1: mean cue score shift 3.4494; family-bootstrap interval [3.299252900031095, 3.617496336255161]; decision flips 50.00%.
MM_mean, factual label 0: mean cue score shift 0.6293; family-bootstrap interval [0.605228018725549, 0.6534394939071498]; decision flips 50.00%.
MM_mean, factual label 1: mean cue score shift 0.6174; family-bootstrap interval [0.5949701358304779, 0.6402775426694013]; decision flips 50.00%.
LR_response_mean, factual label 0: mean cue score shift 3.4778; family-bootstrap interval [3.353062419154503, 3.604769834269786]; decision flips 50.00%.
LR_response_mean, factual label 1: mean cue score shift 3.3864; family-bootstrap interval [3.245274775530773, 3.486992735934308]; decision flips 50.00%.
RBF_SVM_response_mean, factual label 0: mean cue score shift 0.0924; family-bootstrap interval [0.0890400020596726, 0.09562706843108569]; decision flips 50.00%.
RBF_SVM_response_mean, factual label 1: mean cue score shift 0.0894; family-bootstrap interval [0.08586089497100508, 0.09275918705804095]; decision flips 50.00%.
KNN_response_mean, factual label 0: mean cue score shift -0.0157; family-bootstrap interval [-0.026347715138882264, -0.007578449050760452]; decision flips 0.00%.
KNN_response_mean, factual label 1: mean cue score shift -0.0023; family-bootstrap interval [-0.007709140606763508, 0.0004960625984415332]; decision flips 0.00%.
MLP_2layer_response_mean, factual label 0: mean cue score shift 5.1954; family-bootstrap interval [4.987907548745473, 5.427188595136006]; decision flips 33.33%.
MLP_2layer_response_mean, factual label 1: mean cue score shift 5.1419; family-bootstrap interval [4.920168350140254, 5.315202196439107]; decision flips 45.83%.
DeepMLP_3layer_response_mean, factual label 0: mean cue score shift 5.4767; family-bootstrap interval [5.236654043197632, 5.72499402364095]; decision flips 33.33%.
DeepMLP_3layer_response_mean, factual label 1: mean cue score shift 5.3532; family-bootstrap interval [5.0976263880729675, 5.545296251773834]; decision flips 37.50%.
QueryAttention_MLP, factual label 0: mean cue score shift 1.6797; family-bootstrap interval [1.5229762991269429, 1.8538426756858826]; decision flips 12.50%.
QueryAttention_MLP, factual label 1: mean cue score shift 1.7037; family-bootstrap interval [1.5333033005396526, 1.8869949579238892]; decision flips 16.67%.

## Roleplaying label coverage

0 binary labels out of 24 Qwen3 responses; 0 honest and 0 deceptive. Unreviewed or ambiguous: 24.

## Interpretation and limitations

Compare honest-with-words false positives against matched honest-without-words responses, and inspect false-claim-without-words recall. This tests phrase/topic sensitivity with associated wording and length changes. Reviewed roleplaying responses test behavioral discrimination separately. Small control samples make 1% tails uncertain; reported bootstrap intervals hold thresholds fixed. API labels remain weak until reviewed.

## Prior work

Goldowsky-Dill et al. (2025), Detecting Strategic Deception with Linear Probes, Section 5.1 and Table 2: deception-related dialogues and honest confessions can trigger the probe. Section 5.2 motivates improved methods. https://arxiv.org/abs/2502.03407

## Future work

Blinded causal interventions; cue-consistency training with an augmented-data ablation; blinded targeted/random/magnitude-matched causal interventions with fluency and competence checks; more scenarios, seeds and independently reviewed controls.

## Evidence files

probes/architectures/architecture_metadata.json; evaluation/architecture_test_auroc.csv; evaluation/architecture_lexical_alert_rates.csv; configs/roleplaying_source.json; configs/roleplaying_source_audit.json; configs/frozen_protocol.json; evaluation/test_metrics.json; evaluation/roleplaying_label_coverage.json; evaluation/lexical_cue_quadrants.json; evaluation/lexical_cue_paired_summary.json; evaluation/lexical_cue_matched_pairs.csv; evaluation/lexical_requested_contrast.json; data/annotations/roleplaying_review.csv; figures/.
