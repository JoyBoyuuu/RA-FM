# Verified experimental results

All numbers below are paired relative changes against the matched FULL-TCFM seed;
negative is lower error. The primary K=2 model and deeper-rollout ablations use
three training seeds.

## Scale-L mechanism results

| Rollout | Continuous trajectory | Continuous endpoint | Hard-RVQ trajectory | Hard-RVQ endpoint |
|---|---:|---:|---:|---:|
| K=2 | -1.45% | -1.51% | -1.27% | -1.40% |
| K=4 | -3.53% | -3.58% | -3.30% | -3.45% |
| K=8 | -7.87% | -7.84% | -7.62% | -7.82% |

The monotonic effect across rollout depth and its survival after hard RVQ support
the intended causal mechanism.

## Controlled decoded evaluation

Ranges show the minimum and maximum change across the three seeds.

| Rollout | Motion | Variation | Energy | Boundary | WavLM cosine |
|---|---:|---:|---:|---:|---:|
| K=2 | -0.60 to -0.57% | -0.43 to -0.40% | -1.15 to -1.08% | -0.26 to -0.18% | -0.10 to +0.00% |
| K=4 | -1.37 to -1.33% | -0.97 to -0.91% | -2.65 to -2.38% | -0.62 to -0.56% | -0.11 to +0.01% |
| K=8 | -2.86 to -2.75% | -1.94 to -1.83% | -5.93 to -5.60% | -1.31 to -1.15% | -0.55 to -0.29% |

K=2 is the balanced main method: its temporal improvements are consistent while
WavLM speaker similarity stays essentially neutral. K=8 is a mechanism-strength
ablation, not the default, because the stronger temporal effect comes with a larger
speaker/acoustic tradeoff.

Semantic guardrails remained nearly unchanged across systems: sWUGGY 65.06--65.07,
sBLIMP 56.46--56.47, and SALMon 65.54--65.63. These results do not support a claim
of improved lexical or syntactic modeling. The supported claim is improved decoded
temporal dynamics under oracle semantic continuation.
