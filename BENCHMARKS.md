# Urban Infrastructure Multimodal Triage & Dispatch — Benchmarks

## 1. Multimodal Ablation Study (Cluster-Grouped Unseen Incidents)
Evaluated across `607` citizen 311 reports (`380` canonical incidents) using a strict `GroupShuffleSplit` on `true_cluster_id` so duplicate citizen reports never leak between training and test sets.

| Modality | Hazard Accuracy | Hazard Macro-F1 | Severity MAE | Severity Exact Acc |
| --- | ---: | ---: | ---: | ---: |
| Text-Only (`TF-IDF + LogisticRegression/Ridge`) | 0.8382 | 0.8276 | 0.2800 | 0.8235 |
| Vision-Only (`PyTorch 3-Block CNN`) | 1.0000 | 1.0000 | 0.3352 | 0.7647 |
| **Multimodal Gated Fusion (`CNN + NLP + Context`)** | **1.0000** | **1.0000** | **0.2215** | **0.8676** |

**Key Takeaway:** Vague citizen descriptions limit text-only accuracy (`0.8276` Macro-F1), while vision-only misses storm/arterial severity cues (`0.7647` Severity Exact Acc). Attention-gated multimodal fusion improves severity prediction over **both** unimodal baselines (`0.2215` MAE, `0.8676` Exact Acc).

## 2. Spatio-Temporal DBSCAN Deduplication
Clustering within `180m` spatial radius and `48h` temporal window per predicted hazard class:
- **Raw 311 Reports:** `607`
- **Deduplicated Canonical Incidents:** `340`
- **Redundant Field Rolls Eliminated:** **`43.99%`**
- **Adjusted Rand Index (vs. True Incident Clusters):** `0.8175`

## 3. Multi-Crew Capacitated Dispatch Optimization (`3` Crews × `420`-min Shift)
Compares arrival-order dispatch (`FIFO`), myopic nearest-severity (`Greedy`), and **HiGHS MILP Assignment + 2-Opt TSP Tour Sequencing**:

| Dispatch Strategy | Incidents Resolved | Critical SLA Met (%) | Total Priority Resolved | Total Distance (km) | Priority / km |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIFO (Arrival Order) | 19 | 3.3% | 112.56 | 91.47 | 1.23 |
| Greedy Nearest-Severity | 21 | 14.3% | 215.13 | 7.83 | 27.48 |
| **MILP Optimal + 2-Opt Routing** | **26** | **17.6%** | **276.07** | **21.57** | **12.80** |

**Key Takeaway:** MILP + 2-Opt resolves **36.8% more incidents** and **+145.3% more risk-weighted priority** than FIFO (`276.07` vs. `112.56`) while cutting total fleet travel distance by **76.4%** (`21.57 km` vs. `91.47 km`), and beats Greedy priority resolved by **+28.3%**.
