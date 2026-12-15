# Urban Infrastructure Multimodal Triage & Dispatch — Benchmarks

## 1. Multimodal Ablation Study (Cluster-Grouped Unseen Bengaluru Incidents)
Evaluated across `607` civic reports (`380` canonical incidents across 7 Bengaluru road corridors) using a strict `GroupShuffleSplit` on `true_cluster_id` so duplicate reports never leak between training and test sets.

| Modality | Hazard Accuracy | Hazard Macro-F1 | Severity MAE | Severity Exact Acc |
| --- | ---: | ---: | ---: | ---: |
| Text-Only (`TF-IDF + LogisticRegression/Ridge`) | 0.8235 | 0.8166 | 0.2820 | 0.7574 |
| Vision-Only (`PyTorch 3-Block CNN`) | 1.0000 | 1.0000 | 0.3352 | 0.7647 |
| **Multimodal Gated Fusion (`CNN + NLP + Context`)** | **1.0000** | **1.0000** | **0.1988** | **0.8824** |

**Key Takeaway:** Ambiguous civic text limits text-only classification (`0.8166` Macro-F1), while vision-only misses monsoon/arterial severity cues (`0.7647` Severity Exact Acc). Attention-gated multimodal fusion outperforms **both** unimodal baselines (`0.1988` Severity MAE, `0.8824` Exact Acc).

## 2. Spatio-Temporal DBSCAN Deduplication
Clustering within `180m` spatial radius and `48h` temporal window per predicted hazard class:
- **Raw Civic Reports:** `607`
- **Deduplicated Canonical Incidents:** `354`
- **Redundant Field Rolls Eliminated:** **`41.68%`**
- **Adjusted Rand Index (vs. True Incident Clusters):** `0.879`

## 3. Multi-Crew Capacitated Dispatch Optimization (`3` Ward Depots × `420`-min Shift)
Compares arrival-order dispatch (`FIFO`), myopic nearest-severity (`Greedy`), and **HiGHS MILP Assignment + 2-Opt TSP Tour Sequencing** across Indiranagar, Silk Board, and Hebbal depots:

| Dispatch Strategy | Incidents Resolved | Critical SLA Met (%) | Total Priority Resolved | Total Distance (km) | Priority / km |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIFO (Arrival Order) | 16 | 3.2% | 108.61 | 125.35 | 0.87 |
| Greedy Nearest-Severity | 22 | 12.8% | 239.83 | 10.47 | 22.91 |
| **MILP Optimal + 2-Opt Routing** | **26** | **18.1%** | **313.44** | **43.98** | **7.13** |

**Key Takeaway:** MILP + 2-Opt resolves **62.5% more incidents** and **+188.6% more risk-weighted priority** than FIFO (`313.44` vs. `108.61`) while cutting total fleet travel distance by **64.9%** (`43.98 km` vs. `125.35 km`), and beats Greedy priority resolved by **+30.7%**.
