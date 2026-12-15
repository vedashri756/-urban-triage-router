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


## 4. Real-World Validation (NYC 311 Open Data & Real Road Photographs)
To verify real-world generalization outside Bengaluru synthetic benchmarks (`scripts/validate_real_data.py`):

### A. Real Citizen 311 Logs (`NYC 311 Open Data API`)
Fetched **`800` live citizen reports** across 4 municipal categories (`Street Condition`, `Water System`, `Street Light Condition`, `Damaged Tree`; `200` per class):
- **4-Class Civic Text Triage (held-out 25% split):** `0.9900` Accuracy (reflecting standardized NYC 311 descriptor/location tags).
- **Spatio-Temporal DBSCAN Deduplication (`250m`, `72h`):** `800` real reports → `716` canonical incidents (**`10.5%`** real duplicate cluster compression).
- **Multi-Crew Dispatch across 3 NYC Depots (`420`-min shift):**

| Dispatch Strategy | Resolved | Total Priority Resolved | Total Distance (km) |
| --- | ---: | ---: | ---: |
| FIFO (Arrival Order) | 17 | 80.37 | 242.80 |
| Greedy Nearest-Severity | 22 | 120.63 | 12.49 |
| **MILP Optimal + 2-Opt Routing** | **22** | **159.31** | **92.82** |

MILP + 2-Opt achieved **+98.2% higher priority resolved** than FIFO (`-61.8%` distance) and **+32.1% higher priority** than Greedy on real city coordinates.

### B. Real Road Pothole Imagery (`taroii/pothole-detection`)
Trained our `VisionOnlyNet` 3-block PyTorch CNN from scratch on `200` real road photographs and evaluated on **`237` unseen real photographs** (`valid + test` splits):
- **Real-Photo Accuracy:** `0.7553` | **Macro-F1:** `0.7537` | **ROC-AUC:** `0.8181`
