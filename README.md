# Urban Infrastructure Multimodal Triage & Routing (Bengaluru Roadways)

An end-to-end municipal AI & Operations Research platform built for **Indian urban road networks (Bengaluru arterial corridors)** that ingests civic hazard reports (street photos + unstructured text + monsoon/arterial context), fuses vision and NLP predictions via a **PyTorch Gated Multimodal CNN+NLP Network with Grad-CAM saliency**, deduplicates redundant reports via **Spatio-Temporal DBSCAN**, and dispatches ward field crews using a **HiGHS MILP + 2-Opt TSP Router**.

## Architecture
1. **Multimodal Gated Fusion + Grad-CAM (`models/multimodal.py`)**:
   - Compares **Text-Only**, **Vision-Only CNN**, and **Attention-Gated Multimodal Fusion** (`CNN + TF-IDF + Monsoon/Time/Arterial Context`) on cluster-grouped unseen incidents (`Macro-F1 1.0000`, `Severity Exact Acc 0.8824` vs. `0.7574` text-only and `0.7647` vision-only).
   - Generates live **Grad-CAM spatial saliency heatmaps** highlighting the exact image pixels driving hazard & severity predictions.
2. **Spatio-Temporal DBSCAN Deduplication (`spatial/dedup.py`)**:
   - Projects coordinates into planar km + scaled time to merge nearby same-hazard reports (`<= 180m`, `<= 48h`), eliminating **`41.68%`** redundant truck rolls (`ARI 0.879`) across Indiranagar, Koramangala, Silk Board, Bellandur ORR, Whitefield, Hebbal, and Jayanagar.
3. **Capacitated Multi-Crew MILP + 2-Opt Routing (`routing/optimizer.py`)**:
   - Uses `scipy.optimize.milp` (HiGHS solver) + 2-opt local tour refinement across 3 Bengaluru zonal depots (`WARD_EAST_01`, `WARD_SOUTH_02`, `WARD_NORTH_03`), outperforming FIFO by **+188.6% total risk-weighted priority resolved** (`313.44` vs. `108.61`) while cutting travel distance by **64.9%**. See [BENCHMARKS.md](BENCHMARKS.md).
4. **Validated on Real Civic Logs & Real Road Photos (`scripts/validate_real_data.py`)**:
   - Benchmarked spatial dedup (`10.5%` duplicate reduction) and MILP routing (**+98.2%** priority vs. FIFO, **+32.1%** vs. Greedy) on **`800` real NYC 311 logs**, plus **`0.8181` ROC-AUC** (`0.7553` accuracy) on **`237` unseen real road photos** (`taroii/pothole-detection`).
5. **Civic Operations Console & FastAPI (`ui/app.py`, `api/main.py`)**:
   - CSS-grid aligned dark-slate operations console with a 3D **PyDeck** Bengaluru corridor map, **Crew Shift Gantt Timeline** (Transit vs. Field Repair), **Corridor Severity Heatmap**, live **Multimodal Intake & Grad-CAM Inspector** (with street photo upload), and REST endpoints (`/triage`, `/dispatch`, `/benchmarks`, `/health`).

## Run Locally
```bash
git clone https://github.com/vedashri756/-urban-triage-router.git
cd -urban-triage-router
pip install -e ".[dev]"
python scripts/run_benchmark.py
pytest -v
uvicorn urban_triage.api.main:app --port 8503
```
Once the local server is running, visit ``http://localhost:8503`` in your browser for the web console (or ``http://localhost:8503/docs`` for the OpenAPI Swagger UI).

### Run with Docker
```bash
docker build -t urban-triage-router .
docker run -p 7860:7860 urban-triage-router
```
