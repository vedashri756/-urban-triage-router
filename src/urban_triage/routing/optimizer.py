"""Capacitated multi-crew dispatch optimization via HiGHS MILP + 2-opt TSP sequencing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from urban_triage.config import CREW_DEPOTS
from urban_triage.data.schema import CrewRoute, CrewStop
from urban_triage.spatial.dedup import haversine_km

URBAN_SPEED_KM_PER_MIN = 28.0 / 60.0  # ~28 km/h average municipal truck speed
SLA_CRITICAL_MAX_ETA_MINS = 240.0


def _route_distance_km(depot: tuple[float, float], coords: list[tuple[float, float]]) -> float:
    if not coords:
        return 0.0
    total = haversine_km(depot[0], depot[1], coords[0][0], coords[0][1])
    for i in range(len(coords) - 1):
        total += haversine_km(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1])
    return total


def _two_opt_sequence(
    depot: tuple[float, float],
    items: list[dict],
) -> list[dict]:
    """Order stops via nearest-neighbor from depot followed by 2-opt distance minimization."""
    if len(items) <= 2:
        return list(items)

    # Nearest-neighbor initial tour
    remaining = list(items)
    ordered: list[dict] = []
    cur = depot
    while remaining:
        best_i = min(
            range(len(remaining)),
            key=lambda idx: haversine_km(cur[0], cur[1], remaining[idx]["lat"], remaining[idx]["lon"]),
        )
        chosen = remaining.pop(best_i)
        ordered.append(chosen)
        cur = (chosen["lat"], chosen["lon"])

    # 2-opt swap refinement (keeping depot fixed as start)
    improved = True
    while improved:
        improved = False
        best_dist = _route_distance_km(depot, [(x["lat"], x["lon"]) for x in ordered])
        for i in range(len(ordered) - 1):
            for j in range(i + 2, len(ordered) + 1):
                candidate = ordered[:i] + ordered[i:j][::-1] + ordered[j:]
                cand_dist = _route_distance_km(depot, [(x["lat"], x["lon"]) for x in candidate])
                if cand_dist + 1e-6 < best_dist:
                    ordered = candidate
                    best_dist = cand_dist
                    improved = True
                    break
            if improved:
                break
    return ordered


def _build_crew_route(
    crew: dict,
    assigned_items: list[dict],
    shift_minutes: int,
    sequence_opt: bool = True,
) -> CrewRoute:
    """Construct timed CrewRoute, enforcing strict shift_minutes capacity."""
    depot = (crew["lat"], crew["lon"])
    seq = _two_opt_sequence(depot, assigned_items) if sequence_opt else list(assigned_items)

    stops: list[CrewStop] = []
    cur = depot
    elapsed = 0.0
    total_km = 0.0
    total_prio = 0.0

    for item in seq:
        leg_km = haversine_km(cur[0], cur[1], item["lat"], item["lon"])
        travel_mins = leg_km / URBAN_SPEED_KM_PER_MIN
        eta = elapsed + travel_mins
        finish_time = eta + float(item["repair_minutes"])
        if finish_time > shift_minutes:
            continue

        sla_met = (item["severity_level"] < 3) or (eta <= SLA_CRITICAL_MAX_ETA_MINS)
        stops.append(
            CrewStop(
                incident_id=item["incident_id"],
                hazard_type=item["hazard_type"],
                severity_level=int(item["severity_level"]),
                priority_score=float(item["priority_score"]),
                lat=float(item["lat"]),
                lon=float(item["lon"]),
                repair_minutes=int(item["repair_minutes"]),
                eta_minutes=round(eta, 1),
                sla_met=bool(sla_met),
            )
        )
        total_km += leg_km
        elapsed = finish_time
        total_prio += float(item["priority_score"])
        cur = (item["lat"], item["lon"])

    return CrewRoute(
        crew_id=crew["crew_id"],
        crew_name=crew["name"],
        color=crew["color"],
        stops=stops,
        total_distance_km=round(total_km, 2),
        total_minutes_used=int(round(elapsed)),
        total_priority_resolved=round(total_prio, 2),
    )


def _evaluate_routes(strategy_name: str, routes: list[CrewRoute], incidents_df: pd.DataFrame) -> dict[str, Any]:
    resolved_ids = {s.incident_id for r in routes for s in r.stops}
    critical_all = incidents_df[incidents_df["severity_level"] == 3]
    n_crit = max(len(critical_all), 1)
    crit_sla_hits = sum(1 for r in routes for s in r.stops if s.severity_level == 3 and s.sla_met)

    total_km = sum(r.total_distance_km for r in routes)
    total_prio = sum(r.total_priority_resolved for r in routes)
    return {
        "strategy": strategy_name,
        "incidents_resolved": len(resolved_ids),
        "critical_sla_pct": round((crit_sla_hits / n_crit) * 100.0, 1),
        "total_priority_resolved": round(total_prio, 2),
        "total_distance_km": round(total_km, 2),
        "priority_per_km": round(total_prio / max(total_km, 0.5), 2),
    }


def _solve_fifo_routes(
    incidents_df: pd.DataFrame, shift_minutes: int, depots: list[dict] = CREW_DEPOTS
) -> list[CrewRoute]:
    """Baseline 1: Round-robin oldest/unprioritized arrival order."""
    ordered = incidents_df.sort_values("age_hours", ascending=False).to_dict(orient="records")
    buckets: list[list[dict]] = [[] for _ in depots]
    for idx, item in enumerate(ordered):
        buckets[idx % len(depots)].append(item)
    return [
        _build_crew_route(crew, buckets[k], shift_minutes, sequence_opt=False)
        for k, crew in enumerate(depots)
    ]


def _solve_greedy_routes(
    incidents_df: pd.DataFrame, shift_minutes: int, depots: list[dict] = CREW_DEPOTS
) -> list[CrewRoute]:
    """Baseline 2: Greedy nearest-severity dispatch without global MILP balancing."""
    remaining = incidents_df.to_dict(orient="records")
    buckets: list[list[dict]] = [[] for _ in depots]
    cur_pos = [(c["lat"], c["lon"]) for c in depots]
    used_mins = [0.0 for _ in depots]

    while remaining:
        made_progress = False
        for k in range(len(depots)):
            best_idx = None
            best_score = -1.0
            for idx, item in enumerate(remaining):
                dist = haversine_km(cur_pos[k][0], cur_pos[k][1], item["lat"], item["lon"])
                cost_mins = (dist / URBAN_SPEED_KM_PER_MIN) + float(item["repair_minutes"])
                if used_mins[k] + cost_mins <= shift_minutes:
                    score = float(item["priority_score"]) / (dist + 0.6)
                    if score > best_score:
                        best_score = score
                        best_idx = idx
            if best_idx is not None:
                chosen = remaining.pop(best_idx)
                dist = haversine_km(cur_pos[k][0], cur_pos[k][1], chosen["lat"], chosen["lon"])
                used_mins[k] += (dist / URBAN_SPEED_KM_PER_MIN) + float(chosen["repair_minutes"])
                cur_pos[k] = (chosen["lat"], chosen["lon"])
                buckets[k].append(chosen)
                made_progress = True
        if not made_progress:
            break

    return [
        _build_crew_route(crew, buckets[k], shift_minutes, sequence_opt=False)
        for k, crew in enumerate(depots)
    ]


def _solve_milp_routes(
    incidents_df: pd.DataFrame, shift_minutes: int, depots: list[dict] = CREW_DEPOTS
) -> list[CrewRoute]:
    """Optimal MILP assignment (HiGHS) + 2-opt TSP tour sequencing per crew."""
    df_pool = incidents_df.copy()
    df_pool["_efficiency"] = df_pool["priority_score"] / np.maximum(df_pool["repair_minutes"], 1.0)
    top_prio = df_pool.sort_values("priority_score", ascending=False).head(45)
    top_eff = df_pool.sort_values("_efficiency", ascending=False).head(45)
    pool = (
        pd.concat([top_prio, top_eff])
        .drop_duplicates(subset=["incident_id"])
        .head(80)
        .drop(columns=["_efficiency"])
        .to_dict(orient="records")
    )
    n_inc = len(pool)
    n_crews = len(depots)
    if n_inc == 0:
        return [_build_crew_route(c, [], shift_minutes) for c in depots]

    # Binary decision variables x_{k, i} flattened as index k * n_inc + i
    n_vars = n_crews * n_inc
    c_obj = np.zeros(n_vars, dtype=float)
    durations = np.zeros((n_crews, n_inc), dtype=float)

    for k, crew in enumerate(depots):
        for i, item in enumerate(pool):
            d_km = haversine_km(crew["lat"], crew["lon"], item["lat"], item["lon"])
            # Negative objective because scipy.optimize.milp minimizes c^T x
            c_obj[k * n_inc + i] = -(float(item["priority_score"]) - 0.14 * d_km)
            # Estimated effective shift slot including avg inter-stop hop (~1.6 km)
            est_travel = (0.45 * d_km + 1.6) / URBAN_SPEED_KM_PER_MIN
            durations[k, i] = float(item["repair_minutes"]) + est_travel

    # Constraints:
    # 1) Each incident assigned to at most 1 crew (n_inc rows)
    # 2) Each crew's assigned work fits within shift_minutes (n_crews rows)
    A = np.zeros((n_inc + n_crews, n_vars), dtype=float)
    ub = np.zeros(n_inc + n_crews, dtype=float)
    lb = np.full(n_inc + n_crews, -np.inf, dtype=float)

    for i in range(n_inc):
        for k in range(n_crews):
            A[i, k * n_inc + i] = 1.0
        ub[i] = 1.0

    for k in range(n_crews):
        row_idx = n_inc + k
        for i in range(n_inc):
            A[row_idx, k * n_inc + i] = durations[k, i]
        ub[row_idx] = float(shift_minutes)

    res = milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, lb=lb, ub=ub),
    )

    buckets: list[list[dict]] = [[] for _ in range(n_crews)]
    if res.success and res.x is not None:
        sol = np.rint(res.x).astype(int)
        for k in range(n_crews):
            for i in range(n_inc):
                if sol[k * n_inc + i] == 1:
                    buckets[k].append(pool[i])
    else:
        return _solve_greedy_routes(incidents_df, shift_minutes, depots=depots)

    return [
        _build_crew_route(crew, buckets[k], shift_minutes, sequence_opt=True)
        for k, crew in enumerate(depots)
    ]


def optimize_dispatch(
    incidents_df: pd.DataFrame,
    shift_minutes: int = 420,
    depots: list[dict] = CREW_DEPOTS,
) -> tuple[list[CrewRoute], list[dict[str, Any]]]:
    """Run MILP + 2-opt dispatch and benchmark against FIFO and Greedy baselines."""
    fifo_routes = _solve_fifo_routes(incidents_df, shift_minutes, depots=depots)
    greedy_routes = _solve_greedy_routes(incidents_df, shift_minutes, depots=depots)
    milp_routes = _solve_milp_routes(incidents_df, shift_minutes, depots=depots)

    comparison = [
        _evaluate_routes("FIFO (Arrival Order)", fifo_routes, incidents_df),
        _evaluate_routes("Greedy Nearest-Severity", greedy_routes, incidents_df),
        _evaluate_routes("MILP Optimal + 2-Opt Routing", milp_routes, incidents_df),
    ]
    return milp_routes, comparison
