"""
multihazard.py : code partagé (indicateurs multi-aléas, fonction de coût étendue,
budget d'évaluations strict, chargeur d'instances).
"""
import os
import json
import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Poids
# ------------------------------------------------------------------
def default_weights():
    return {
        'distance': 1.0,
        'unvisited': 1000.0,
        'risk': 200.0,
        'hydric': 150.0,
        'co': 200.0,
        'post_fire': 500.0,
        'low_battery': 100.0,
        'workload': 0.0,
        # True : les cibles brûlées sont EXCLUES du problème
        'burned_exempt': True,
        # Pénalité de non-visite pondérée par la priorité : w_U * (1 + kappa * p_i)
        # kappa = 0 -> pénalité uniforme (comportement historique)
        'priority_kappa': 0.0,
        'priority_mix': (0.4, 0.3, 0.3),   # poids (DMRIF, hydrique, CO) dans p_i
    }


def weights_baseline():
    """Sans indicateurs : distance + couverture + batterie seulement."""
    w = default_weights()
    w.update(risk=0.0, hydric=0.0, co=0.0, priority_kappa=0.0)
    return w


def weights_priority(kappa=2.0, mix=(0.4, 0.3, 0.3)):
    """Indicateurs dans la pénalité de non-visite : w_U * (1 + kappa * p_i).
    Les termes de récompense risk/hydric/co sont désactivés (redondants)."""
    w = weights_baseline()
    w.update(priority_kappa=float(kappa), priority_mix=tuple(mix))
    return w


def priority_scores(ind, risks, w):
    a, b, c = w.get('priority_mix', (0.4, 0.3, 0.3))
    p = (a * np.clip(np.asarray(risks, float) / 5.0, 0, 1) + b * ind['hydric'] + c * ind['co']) / (a + b + c)
    return np.clip(p, 0.0, 1.0)


# ------------------------------------------------------------------
# Budget d'évaluations strict
# ------------------------------------------------------------------
class BudgetExhausted(Exception):
    pass


class BudgetMixin:
    """Compteur d'évaluations qui interrompt l'algorithme au-delà de max_evaluations."""
    max_evaluations = None
    _evals = 0
    budget_exhausted = False

    @property
    def evaluation_count(self):
        return self._evals

    @evaluation_count.setter
    def evaluation_count(self, value):
        self._evals = value
        m = self.max_evaluations
        if m is not None and value > m:
            raise BudgetExhausted()

    def _excluded(self, target):
        """Cible brûlée retirée du problème (burned_exempt=True)."""
        if not self.weights.get('burned_exempt', True):
            return False
        return _ind(self)['post_fire'][target - self.num_depots] > 0.5

    def optimize(self):
        try:
            self._run()
        except BudgetExhausted:
            self.budget_exhausted = True


# ------------------------------------------------------------------
# Indicateurs multi-aléas
# ------------------------------------------------------------------
def load_indicators(instance):
    n = instance.num_targets

    def get(name, default):
        v = getattr(instance, name, None)
        return np.asarray(v, dtype=float) if v is not None else np.full(n, default, dtype=float)

    return {
        'hydric': get('hydric_stress', 0.0),
        'co': get('co_concentration', 0.0),
        'post_fire': get('post_fire', 0.0),
        'veg': get('vegetation_flammability', 0.0),
        'slope': get('slope', 0.0),
    }


def _ind(algo):
    ind = getattr(algo, '_ind_cache', None)
    if ind is None:
        ind = load_indicators(algo.instance)
        algo._ind_cache = ind
    return ind


def _ratio(vec, mask):
    tot = vec.sum()
    return float(vec[mask].sum() / tot) if tot > 0 else 1.0


def extended_metrics(self, drones, unvisited):
    """Coût étendu et métriques. Le coût est l'objectif de l'article décalé de 550."""
    ind = _ind(self)
    w = self.weights
    nd, nt = self.num_depots, self.num_targets
    exempt = bool(w.get('burned_exempt', True))

    vis = np.zeros(nt, dtype=bool)
    for d in drones:
        for node in d.path:
            if node >= nd:
                vis[node - nd] = True

    risks = np.asarray(self.risk_scores, dtype=float)
    burned = ind['post_fire'] > 0.5
    nbm = ~burned
    vis_nb = vis & nbm

    def _nb(vec):
        """Couverture pondérée par vec, restreinte aux cibles éligibles (non brûlées)."""
        den = float(vec[nbm].sum())
        return float(vec[vis_nb].sum() / den) if den > 0 else 1.0

    R = _ratio(risks, vis)
    H = _ratio(ind['hydric'], vis)
    C = _ratio(ind['co'], vis)
    n_burned = int(burned.sum())
    S = float((vis & burned).sum() / n_burned) if n_burned > 0 else 0.0

    D = float(sum(d.distance_km for d in drones))
    unv_idx = [u - nd for u in unvisited]
    U_all = len(unv_idx)
    U = sum(1 for i in unv_idx if not burned[i]) if exempt else U_all

    kappa = float(w.get('priority_kappa', 0.0))
    pr = priority_scores(ind, risks, w)
    U_pen = sum(1.0 + kappa * pr[i] for i in unv_idx if not (exempt and burned[i]))

    B = sum(1 for d in drones if d.get_battery_status()['battery_percentage'] < 10)

    n_vis = int(vis.sum())
    if drones and n_vis > 0:
        counts = [len([n for n in d.path if n >= nd]) for d in drones]
        avg = n_vis / len(drones)
        L = float(sum(abs(c - avg) for c in counts))
    else:
        L = 0.0

    comp = {
        'distance_term': w['distance'] * D,
        'unvisited_penalty': w['unvisited'] * U_pen,
        'low_battery_penalty': w['low_battery'] * B,
        'workload_penalty': w.get('workload', 0.0) * L,
        'risk_penalty': w['risk'] * (1.0 - R),
        'hydric_penalty': w.get('hydric', 0.0) * (1.0 - H),
        'co_penalty': w.get('co', 0.0) * (1.0 - C),
        'burned_penalty': w.get('post_fire', 0.0) * S,
    }
    cost = max(1e-6, sum(comp.values()))
    offset = w['risk'] + w.get('hydric', 0.0) + w.get('co', 0.0)

    energy = float(sum(d.energy_consumption_wh for d in drones))
    batt = float(np.mean([d.get_battery_status()['battery_percentage'] for d in drones])) if drones else 0.0

    prio_cov = _nb(pr)
    cov_nb = float(vis_nb.sum() / max(1, nbm.sum()))

    metrics = {
        'total_distance': D,
        'coverage_ratio': n_vis / nt if nt else 0.0,
        'coverage_nonburned': cov_nb,
        'risk_coverage_score': R,
        'hydric_coverage': H,
        'co_coverage': C,
        'burned_visited': S,
        'total_risk_covered': float(risks[vis].sum()),
        'unvisited_targets': U_all,
        'visited_targets': n_vis,
        'total_energy_consumed_wh': energy,
        'avg_battery_remaining': batt,
        'priority_coverage': prio_cov,
        'selection_gain': prio_cov - cov_nb,
        'dmrif_cov_nb': _nb(risks),
        'hydric_cov_nb': _nb(ind['hydric']),
        'co_cov_nb': _nb(ind['co']),
        'cost_components': comp,
        'cost_paper': cost - offset,
        'cost': cost,
    }
    return cost, metrics


# ------------------------------------------------------------------
# Chargeur d'instances
# ------------------------------------------------------------------
class InstanceLoader:
    """Charge instance_{id}.csv/.json. Les indicateurs absents du CSV sont générés
    aléatoirement (graine fixe) et marqués 'synthetic' dans self.indicator_source.
    La provenance déclarée dans le JSON fait foi."""

    def __init__(self, instance_id, base_path="./"):
        self.instance_id = instance_id
        self.csv_path = os.path.join(base_path, f"instance_{instance_id}.csv")
        self.json_path = os.path.join(base_path, f"instance_{instance_id}.json")
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV introuvable : {self.csv_path}")
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(f"JSON introuvable : {self.json_path}")

        self.data = pd.read_csv(self.csv_path)
        with open(self.json_path, "r") as f:
            self.meta = json.load(f)

        m = self.meta
        self.num_depots = m["num_depots"]
        self.num_drones = m["num_drones"]
        self.num_targets = m["num_targets"]
        self.distance_matrix = np.array(m["distance_matrix"])
        self.depots = [(d["lat"], d["lon"]) for d in m["depots"]]
        self.targets = list(zip(self.data["Latitude"], self.data["Longitude"]))
        self.risks = list(self.data["DMRIF_Score"])
        self.risk_scores = np.asarray(self.data["DMRIF_Score"], dtype=float)
        self.max_flight_time = m["max_flight_time"]
        self.cruise_speed = m["cruise_speed"]
        self.processing_time = m["processing_time"]
        self.battery_capacity = m.get("battery_capacity", 20000)
        self.voltage = m.get("voltage", 14.8)
        self.energy_consumption = m.get("energy_consumption",
                                        {"cruising": 120, "hovering": 80, "processing": 40})

        n = self.num_targets
        try:
            seed0 = 42 + int(instance_id)
        except ValueError:
            seed0 = 42
        self.indicator_source = {}
        d = self.data

        if "SWI" in d.columns:
            swi = d["SWI"].values.astype(float)
            lo = m.get("swi_min", swi.min()); hi = m.get("swi_max", swi.max())
            self.hydric_stress = np.clip((hi - swi) / (hi - lo), 0, 1) if hi > lo else np.zeros(n)
            self.indicator_source['hydric'] = 'file'
        else:
            self.hydric_stress = np.random.RandomState(seed0).uniform(0.2, 0.9, n)
            self.indicator_source['hydric'] = 'synthetic'

        if "CO_conc" in d.columns:
            co = d["CO_conc"].values.astype(float)
            ref = m.get("co_ref", co.max())
            self.co_concentration = np.clip(co / ref, 0, 1) if ref > 0 else np.zeros(n)
            self.indicator_source['co'] = 'file'
        else:
            self.co_concentration = np.random.RandomState(seed0 + 100).uniform(0.0, 0.7, n)
            self.indicator_source['co'] = 'synthetic'

        if "PostFire" in d.columns:
            self.post_fire = d["PostFire"].values.astype(int)
            self.indicator_source['post_fire'] = 'file'
        else:
            self.post_fire = (np.random.RandomState(seed0 + 200).rand(n) < 0.1).astype(int)
            self.indicator_source['post_fire'] = 'synthetic'

        if "Flammability" in d.columns:
            self.vegetation_flammability = d["Flammability"].values.astype(float)
            self.indicator_source['veg'] = 'file'
        else:
            self.vegetation_flammability = np.random.RandomState(seed0 + 300).uniform(0.3, 0.9, n)
            self.indicator_source['veg'] = 'synthetic'

        if "Slope" in d.columns:
            self.slope = d["Slope"].values.astype(float)
            self.indicator_source['slope'] = 'file'
        else:
            self.slope = np.random.RandomState(seed0 + 400).uniform(0.0, 0.4, n)
            self.indicator_source['slope'] = 'synthetic'

        # Provenance déclarée dans le JSON (écrit par le générateur) : elle fait foi
        declared = m.get("indicators_source")
        if declared:
            mapping = {"SWI": "hydric", "CO_conc": "co", "PostFire": "post_fire",
                       "Flammability": "veg", "Slope": "slope"}
            for col, key in mapping.items():
                if col in declared and self.indicator_source.get(key) == 'file':
                    self.indicator_source[key] = declared[col]

    def summary(self):
        print(f"Instance {self.instance_id}: {self.num_depots} dépôts, "
              f"{self.num_drones} drones, {self.num_targets} cibles")
        print(f"  Indicateurs : {self.indicator_source}")
        print(f"  Zones brûlées : {int(np.sum(self.post_fire))}")