"""
hybrids.py : wrappers ACO/PSO/BCO + hybrides H1, H2, H3 avec BUDGET D'ÉVALUATIONS STRICT.

Corrections par rapport au notebook :
  * budget = nombre réel d'évaluations (arrêt par BudgetExhausted), identique pour toutes les méthodes ;
  * solutions de démarrage normalisées (toutes les cibles présentes, sans doublon) -> supprime la
    cause des "list index out of range" (solution ACO partielle injectée dans PSO) ;
  * mémoire élitiste : une phase ne peut pas dégrader le meilleur résultat des phases précédentes ;
  * coût/métriques finaux recalculés sur la solution retournée (plus de metrics=None pour H3) ;
  * répartition des budgets conforme à l'article (H1 50/30/20, H2 40/30/30, H3 40/40/20).
"""
import time
from multihazard import default_weights
from Res_ACO import ACO_VRP_UAV_MultiDepot
from Res_PSO import PSO_VRP_UAV_MultiDepot
from Res_BCO import BCO_VRP_UAV_MultiDepot

DEFAULT_PARAMS = {
    'aco': dict(num_ants=40, alpha=1.0, beta=2.0, rho=0.1, q0=0.7, tau0=0.1,
                elitist_ants=5, max_trials=10),
    'pso': dict(num_particles=40, inertia_weight=0.729, cognitive_coeff=1.49445,
                social_coeff=1.49445, velocity_clamp=4.0, mutation_rate=0.1),
    'bco': dict(num_employed_bees=40, num_onlooker_bees=60, max_trials=10, patch_size=0.15),
}

DEFAULT_SPLITS = {
    'h1': [('bco', 0.50), ('pso', 0.30), ('aco', 0.20)],
    'h2': [('bco', 0.40), ('pso', 0.30), ('aco', 0.30)],   # indépendants, meilleur retenu
    'h3': [('aco', 0.40), ('bco', 0.40), ('pso', 0.20)],
}


# ------------------------------------------------------------------ outils
def normalize_solution(sol, instance):
    """Liste (drone, cible) complète : toutes les cibles une fois, sans doublon."""
    nd, nt, nu = instance.num_depots, instance.num_targets, instance.num_drones
    seen, out = set(), []
    for d, t in sol or []:
        t = int(t)
        if t in seen or not (nd <= t < nd + nt):
            continue
        seen.add(t)
        out.append((int(d) % nu, t))
    missing = [t for t in range(nd, nd + nt) if t not in seen]
    for i, t in enumerate(missing):
        out.append((i % nu, t))
    return out


def _build(name, instance, weights, params, max_evals, max_iters=None):
    p = dict(DEFAULT_PARAMS[name]); p.update(params.get(name, {}))
    if max_iters is not None:      # mode itérations : pas de plafond d'évaluations (comme Res_*.py)
        common = dict(max_iterations=max(1, max_iters), verbose=False, max_evaluations=None,
                      weights=weights)
    else:
        common = dict(max_iterations=max(1, max_evals), verbose=False, max_evaluations=max_evals,
                      weights=weights)
    if name == 'aco':
        algo = ACO_VRP_UAV_MultiDepot(instance, **p, **common)
    elif name == 'pso':
        algo = PSO_VRP_UAV_MultiDepot(instance, **p, **common)
    else:
        algo = BCO_VRP_UAV_MultiDepot(instance, **p, **common)
    algo.weights = dict(weights)
    return algo


def _seed(name, algo, instance, warm):
    nd = instance.num_depots
    if name == 'aco':
        cost, _, _, m = algo._calculate_solution_cost(warm)
        algo.best_cost, algo.best_solution, algo.best_metrics = cost, list(warm), m
        for d, t in warm:
            algo.pheromone[d, t - nd] += 1.0          # reste sous le plafond (10)
    elif name == 'pso':
        cost, _, _, m = algo._calculate_solution_cost(warm)
        p0 = algo.particles[0]
        p0['position'], p0['cost'], p0['metrics'] = list(warm), cost, m
        p0['pbest_position'], p0['pbest_cost'] = list(warm), cost
    else:
        algo.employed_bees[0]['solution'] = list(warm)   # coût recalculé au début de optimize()


def _extract(name, algo, instance):
    nd = instance.num_depots
    if name == 'aco':
        sol = list(algo.best_solution or [])
    elif name == 'pso':
        sol = list(algo.gbest_position or [])
    else:
        sol = []
        if algo.best_solution:
            drones, unvisited, _ = algo.best_solution
            for dr in drones:
                sol += [(dr.id, n) for n in dr.path if n >= nd]
            sol += [(i % instance.num_drones, u) for i, u in enumerate(unvisited)]
    return normalize_solution(sol, instance)


_EVALUATORS = {}
def _evaluator(instance, weights):
    key = (id(instance), tuple(sorted(weights.items())))
    if key not in _EVALUATORS:
        _EVALUATORS.clear()
        ev = ACO_VRP_UAV_MultiDepot(instance, num_ants=1, max_iterations=1, weights=weights)
        _EVALUATORS[key] = ev
    return _EVALUATORS[key]


def evaluate(instance, weights, solution):
    """Évaluation déterministe d'une solution (hors budget)."""
    ev = _evaluator(instance, weights)
    cost, _, _, metrics = ev._calculate_solution_cost(solution)
    return cost, metrics


def run_phase(name, instance, weights, params, budget, warm=None, iters=None):
    algo = _build(name, instance, weights, params, budget, max_iters=iters)
    if warm is not None:
        _seed(name, algo, instance, warm)
    t0 = time.time()
    algo.optimize()
    runtime = time.time() - t0
    sol = _extract(name, algo, instance)
    cost, metrics = evaluate(instance, weights, sol)     # vérité terrain
    return {'name': name, 'solution': sol, 'cost': cost, 'metrics': metrics,
            'evals': algo.evaluation_count if iters is not None else min(algo.evaluation_count, budget),
            'runtime': runtime}


# ------------------------------------------------------------------ méthodes
def run_method(method, instance, weights, budget=50000, params=None, splits=None, iterations=None):
    """iterations=None : budget d'évaluations strict. iterations=N : N itérations au total
    (réparties entre phases selon les fractions), sans plafond d'évaluations."""
    params = params or {}
    total = iterations if iterations is not None else budget
    def alloc(sp, i):
        return int(total * sp[i][1]) if i < len(sp) - 1 else total - evals_budget(sp, total, i)
    def kw(b):
        return dict(budget=b, iters=b) if iterations is not None else dict(budget=b)
    t0 = time.time()

    if method in ('aco', 'pso', 'bco'):
        r = run_phase(method, instance, weights, params, **kw(total))
        evals, best = r['evals'], r
        phases = [(method, r['cost'], r['evals'])]

    elif method == 'h2':                                   # indépendants, meilleur retenu
        sp = (splits or DEFAULT_SPLITS)['h2']
        results, evals = [], 0
        for i, (name, frac) in enumerate(sp):
            b = alloc(sp, i)
            r = run_phase(name, instance, weights, params, **kw(b))
            results.append(r); evals += r['evals']
        best = min(results, key=lambda r: r['cost'])
        phases = [(r['name'], r['cost'], r['evals']) for r in results]

    elif method in ('h1', 'h3'):                           # chaînes avec mémoire élitiste
        sp = (splits or DEFAULT_SPLITS)[method]
        best, warm, evals, phases = None, None, 0, []
        for i, (name, frac) in enumerate(sp):
            b = alloc(sp, i)
            r = run_phase(name, instance, weights, params, warm=warm, **kw(b))
            evals += r['evals']
            phases.append((name, r['cost'], r['evals']))
            if best is None or r['cost'] < best['cost']:
                best = r
            warm = best['solution']                          # on transmet toujours le meilleur
    else:
        raise ValueError(method)

    return {
        'solution': best['solution'], 'cost': best['cost'], 'metrics': best['metrics'],
        'evals': evals, 'runtime': time.time() - t0, 'phases': phases,
        'winner': best['name'],
    }


def evals_budget(splits, budget, i):
    return sum(int(budget * f) for _, f in splits[:i])