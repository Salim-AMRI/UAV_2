import numpy as np
from multihazard import (extended_metrics, default_weights, BudgetMixin,
                         BudgetExhausted, load_indicators)
import pandas as pd
import json
import random
import os
import time
import warnings
from typing import List, Dict, Tuple, Optional

warnings.filterwarnings('ignore')


# ============================================================
# 📘 CLASSE DE CHARGEMENT D'INSTANCE
# ============================================================

class InstanceLoader:
    """Charge les données (CSV + JSON) d'une instance générée."""

    def __init__(self, instance_id):
        base_path = "./"
        self.csv_path = f"{base_path}instance_{instance_id}.csv"
        self.json_path = f"{base_path}instance_{instance_id}.json"

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"❌ CSV file not found at {self.csv_path}")
        if not os.path.exists(self.json_path):
            raise FileNotFoundError(f"❌ JSON file not found at {self.json_path}")

        self.data = pd.read_csv(self.csv_path)
        with open(self.json_path, "r") as f:
            self.meta = json.load(f)

        self.num_depots = self.meta["num_depots"]
        self.num_drones = self.meta["num_drones"]
        self.num_targets = self.meta["num_targets"]
        self.distance_matrix = np.array(self.meta["distance_matrix"])
        self.depots = [(d["lat"], d["lon"]) for d in self.meta["depots"]]
        self.targets = list(zip(self.data["Latitude"], self.data["Longitude"]))
        self.risks = list(self.data["DMRIF_Score"])
        self.max_flight_time = self.meta["max_flight_time"]
        self.cruise_speed = self.meta["cruise_speed"]
        self.processing_time = self.meta["processing_time"]
        self.battery_capacity = self.meta.get("battery_capacity", 20000)
        self.voltage = self.meta.get("voltage", 14.8)
        self.energy_consumption = self.meta.get("energy_consumption", {
            "cruising": 120, "hovering": 80, "processing": 40
        })

    def summary(self):
        print(f"📂 Instance {self.csv_path.split('_')[-1].split('.')[0]}: {self.num_depots} dépôts, "
              f"{self.num_drones} drones, {self.num_targets} cibles")


# ============================================================
# 🔋 CLASSE DRONE
# ============================================================

class Drone:
    """Drone avec gestion multi-dépôt réaliste."""

    def __init__(self, drone_id, instance):
        self.id = drone_id
        self.instance = instance
        self.speed = instance.cruise_speed
        self.processing_time = instance.processing_time

        self.battery_capacity_mah = instance.battery_capacity
        self.voltage = instance.voltage
        self.battery_capacity_wh = (self.battery_capacity_mah * self.voltage) / 1000
        self.remaining_energy_wh = self.battery_capacity_wh

        self.power_cruising = instance.energy_consumption["cruising"]
        self.power_hovering = instance.energy_consumption["hovering"]
        self.power_processing = instance.energy_consumption["processing"]

        self.start_depot = None
        self.end_depot = None
        self.path = []
        self.flight_time = 0
        self.distance_km = 0
        self.covered_risks = []
        self.energy_consumption_wh = 0
        self.operational_status = "READY"

    def calculate_energy_consumption(self, distance_km, hover_time_min=0, processing_time_min=0):
        cruise_time_h = distance_km / self.speed
        cruise_energy = cruise_time_h * self.power_cruising
        hover_energy = (hover_time_min / 60) * self.power_hovering
        processing_energy = (processing_time_min / 60) * self.power_processing
        return cruise_energy + hover_energy + processing_energy

    def can_reach_with_return_to_any_depot(self, current_pos, target_pos, available_depots, processing_needed=True):
        distance_to_target = self.instance.distance_matrix[current_pos][target_pos]

        min_return_distance = float('inf')
        best_return_depot = available_depots[0] if available_depots else 0
        for depot in available_depots:
            return_distance = self.instance.distance_matrix[target_pos][depot]
            if return_distance < min_return_distance:
                min_return_distance = return_distance
                best_return_depot = depot

        processing_time = self.processing_time if processing_needed else 0
        energy_to_target = self.calculate_energy_consumption(
            distance_to_target,
            hover_time_min=1,
            processing_time_min=processing_time
        )
        energy_return = self.calculate_energy_consumption(min_return_distance)
        total_energy_required = energy_to_target + energy_return
        energy_with_margin = total_energy_required * 1.15

        return (self.remaining_energy_wh >= energy_with_margin,
                total_energy_required,
                best_return_depot)

    def update_operational_status(self):
        battery_pct = self.get_battery_status()['battery_percentage']
        if battery_pct >= 30:
            self.operational_status = "READY"
        elif battery_pct >= 15:
            self.operational_status = "LOW_BATTERY"
        elif battery_pct >= 5:
            self.operational_status = "CRITICAL"
        else:
            self.operational_status = "EMERGENCY"

    def add_mission_leg(self, from_node, to_node, distance_km, risk_score=None, is_processing=True):
        processing_time = self.processing_time if is_processing else 0
        hover_time = 1 if is_processing else 0
        energy_consumed = self.calculate_energy_consumption(
            distance_km,
            hover_time_min=hover_time,
            processing_time_min=processing_time
        )

        if energy_consumed > self.remaining_energy_wh:
            raise ValueError(f"Drone {self.id}: énergie insuffisante!")

        self.remaining_energy_wh -= energy_consumed
        self.energy_consumption_wh += energy_consumed

        leg_time = (distance_km / self.speed) * 60 + processing_time
        self.flight_time += leg_time
        self.distance_km += distance_km
        self.path.append(to_node)

        if risk_score is not None:
            self.covered_risks.append(risk_score)

        self.update_operational_status()

        return {
            'energy_consumed': energy_consumed,
            'time_elapsed': leg_time,
            'battery_remaining_pct': self.get_battery_status()['battery_percentage']
        }

    def get_battery_status(self):
        battery_percentage = (self.remaining_energy_wh / self.battery_capacity_wh) * 100
        avg_energy_per_km = self.power_cruising / self.speed
        remaining_range = 0
        if avg_energy_per_km > 0:
            remaining_range = (self.remaining_energy_wh / avg_energy_per_km) * 0.85

        return {
            'remaining_energy_wh': self.remaining_energy_wh,
            'battery_percentage': battery_percentage,
            'total_consumption_wh': self.energy_consumption_wh,
            'remaining_range_km': remaining_range,
            'operational_status': self.operational_status
        }

    def get_metrics(self):
        battery_status = self.get_battery_status()
        return {
            'drone_id': self.id,
            'start_depot': self.start_depot,
            'end_depot': self.end_depot,
            'tour_length_km': self.distance_km,
            'flight_time_min': self.flight_time,
            'num_targets_visited': len([n for n in self.path if n >= self.instance.num_depots]),
            'total_risk_covered': sum(self.covered_risks),
            'battery_remaining_pct': battery_status['battery_percentage'],
            'energy_consumed_wh': self.energy_consumption_wh,
            'operational_status': self.operational_status,
            'remaining_range_km': battery_status['remaining_range_km'],
            'path': self.path.copy()
        }


# ============================================================
# 🐜 PARAMÈTRES ACO
# ============================================================

ACO_PARAMS = {
    'num_ants': 40,
    'max_iterations': 1250,
    'alpha': 1.0,
    'beta': 2.0,
    'rho': 0.1,
    'q0': 0.7,
    'tau0': 0.1,
    'elitist_ants': 5,
    'max_trials': 10
}


# ============================================================
# 🐜 ALGORITHME ACO MULTI-DEPOT UAV
# ============================================================

class Ant:
    """Représente une fourmi dans l'algorithme ACO."""

    def __init__(self, ant_id, instance):
        self.id = ant_id
        self.instance = instance
        self.solution = []
        self.visited_targets = set()
        self.current_drone_tours = {}
        self.drones = []
        self.cost = float('inf')
        self.fitness = 0.0

    def reset(self):
        self.solution = []
        self.visited_targets = set()
        self.current_drone_tours = {i: [] for i in range(self.instance.num_drones)}
        self.drones = [Drone(i, self.instance) for i in range(self.instance.num_drones)]

    def get_available_targets(self):
        all_targets = set(range(self.instance.num_depots,
                                self.instance.num_depots + self.instance.num_targets))
        return list(all_targets - self.visited_targets)


class ACO_VRP_UAV_MultiDepot(BudgetMixin):
    """Implémentation ACO pour le problème UAV multi-dépôt."""

    def __init__(self, instance, num_ants=40, max_iterations=1250,
                 alpha=1.0, beta=2.0, rho=0.1, q0=0.7, tau0=0.1,
                 elitist_ants=5, max_trials=10, verbose=False, max_evaluations=None, weights=None):

        self.max_evaluations = max_evaluations
        self.instance = instance
        self.num_ants = num_ants
        self.max_iterations = max_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q0 = q0
        self.tau0 = tau0
        self.elitist_ants = elitist_ants
        self.max_trials = max_trials
        self.verbose = verbose

        self.num_targets = instance.num_targets
        self.num_depots = instance.num_depots
        self.num_drones = instance.num_drones
        self.dist_matrix = instance.distance_matrix
        self.risk_scores = instance.risks
        self.available_depots = list(range(self.num_depots))

        self.weights = default_weights() if weights is None else dict(weights)

        self.ants = [Ant(i, instance) for i in range(num_ants)]
        self.pheromone = np.ones((self.num_drones, self.num_targets)) * tau0
        self.heuristic = self._initialize_heuristic()

        self.best_ant = None
        self.best_cost = float('inf')
        self.best_solution = None
        self.best_metrics = None
        self.evaluation_count = 0
        self.no_improvement_count = 0

    def _initialize_heuristic(self):
        """Heuristique statique étendue :
           eta_j = (1 + r_j/r_max + h_j + co_j + v_j) / (d_moy_depots(j) * (1 + p_j)) * (1 - 0.99*s_j)
           (cibles déjà brûlées quasi exclues ; le '+1' garde les cibles peu risquées atteignables)."""
        ind = load_indicators(self.instance)
        rmax = max(self.risk_scores) if max(self.risk_scores) > 0 else 1.0
        heuristic = np.zeros((self.num_drones, self.num_targets))
        for target_idx in range(self.num_targets):
            target_node = target_idx + self.num_depots
            avg_distance = np.mean([self.dist_matrix[target_node][dep] for dep in self.available_depots])
            attract = (1.0 + self.risk_scores[target_idx] / rmax + ind['hydric'][target_idx]
                       + ind['co'][target_idx] + ind['veg'][target_idx])
            val = attract / (max(avg_distance, 1e-3) * (1.0 + ind['slope'][target_idx]))
            val *= (1.0 - 0.99 * float(ind['post_fire'][target_idx] > 0.5))
            heuristic[:, target_idx] = val
        return heuristic

    def _calculate_solution_metrics(self, drones, unvisited):
        return extended_metrics(self, drones, unvisited)

    def _assign_depots_to_drones(self, drones):
        # Affectation déterministe (round-robin). L'ancienne version tirait un dépôt
        # au hasard dès que drones > dépôts, rendant le coût d'une même solution bruité.
        return {drone.id: drone.id % self.num_depots for drone in drones}

    def _solution_to_drone_routes(self, solution):
        drone_targets = {i: [] for i in range(self.num_drones)}
        for drone_id, target in solution:
            drone_targets[drone_id].append(target)

        drones = [Drone(i, self.instance) for i in range(self.num_drones)]
        unvisited = set(range(self.num_depots, self.num_depots + self.num_targets))

        depot_assignments = self._assign_depots_to_drones(drones)

        for drone in drones:
            drone.start_depot = depot_assignments[drone.id]
            current_pos = drone.start_depot
            drone.path = [current_pos]

            assigned_targets = drone_targets[drone.id]

            for target in assigned_targets:
                if target not in unvisited or self._excluded(target):
                    continue
                distance = self.dist_matrix[current_pos][target]
                risk = self.risk_scores[target - self.num_depots]

                can_reach, _, return_depot = drone.can_reach_with_return_to_any_depot(
                    current_pos, target, self.available_depots
                )

                if can_reach and drone.remaining_energy_wh > drone.battery_capacity_wh * 0.1:
                    try:
                        drone.add_mission_leg(current_pos, target, distance, risk, is_processing=True)
                        unvisited.remove(target)
                        current_pos = target
                        drone.end_depot = return_depot
                    except ValueError:
                        break
                else:
                    break

            if current_pos != drone.end_depot and drone.end_depot is not None:
                return_distance = self.dist_matrix[current_pos][drone.end_depot]
                try:
                    drone.add_mission_leg(current_pos, drone.end_depot, return_distance, is_processing=False)
                except ValueError:
                    drone.operational_status = "EMERGENCY_LANDING"

        return drones, list(unvisited)

    def _construct_solution(self, ant):
        ant.reset()
        available_targets = [tt for tt in range(self.num_depots, self.num_depots + self.num_targets) if not self._excluded(tt)]

        depot_assignments = {}
        for drone in ant.drones:
            depot_assignments[drone.id] = random.choice(self.available_depots)
            drone.start_depot = depot_assignments[drone.id]
            drone.path = [depot_assignments[drone.id]]

        while available_targets and any(drone.remaining_energy_wh > drone.battery_capacity_wh * 0.1
                                        for drone in ant.drones):
            available_drones = [drone for drone in ant.drones
                                if drone.remaining_energy_wh > drone.battery_capacity_wh * 0.1]
            if not available_drones:
                break

            drone = min(available_drones,
                        key=lambda d: len([n for n in d.path if n >= self.num_depots]))
            current_pos = drone.path[-1]

            accessible_targets = []
            probabilities = []
            for target in available_targets:
                target_idx = target - self.num_depots
                can_reach, _, _ = drone.can_reach_with_return_to_any_depot(
                    current_pos, target, self.available_depots
                )
                if can_reach:
                    tau = max(1e-10, self.pheromone[drone.id, target_idx])
                    eta = max(1e-10, self.heuristic[drone.id, target_idx])
                    prob = (tau ** self.alpha) * (eta ** self.beta)
                    accessible_targets.append(target)
                    probabilities.append(prob)

            if not accessible_targets:
                break

            probabilities = np.array(probabilities)
            if np.sum(probabilities) > 0:
                probabilities = probabilities / np.sum(probabilities)
            else:
                probabilities = np.ones(len(probabilities)) / len(probabilities)

            if random.random() < self.q0:
                selected_idx = np.argmax(probabilities)
            else:
                try:
                    selected_idx = np.random.choice(len(accessible_targets), p=probabilities)
                except ValueError:
                    selected_idx = random.randint(0, len(accessible_targets) - 1)

            selected_target = accessible_targets[selected_idx]
            selected_idx_global = selected_target - self.num_depots

            distance = self.dist_matrix[current_pos][selected_target]
            risk = self.risk_scores[selected_idx_global]

            try:
                _, _, return_depot = drone.can_reach_with_return_to_any_depot(
                    current_pos, selected_target, self.available_depots
                )
                drone.add_mission_leg(current_pos, selected_target, distance, risk, is_processing=True)
                drone.end_depot = return_depot
                ant.solution.append((drone.id, selected_target))
                ant.visited_targets.add(selected_target)
                available_targets.remove(selected_target)
            except ValueError:
                break

        for drone in ant.drones:
            if drone.path[-1] != drone.end_depot and drone.end_depot is not None:
                current_pos = drone.path[-1]
                return_distance = self.dist_matrix[current_pos][drone.end_depot]
                try:
                    drone.add_mission_leg(current_pos, drone.end_depot, return_distance, is_processing=False)
                except ValueError:
                    drone.operational_status = "EMERGENCY_LANDING"

        return ant

    def _calculate_solution_cost(self, solution):
        drones, unvisited = self._solution_to_drone_routes(solution)
        cost, metrics = self._calculate_solution_metrics(drones, unvisited)
        self.evaluation_count += 1
        return cost, drones, unvisited, metrics

    def _calculate_ant_solution_cost(self, ant):
        all_targets = set(range(self.num_depots, self.num_depots + self.num_targets))
        unvisited = all_targets - ant.visited_targets
        solution = ant.solution.copy()
        for target in unvisited:
            solution.append((0, target))

        drones, unvisited_list = self._solution_to_drone_routes(solution)
        cost, metrics = self._calculate_solution_metrics(drones, unvisited_list)

        self.evaluation_count += 1
        return cost, drones, unvisited_list, metrics, solution

    def _update_pheromone(self, ants):
        self.pheromone *= (1.0 - self.rho)
        for ant in ants:
            if ant.cost > 0:
                delta_tau = 1.0 / ant.cost
            else:
                delta_tau = 1.0
            for drone_id, target in ant.solution:
                target_idx = target - self.num_depots
                self.pheromone[drone_id, target_idx] += delta_tau

        if self.best_solution:
            elitist_delta = self.elitist_ants * (1.0 / max(self.best_cost, 0.1))
            for drone_id, target in self.best_solution:
                target_idx = target - self.num_depots
                self.pheromone[drone_id, target_idx] += elitist_delta

        self.pheromone = np.clip(self.pheromone, 1e-10, 10.0)

    def _apply_local_search(self, solution):
        improved_solution = solution.copy()
        if len(improved_solution) < 2:
            return improved_solution

        operators = ['swap', 'relocate', '2-opt', 'reassign']
        for operator in operators:
            if operator == 'swap' and len(improved_solution) >= 2:
                i, j = random.sample(range(len(improved_solution)), 2)
                improved_solution[i], improved_solution[j] = improved_solution[j], improved_solution[i]
            elif operator == 'relocate' and len(improved_solution) >= 2:
                i, j = random.sample(range(len(improved_solution)), 2)
                if i != j:
                    item = improved_solution.pop(i)
                    improved_solution.insert(j, item)
            elif operator == 'reassign':
                idx = random.randint(0, len(improved_solution) - 1)
                new_drone = random.randint(0, self.num_drones - 1)
                improved_solution[idx] = (new_drone, improved_solution[idx][1])
        return improved_solution

    def _run(self):
        if self.verbose:
            print(f"🐜 Démarrage ACO avec {self.max_iterations} itérations...")

        for iteration in range(self.max_iterations):
            iteration_start = time.time()

            for ant in self.ants:
                ant = self._construct_solution(ant)
                cost, drones, unvisited, metrics, full_solution = self._calculate_ant_solution_cost(ant)
                ant.cost = cost
                ant.drones = drones

                if random.random() < 0.3:
                    local_solution = self._apply_local_search(full_solution)
                    local_cost, local_drones, local_unvisited, local_metrics = self._calculate_solution_cost(local_solution)
                    if local_cost < ant.cost:
                        ant.cost = local_cost
                        ant.solution = local_solution
                        ant.drones = local_drones
                        metrics = local_metrics

                if ant.cost < self.best_cost:
                    self.best_cost = ant.cost
                    self.best_solution = ant.solution.copy()
                    self.best_metrics = metrics
                    self.best_ant = ant
                    self.no_improvement_count = 0
                else:
                    self.no_improvement_count += 1

            self._update_pheromone(self.ants)

            if self.no_improvement_count > self.max_trials * 5:
                self.pheromone = (self.pheromone * 0.5) + (np.ones_like(self.pheromone) * self.tau0 * 0.5)
                self.no_improvement_count = 0

            iteration_time = time.time() - iteration_start

            if self.verbose and (iteration % 100 == 0 or iteration == self.max_iterations - 1):
                coverage = self.best_metrics['coverage_ratio'] if self.best_metrics else 0
                battery_avg = self.best_metrics['avg_battery_remaining'] if self.best_metrics else 0
                print(f"Iter {iteration+1:4d}/{self.max_iterations} | "
                      f"Best Cost: {self.best_cost:8.2f} | "
                      f"Coverage: {coverage:5.1%} | "
                      f"Battery: {battery_avg:5.1f}% | "
                      f"Evals: {self.evaluation_count:6d}")

        if self.verbose:
            print(f"✅ Optimisation ACO terminée !")

    def get_final_metrics(self):
        return dict(self.best_metrics) if self.best_metrics else None

# ============================================================
# 🧪 EXÉCUTION MULTIPLE SUR PLUSIEURS INSTANCES
# ============================================================

def run_single_instance(instance_id, num_runs=30, verbose=False):
    instance = InstanceLoader(instance_id)
    if verbose:
        instance.summary()

    costs = []
    times = []
    coverages = []
    risk_coverages = []
    energies = []
    batteries = []

    for run in range(num_runs):
        print(f"  Run {run+1}/{num_runs}...", end=' ', flush=True)
        start_time = time.time()
        aco = ACO_VRP_UAV_MultiDepot(
            instance,
            num_ants=ACO_PARAMS['num_ants'],
            max_iterations=ACO_PARAMS['max_iterations'],
            alpha=ACO_PARAMS['alpha'],
            beta=ACO_PARAMS['beta'],
            rho=ACO_PARAMS['rho'],
            q0=ACO_PARAMS['q0'],
            tau0=ACO_PARAMS['tau0'],
            elitist_ants=ACO_PARAMS['elitist_ants'],
            max_trials=ACO_PARAMS['max_trials'],
            verbose=verbose and run == 0
        )
        aco.optimize()
        metrics = aco.get_final_metrics()
        elapsed = time.time() - start_time

        if metrics is not None:
            costs.append(metrics['cost'])
            times.append(elapsed)
            coverages.append(metrics['coverage_ratio'] * 100)          # en %
            risk_coverages.append(metrics['risk_coverage_score'])      # déjà ratio
            energies.append(metrics['total_energy_consumed_wh'])
            batteries.append(metrics['avg_battery_remaining'])         # en %
            print(f"✅ coût = {metrics['cost']:.2f} | cov={metrics['coverage_ratio']*100:.1f}% | "
                  f"risque={metrics['risk_coverage_score']*100:.1f}% | "
                  f"énergie={metrics['total_energy_consumed_wh']:.1f} Wh | "
                  f"batt={metrics['avg_battery_remaining']:.1f}% (temps {elapsed:.2f}s)")
        else:
            print(f"❌ aucun métrique")

    if not costs:
        return None

    return {
        'instance_id': instance_id,
        'num_runs': len(costs),
        'best_cost': min(costs),
        'avg_cost': np.mean(costs),
        'std_cost': np.std(costs),
        'avg_time_sec': np.mean(times),
        'avg_coverage_pct': np.mean(coverages),
        'std_coverage_pct': np.std(coverages),
        'avg_risk_coverage_pct': np.mean(risk_coverages) * 100,
        'std_risk_coverage_pct': np.std(risk_coverages) * 100,
        'avg_energy_wh': np.mean(energies),
        'std_energy_wh': np.std(energies),
        'avg_battery_pct': np.mean(batteries),
        'std_battery_pct': np.std(batteries),
        'all_costs': costs,
        'all_times': times
    }


def run_all_instances(instance_ids, num_runs=30, verbose=False):
    print("=" * 80)
    print("🐜 ACO - EXÉCUTION MULTIPLE SUR PLUSIEURS INSTANCES")
    print(f"   {num_runs} runs par instance")
    print("=" * 80)

    results = []
    for inst_id in instance_ids:
        print(f"\n--- Instance {inst_id} ---")
        try:
            res = run_single_instance(inst_id, num_runs=num_runs, verbose=verbose)
            if res:
                results.append(res)
                print(f"✅ Meilleur coût: {res['best_cost']:.2f}")
                print(f"   Moyenne ± écart-type: {res['avg_cost']:.2f} ± {res['std_cost']:.2f}")
                print(f"   Couverture: {res['avg_coverage_pct']:.1f}% ± {res['std_coverage_pct']:.1f}%")
                print(f"   Risque couvert: {res['avg_risk_coverage_pct']:.1f}% ± {res['std_risk_coverage_pct']:.1f}%")
                print(f"   Énergie: {res['avg_energy_wh']:.1f} Wh ± {res['std_energy_wh']:.1f} Wh")
                print(f"   Batterie: {res['avg_battery_pct']:.1f}% ± {res['std_battery_pct']:.1f}%")
                print(f"   Temps moyen: {res['avg_time_sec']:.2f} s")
            else:
                print(f"❌ Instance {inst_id} : aucun résultat valide")
        except FileNotFoundError as e:
            print(f"❌ Instance {inst_id} non trouvée: {e}")
        except Exception as e:
            print(f"❌ Erreur sur instance {inst_id}: {e}")

    if results:
        print("\n" + "=" * 80)
        print("📊 RÉCAPITULATIF DES RÉSULTATS")
        print("=" * 80)
        print(f"{'Inst':<5} {'Meilleur':<10} {'Moyenne±σ':<18} {'Couverture%':<12} {'Risque%':<10} {'Énergie Wh':<12} {'Batterie%':<10} {'Temps(s)':<10}")
        for res in results:
            print(f"{res['instance_id']:<5} {res['best_cost']:<10.2f} {res['avg_cost']:<8.2f}±{res['std_cost']:<6.2f} "
                  f"{res['avg_coverage_pct']:<7.1f}±{res['std_coverage_pct']:<5.1f} "
                  f"{res['avg_risk_coverage_pct']:<7.1f}±{res['std_risk_coverage_pct']:<5.1f} "
                  f"{res['avg_energy_wh']:<8.1f}±{res['std_energy_wh']:<5.1f} "
                  f"{res['avg_battery_pct']:<7.1f}±{res['std_battery_pct']:<5.1f} "
                  f"{res['avg_time_sec']:<8.2f}")

        output_file = "aco_multiple_runs_results_F3.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Résultats sauvegardés dans {output_file}")

    return results


if __name__ == "__main__":
    #INSTANCE_IDS = ["1", "2"]
    INSTANCE_IDS = [
    # Instances de validation
    #"V8", "V10", "V12", "V15", "V20", "V25", "V30",
    # Scénarios climatiques et hydriques
    #"H1", "H2", "H3", "H4", "H5",
    #"F0", "F1", "F2", "F3",
    # Grandes instances
    #"L1", "L2", "L3"
    "F3"
    ]
    NUM_RUNS = 30
    VERBOSE = True

    run_all_instances(INSTANCE_IDS, num_runs=NUM_RUNS, verbose=VERBOSE)