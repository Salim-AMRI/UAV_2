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
# 🐟 PARAMÈTRES PSO
# ============================================================

PSO_PARAMS = {
    'num_particles': 40,
    'max_iterations': 1250,
    'inertia_weight': 0.729,
    'cognitive_coeff': 1.49445,
    'social_coeff': 1.49445,
    'velocity_clamp': 4.0,
    'mutation_rate': 0.1
}


# ============================================================
# 🐟 ALGORITHME PSO MULTI-DEPOT UAV
# ============================================================

class PSO_VRP_UAV_MultiDepot(BudgetMixin):
    def __init__(self, instance, num_particles=40, max_iterations=1250,
                 inertia_weight=0.729, cognitive_coeff=1.49445, social_coeff=1.49445,
                 velocity_clamp=4.0, mutation_rate=0.1, verbose=False, max_evaluations=None, weights=None):
        self.max_evaluations = max_evaluations
        self.instance = instance
        self.num_particles = num_particles
        self.max_iterations = max_iterations
        self.w = inertia_weight
        self.c1 = cognitive_coeff
        self.c2 = social_coeff
        self.v_clamp = velocity_clamp
        self.mutation_rate = mutation_rate
        self.verbose = verbose

        self.num_targets = instance.num_targets
        self.num_depots = instance.num_depots
        self.num_drones = instance.num_drones
        self.dist_matrix = instance.distance_matrix
        self.risk_scores = instance.risks
        self.available_depots = list(range(self.num_depots))

        self.weights = default_weights() if weights is None else dict(weights)

        self.gbest_position = None
        self.gbest_cost = float('inf')
        self.gbest_metrics = None
        self.evaluation_count = 0

        self.particles = self._initialize_particles()
        self.velocities = self._initialize_velocities()

    def _initialize_particles(self):
        particles = []
        for i in range(self.num_particles):
            solution = self._generate_random_solution()
            cost, _, _, metrics = self._calculate_solution_cost(solution)

            particle = {
                'id': i,
                'position': solution,
                'velocity': None,
                'cost': cost,
                'pbest_position': solution.copy(),
                'pbest_cost': cost,
                'metrics': metrics
            }
            particles.append(particle)

        return particles

    def _initialize_velocities(self):
        velocities = []
        for particle in self.particles:
            velocity = []
            for _ in range(len(particle['position'])):
                velocity.append({
                    'swap_prob': random.uniform(-1, 1),
                    'reassign_prob': random.uniform(-1, 1)
                })
            velocities.append(velocity)
        return velocities

    def _generate_random_solution(self):
        solution = []
        all_targets = list(range(self.num_depots, self.num_depots + self.num_targets))
        random.shuffle(all_targets)

        targets_per_drone = len(all_targets) // self.num_drones
        for drone_id in range(self.num_drones):
            start_idx = drone_id * targets_per_drone
            end_idx = start_idx + targets_per_drone if drone_id < self.num_drones - 1 else len(all_targets)
            for target in all_targets[start_idx:end_idx]:
                solution.append((drone_id, target))

        remaining_targets = all_targets[end_idx:] if self.num_drones > 1 else []
        for i, target in enumerate(remaining_targets):
            solution.append((i % self.num_drones, target))

        return solution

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

    def _assign_depots_to_drones(self, drones):
        # Affectation déterministe (round-robin). L'ancienne version tirait un dépôt
        # au hasard dès que drones > dépôts, rendant le coût d'une même solution bruité.
        return {drone.id: drone.id % self.num_depots for drone in drones}

    def _calculate_solution_metrics(self, drones, unvisited):
        return extended_metrics(self, drones, unvisited)

    def _calculate_solution_cost(self, solution):
        drones, unvisited = self._solution_to_drone_routes(solution)
        cost, metrics = self._calculate_solution_metrics(drones, unvisited)
        self.evaluation_count += 1
        return cost, drones, unvisited, metrics

    def _apply_velocity(self, position, velocity):
        new_position = position.copy()
        for i in range(len(position)):
            if random.random() < abs(velocity[i]['swap_prob']):
                if len(position) > 1:
                    j = random.randint(0, len(position) - 1)
                    new_position[i], new_position[j] = new_position[j], new_position[i]
            if random.random() < abs(velocity[i]['reassign_prob']):
                new_drone = random.randint(0, self.num_drones - 1)
                new_position[i] = (new_drone, new_position[i][1])
        return new_position

    def _update_velocity(self, velocity, pbest_pos, gbest_pos, position):
        new_velocity = []
        for i in range(len(velocity)):
            r1, r2 = random.random(), random.random()
            pbest_diff_swap = 1.0 if pbest_pos[i] != position[i] else -1.0
            gbest_diff_swap = 1.0 if gbest_pos[i] != position[i] else -1.0
            pbest_diff_reassign = 1.0 if pbest_pos[i][0] != position[i][0] else -1.0
            gbest_diff_reassign = 1.0 if gbest_pos[i][0] != position[i][0] else -1.0

            new_swap = (self.w * velocity[i]['swap_prob'] +
                        self.c1 * r1 * pbest_diff_swap +
                        self.c2 * r2 * gbest_diff_swap)
            new_reassign = (self.w * velocity[i]['reassign_prob'] +
                            self.c1 * r1 * pbest_diff_reassign +
                            self.c2 * r2 * gbest_diff_reassign)

            new_swap = max(-self.v_clamp, min(self.v_clamp, new_swap))
            new_reassign = max(-self.v_clamp, min(self.v_clamp, new_reassign))

            new_velocity.append({
                'swap_prob': new_swap,
                'reassign_prob': new_reassign
            })
        return new_velocity

    def _mutate_solution(self, solution):
        if random.random() > self.mutation_rate or len(solution) < 2:
            return solution
        mutated = solution.copy()
        mutation_type = random.choice(['swap', 'insert', 'reverse', 'reassign'])
        if mutation_type == 'swap' and len(mutated) >= 2:
            i, j = random.sample(range(len(mutated)), 2)
            mutated[i], mutated[j] = mutated[j], mutated[i]
        elif mutation_type == 'insert' and len(mutated) >= 2:
            i, j = random.sample(range(len(mutated)), 2)
            if i != j:
                item = mutated.pop(i)
                mutated.insert(j, item)
        elif mutation_type == 'reverse' and len(mutated) >= 2:
            i, j = sorted(random.sample(range(len(mutated)), 2))
            mutated[i:j+1] = reversed(mutated[i:j+1])
        elif mutation_type == 'reassign':
            idx = random.randint(0, len(mutated) - 1)
            new_drone = random.randint(0, self.num_drones - 1)
            mutated[idx] = (new_drone, mutated[idx][1])
        return mutated

    def _run(self):
        if self.verbose:
            print(f"🐟 Démarrage PSO avec {self.max_iterations} itérations...")

        for particle in self.particles:
            if particle['cost'] < self.gbest_cost:
                self.gbest_cost = particle['cost']
                self.gbest_position = particle['position'].copy()
                self.gbest_metrics = particle['metrics']

        for iteration in range(self.max_iterations):
            for i, particle in enumerate(self.particles):
                self.velocities[i] = self._update_velocity(
                    self.velocities[i],
                    particle['pbest_position'],
                    self.gbest_position,
                    particle['position']
                )

                new_position = self._apply_velocity(particle['position'], self.velocities[i])
                if random.random() < self.mutation_rate:
                    new_position = self._mutate_solution(new_position)

                new_cost, new_drones, new_unvisited, new_metrics = self._calculate_solution_cost(new_position)

                if new_cost < particle['pbest_cost']:
                    particle['pbest_position'] = new_position.copy()
                    particle['pbest_cost'] = new_cost
                    particle['metrics'] = new_metrics

                particle['position'] = new_position
                particle['cost'] = new_cost

                if new_cost < self.gbest_cost:
                    self.gbest_cost = new_cost
                    self.gbest_position = new_position.copy()
                    self.gbest_metrics = new_metrics

            if self.verbose and (iteration % 100 == 0 or iteration == self.max_iterations - 1):
                coverage = self.gbest_metrics['coverage_ratio'] if self.gbest_metrics else 0
                battery_avg = self.gbest_metrics['avg_battery_remaining'] if self.gbest_metrics else 0
                print(f"Iter {iteration+1:4d}/{self.max_iterations} | "
                      f"Best Cost: {self.gbest_cost:8.2f} | "
                      f"Coverage: {coverage:5.1%} | "
                      f"Battery: {battery_avg:5.1f}% | "
                      f"Evals: {self.evaluation_count:6d}")

            if iteration % 200 == 0 and iteration > 0:
                self.w = max(0.4, self.w * 0.99)

        if self.verbose:
            print(f"✅ Optimisation PSO terminée !")

    def get_final_metrics(self):
        return dict(self.gbest_metrics) if self.gbest_metrics else None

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
        pso = PSO_VRP_UAV_MultiDepot(
            instance,
            num_particles=PSO_PARAMS['num_particles'],
            max_iterations=PSO_PARAMS['max_iterations'],
            inertia_weight=PSO_PARAMS['inertia_weight'],
            cognitive_coeff=PSO_PARAMS['cognitive_coeff'],
            social_coeff=PSO_PARAMS['social_coeff'],
            velocity_clamp=PSO_PARAMS['velocity_clamp'],
            mutation_rate=PSO_PARAMS['mutation_rate'],
            verbose=verbose and run == 0
        )
        pso.optimize()
        metrics = pso.get_final_metrics()
        elapsed = time.time() - start_time

        if metrics is not None:
            costs.append(metrics['cost'])
            times.append(elapsed)
            coverages.append(metrics['coverage_ratio'] * 100)
            risk_coverages.append(metrics['risk_coverage_score'])
            energies.append(metrics['total_energy_consumed_wh'])
            batteries.append(metrics['avg_battery_remaining'])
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
    print("🐟 PSO - EXÉCUTION MULTIPLE SUR PLUSIEURS INSTANCES")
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

        output_file = "pso_multiple_runs_results.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Résultats sauvegardés dans {output_file}")

    return results


if __name__ == "__main__":
    INSTANCE_IDS = ["1", "2"]
    NUM_RUNS = 30
    VERBOSE = True

    run_all_instances(INSTANCE_IDS, num_runs=NUM_RUNS, verbose=VERBOSE)