import os
import sys
import json
import time
import random
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
import torch
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))
from utils.search_space import ArchitectureConfig, ArchitectureSearchSpace, sample_architectures_random
from result_extractor import extract_results_from_directory

print(" PEPNAS Search Starting...")


def parse_arguments():
    parser = argparse.ArgumentParser(description='PEPNAS Search Parameters')

    parser.add_argument('--metric', type=str, default='return',
                        choices=['rR', 'return', 'frames'],
                        help='Performance metric for architecture optimization')
    parser.add_argument('--candidates', type=int, default=5,
                        dest='population',
                        help='Population size (candidates per generation)')
    parser.add_argument('--generations', type=int, default=10,
                        help='Number of generations')
    parser.add_argument('--mutation-rate', type=float, default=0.1,
                        help='Mutation rate for evolutionary operators')
    parser.add_argument('--crossover-rate', type=float, default=0.7,
                        help='Crossover rate for evolutionary operators')
    parser.add_argument('--seed', type=int, default=1,
                        help='Random seed')

    # Parameters for main
    parser.add_argument("--env", required=True, help="Name of the environment (REQUIRED)")
    parser.add_argument("--model", required=True, help="Name of the model (REQUIRED)")
    parser.add_argument("--procs", type=int, default=16, help="Number of processes (default: 16)")
    parser.add_argument("--text", action="store_true", default=False, help="Add a GRU to handle text input")
    parser.add_argument("--memory", action="store_true", default=False, help="Add a LSTM to the model")
    parser.add_argument("--algo", default="ppo", help="Algorithm to use: a2c | ppo (default: ppo)")
    parser.add_argument("--log-interval", type=int, default=1, help="Number of updates between two logs")
    parser.add_argument("--save-interval", type=int, default=10, help="Number of updates between two saves")
    parser.add_argument("--frames", type=int, default=10 ** 7, help="Number of frames of training")
    parser.add_argument("--epochs", type=int, default=4, help="Number of epochs for PPO")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for PPO")
    parser.add_argument("--frames-per-proc", type=int, default=None, help="Frames per process before update")
    parser.add_argument("--discount", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="Lambda coefficient in GAE formula")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="Entropy term coefficient")
    parser.add_argument("--value-loss-coef", type=float, default=0.5, help="Value loss term coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Maximum norm of gradient")
    parser.add_argument("--optim-eps", type=float, default=1e-8, help="Optimizer epsilon")
    parser.add_argument("--optim-alpha", type=float, default=0.99, help="RMSprop optimizer alpha")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="Clipping epsilon for PPO")
    parser.add_argument("--recurrence", type=int, default=1, help="Time-steps gradient backpropagated")
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation episodes")
    parser.add_argument("--argmax", action="store_true", default=False, help="Select action with highest probability")
    parser.add_argument("--worst-episodes-to-show", type=int, default=10, help="Number of worst episodes to show")

    return parser.parse_args()


class PEPNASIndividual:

    def __init__(self, rd, config, generation=0):
        self.rd = rd

        self.config = config

        self.generation_created = generation
        self.fitness_history = {}  # Store fitness for each generation evaluated
        self.evaluation_history = []
        self.primary_fitness = None
        self.secondary_fitness = None
        self.evaluation_count = 0
        self.is_pareto_optimal = False


    def get_complexity_score(self):
        """Calculate architecture complexity score"""
        # Image encoder complexity
        time_complexity = (self.config.kernel_size * self.config.conv_depth *
                           self.config.first_channel)

        # Text encoder complexity
        text_complexity = (self.config.word_embedding_size *
                              self.config.text_embedding_size * self.config.text_depth)

        # Fusion encoder complexity
        if self.config.fusion_mode == 'cat':
            fusion_complexity = 512
        elif self.config.fusion_mode == 'bilinear':
            fusion_complexity = self.config.embedding_size * self.config.hidden_size
        else:
            fusion_complexity = self.config.embedding_size
        # Fusion encoder complexity

        total_complexity = time_complexity + text_complexity + fusion_complexity

        # Normalize to 0-1 range (approximate)
        max_complexity = (2 * 5 * 64) + (128 * 512 * 4) + (1024 * 256)
        return total_complexity / max_complexity

    def __str__(self):
        return f"Individual(gen={self.generation_created}, fitness={self.primary_fitness:.4f}, config={self.config})"


class PEPNASSearcher:
    """PEPNAS Searcher"""

    def __init__(self, args):
        self.args = args
        self.rd = args.seed

        print("Setting PEPNAS Search Random Seed!!!")
        random.seed(int(args.seed))
        print(f"random random seed set to {args.seed}")
        torch.manual_seed(int(args.seed))
        print(f"torch random seed set to {args.seed}")
        np.random.seed(int(args.seed))
        print(f"numpy random seed set to {args.seed}")

        self.base_results_dir = Path(
            f"storage/{args.model}/{args.algo}/pepnas/c{args.population}_g{args.generations}/rd{int(args.seed)}")
        self.exp_dir = f"c{args.population}_g{args.generations}/rd{int(args.seed)}"
        self.base_results_dir.mkdir(parents=True, exist_ok=True)

        self.population = []
        self.archive = []  # Store all evaluated individuals
        self.generation_history = []  # Track each generation's statistics
        self.candidate_history = []
        self.best_individual = None
        self.best_fitness = -np.inf
        self.gpu_hours = 0
        self.pareto_front = []

        # PEPNAS specific parameters
        self.initial_epochs = 1
        self.max_epochs = args.generations
        self.sub_population_size = max(2, args.population // 4)  # 25% for sub-population preservation

        print(f" PEPNAS Search Parameters:")
        print(f"  Primary fitness metric: {args.metric}")
        print(f"  Population size: {args.population}")
        print(f"  Sub-population size: {self.sub_population_size}")
        print(f"  Generations: {args.generations}")
        print(f"  Mutation rate: {args.mutation_rate}")
        print(f"  Crossover rate: {args.crossover_rate}")
        print(f"  Progressive evaluation: {self.initial_epochs} -> {self.max_epochs} epochs")

    def evaluate_individual(self, individual, ind_idx, gen):
        """Evaluate individual with progressive training budget"""
        print(
            f"\n Evaluating Gen {gen + 1} Candidate {ind_idx + 1}")
        print(f"  Architecture: {individual.config}")

        exp_ti = datetime.now().strftime("%Y%m%d%H%M%S") + f"_{ind_idx:03d}"
        exp_time = f"{self.exp_dir}/{exp_ti}"
        print(f"exp_time: {exp_time}")

        cmd = [
            "python", "main.py",
            "--seed", str(int(self.rd)),
            "--exp_time", exp_time,

            "--env", str(self.args.env),
            "--model", str(self.args.model),
            "--method", "pepnas",

            "--procs", str(self.args.procs),
            "--algo", str(self.args.algo),
            "--log-interval", str(self.args.log_interval),
            "--save-interval", str(self.args.save_interval),
            "--frames", str(self.args.frames),
            "--epochs", str(self.args.epochs),
            "--batch-size", str(self.args.batch_size),
            "--discount", str(self.args.discount),
            "--lr", str(self.args.lr),
            "--gae-lambda", str(self.args.gae_lambda),
            "--entropy-coef", str(self.args.entropy_coef),
            "--value-loss-coef", str(self.args.value_loss_coef),
            "--max-grad-norm", str(self.args.max_grad_norm),
            "--optim-eps", str(self.args.optim_eps),
            "--optim-alpha", str(self.args.optim_alpha),
            "--clip-eps", str(self.args.clip_eps),
            "--recurrence", str(self.args.recurrence),
            "--episodes", str(self.args.episodes),
            "--worst-episodes-to-show", str(self.args.worst_episodes_to_show),

            # Architecture parameters
            "--kernel-size", str(individual.config.kernel_size),
            "--conv-depth", str(individual.config.conv_depth),
            "--first-channel", str(individual.config.first_channel),
            "--pooling-layer", str(individual.config.pooling_layer),
            "--pooling-type", individual.config.pooling_type,
            "--conv-ac", individual.config.conv_ac,
            "--word-embedding-size", str(individual.config.word_embedding_size),
            "--text-embedding-size", str(individual.config.text_embedding_size),
            "--text-depth", str(individual.config.text_depth),
            "--dropout", str(individual.config.dropout),
            "--fusion-mode", individual.config.fusion_mode,
            "--embedding-size", str(individual.config.embedding_size),
            "--fusion-ac", individual.config.fusion_ac,
            "--hidden-size", str(individual.config.hidden_size),
        ]

        if self.args.frames_per_proc is not None:
            cmd.extend(["--frames-per-proc", str(self.args.frames_per_proc)])
        if self.args.text:
            cmd.append("--text")
        if self.args.memory:
            cmd.append("--memory")
        if self.args.argmax:
            cmd.append("--argmax")

        gpu_start = time.time() if torch.cuda.is_available() else None

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f" Experiment completed successfully!")

            results_dir = f"storage/{self.args.model}/{self.args.algo}/pepnas/{exp_time}"
            if os.path.exists(results_dir):
                metrics = extract_results_from_directory(
                    results_dir, False
                )

                if self.args.metric == 'rR':
                    fitness = metrics.get('rR', -1000)
                elif self.args.metric == 'R':
                    fitness = metrics.get('R', -1000)
                elif self.args.metric == 'F':
                    fitness = metrics.get('F', -1000)
                else:
                    fitness = metrics.get('R', -1000)  # Default to return

                # Record evaluation history
                evaluation_record = {
                    'generation': gen,
                    'fitness': fitness,
                    'metrics': metrics
                }
                individual.evaluation_history.append(evaluation_record)

                print(f" Evaluation completed! Fitness ({self.args.metric}): {fitness:.4f}")

                # Store candidate data for analysis
                candidate_data = {
                    'generation': gen + 1,
                    'candidate_id': ind_idx + 1,
                    'fitness_metric': self.args.metric,
                    'fitness_value': fitness,

                    'architecture': individual.config.to_dict(),
                    'exp_time': exp_time,
                    'all_metrics': metrics
                }
                self.candidate_history.append(candidate_data)

                return fitness
            else:
                print(f" Results directory not found: {results_dir}")
                return -1000

        except subprocess.CalledProcessError as e:
            print(f" Evaluation failed: {e.stderr}")
            return -1000
        finally:
            # 计算GPU时间
            if gpu_start:
                gpu_duration = (time.time() - gpu_start) / 3600
                self.gpu_hours += gpu_duration
                print(f"  GPU time used: {gpu_duration:.2f} hours")

    def initialize_population(self):
        """Initialize population"""
        print("\n Initializing population with enhanced diversity...")
        self.population = []

        configs = sample_architectures_random(cn=self.args.population, seed=self.args.seed-1)
        # Add diverse random configurations
        for i in range(self.args.population):
            individual = PEPNASIndividual(self.rd, generation=0, config=configs[i])
            self.population.append(individual)
            print(f"  Candidate {i + 1}: {individual.config}")

    def calculate_progressive_epochs(self, generation):
        if generation == 0:
            return self.initial_epochs
        else:
            # Progressive increase: starts from initial_epochs, reaches max_epochs
            progress = min(generation / (self.args.generations - 1), 1.0)
            epochs = self.initial_epochs + progress * (self.max_epochs - self.initial_epochs)
            return int(epochs)

    def update_pareto_front(self):
        """Update Pareto front with current population"""
        self.pareto_front = []

        for individual in self.population:
            if individual.primary_fitness is None:
                continue

            is_dominated = False
            for other in self.population:
                if other.primary_fitness is None:
                    continue

                # Check if other dominates individual
                if (other.primary_fitness >= individual.primary_fitness and
                        other.secondary_fitness >= individual.secondary_fitness and
                        (other.primary_fitness > individual.primary_fitness or
                         other.secondary_fitness > individual.secondary_fitness)):
                    is_dominated = True
                    break

            if not is_dominated:
                individual.is_pareto_optimal = True
                self.pareto_front.append(individual)
            else:
                individual.is_pareto_optimal = False

    def tournament_selection(self, tournament_size=3):
        """Tournament selection for parent selection"""
        tournament = random.sample(self.population, min(tournament_size, len(self.population)))

        # Select based on Pareto optimality first, then primary fitness
        pareto_individuals = [ind for ind in tournament if ind.is_pareto_optimal]
        if pareto_individuals:
            return max(pareto_individuals, key=lambda x: x.primary_fitness)
        else:
            return max(tournament, key=lambda x: x.primary_fitness or -1000)

    def crossover(self, parent1, parent2):
        """Crossover operation"""
        if random.random() > self.args.crossover_rate:
            # No crossover, return random parent
            return random.choice([parent1, parent2])

        # Create child configuration by mixing parents
        child_config_dict = {}

        # Randomly select from each parent for each component
        p1_dict = parent1.config.to_dict()
        p2_dict = parent2.config.to_dict()

        for section in p1_dict:
            child_config_dict[section] = {}
            for param in p1_dict[section]:
                if random.random() < 0.5:
                    child_config_dict[section][param] = p1_dict[section][param]
                else:
                    child_config_dict[section][param] = p2_dict[section][param]

        child_config = ArchitectureConfig.from_dict(child_config_dict)
        return PEPNASIndividual(self.rd, child_config)

    def mutate(self, individual):
        """Mutation operation"""
        if random.random() > self.args.mutation_rate:
            return individual

        # Clone the individual
        config_dict = individual.config.to_dict()
        mutated_dict = {}

        for section in config_dict:
            mutated_dict[section] = {}
            for param in config_dict[section]:
                if random.random() < 0.3:  # 30% chance to mutate each parameter
                    if isinstance(config_dict[section][param], int):
                        # Get choices for this parameter
                        choices = getattr(ArchitectureSearchSpace(),
                                          f"{section.upper()}_{param.upper()}S",
                                          [config_dict[section][param]])
                        mutated_dict[section][param] = random.choice(choices)
                    else:
                        # String parameter
                        choices = getattr(ArchitectureSearchSpace(),
                                          f"{section.upper()}_{param.upper()}S",
                                          [config_dict[section][param]])
                        mutated_dict[section][param] = random.choice(choices)
                else:
                    mutated_dict[section][param] = config_dict[section][param]

        mutated_config = ArchitectureConfig.from_dict(mutated_dict)
        return PEPNASIndividual(self.rd, mutated_config)

    def evolve_population(self, generation):
        """Evolutionary operations"""
        print(f"\n Evolving population for generation {generation + 1}")

        # Update Pareto front
        self.update_pareto_front()

        # Sort population by primary fitness
        self.population.sort(key=lambda x: x.primary_fitness or -1000, reverse=True)

        elite_size = max(2, self.args.population // 4)
        elite = self.population[:elite_size]

        print(f"  Preserving {elite_size} elite individuals")
        print(f"  Pareto front size: {len(self.pareto_front)}")

        # Generate new population
        new_population = elite.copy()

        while len(new_population) < self.args.population:
            # Parent selection
            parent1 = self.tournament_selection()
            parent2 = self.tournament_selection()

            # Crossover
            child = self.crossover(parent1, parent2)

            # Mutation
            child = self.mutate(child)
            child.generation_created = generation + 1

            new_population.append(child)

        self.population = new_population[:self.args.population]

    def final_analysis(self):
        """Comprehensive analysis of search results"""
        print(f"\n PEPNAS SEARCH COMPLETED!")
        print("=" * 60)
        print(f"  GPU hours used: {self.gpu_hours:.2f} hours")
        print(f" Best architecture fitness ({self.args.metric}): {self.best_fitness:.4f}")
        print(f" Best architecture configuration:")
        print(self.best_individual.config)

        # Create comprehensive analysis
        analysis_results = {
            'search_summary': {
                'gpu_hours': self.gpu_hours,
                'best_fitness': self.best_fitness,
                'best_architecture': self.best_individual.config.to_dict(),
                'total_evaluations': len(self.archive),
                'generations': self.args.generations,
                'population_size': self.args.population
            },
            'generation_analysis': self.analyze_generations(),
            'pareto_analysis': self.analyze_pareto_front(),
            'architecture_diversity': self.analyze_diversity()
        }

        # Save results
        self.save_results(analysis_results)

        # Generate plots
        # self.generate_analysis_plots()

    def analyze_generations(self):
        """Analyze performance across generations"""
        analysis = {
            'fitness_progression': [],
            'diversity_progression': [],
            'best_per_generation': []
        }

        for gen_data in self.generation_history:
            fitness_values = [f['primary_fitness'] for f in gen_data['fitness_stats']]

            analysis['fitness_progression'].append({
                'generation': gen_data['generation'],
                'best_fitness': gen_data['best_fitness'],
                'avg_fitness': gen_data['avg_fitness'],
                'worst_fitness': min(fitness_values),
                'std_fitness': np.std(fitness_values)
            })

            # Find best individual in this generation
            best_idx = np.argmax(fitness_values)
            best_individual = gen_data['fitness_stats'][best_idx]
            analysis['best_per_generation'].append({
                'generation': gen_data['generation'],
                'best_individual': best_individual,
                'fitness': best_individual['primary_fitness']
            })

        return analysis

    def analyze_pareto_front(self):
        """Analyze final Pareto front"""
        if not self.pareto_front:
            return {'pareto_solutions': []}

        pareto_analysis = {
            'pareto_solutions': [],
            'hypervolume': self.calculate_hypervolume(),
            'spread': self.calculate_spread()
        }

        for individual in self.pareto_front:
            pareto_analysis['pareto_solutions'].append({
                'primary_fitness': individual.primary_fitness,
                'secondary_fitness': individual.secondary_fitness,
                'complexity_score': individual.get_complexity_score(),
                'config': individual.config.to_dict(),
                'generation_created': individual.generation_created
            })

        return pareto_analysis

    def analyze_diversity(self):
        """Analyze architectural diversity"""
        if not self.archive:
            return {}

        # Analyze parameter distributions
        param_distributions = {}
        configs = [ind.config for ind in self.archive]

        for config in configs:
            config_dict = config.to_dict_sec()
            for section in config_dict:
                if section not in param_distributions:
                    param_distributions[section] = {}
                for param, value in config_dict[section].items():
                    if param not in param_distributions[section]:
                        param_distributions[section][param] = []
                    param_distributions[section][param].append(value)


        # Calculate diversity metrics
        diversity_metrics = {}
        for section in param_distributions:
            diversity_metrics[section] = {}
            for param in param_distributions[section]:
                unique_values = len(set(param_distributions[section][param]))
                total_values = len(param_distributions[section][param])
                diversity_metrics[section][param] = unique_values / total_values

        return {
            'parameter_distributions': param_distributions,
            'diversity_metrics': diversity_metrics
        }

    def calculate_hypervolume(self):
        """Calculate hypervolume of Pareto front"""
        if not self.pareto_front:
            return 0.0

        # Simple 2D hypervolume calculation
        # Reference point is (0, 0)
        points = [(ind.primary_fitness, ind.secondary_fitness) for ind in self.pareto_front]
        points.sort()

        hypervolume = 0.0
        prev_x = 0
        for x, y in points:
            hypervolume += (x - prev_x) * y
            prev_x = x

        return hypervolume

    def calculate_spread(self):
        """Calculate spread metric of Pareto front"""
        if len(self.pareto_front) < 2:
            return 0.0

        points = [(ind.primary_fitness, ind.secondary_fitness) for ind in self.pareto_front]
        points.sort()

        # Calculate distances between consecutive points
        distances = []
        for i in range(len(points) - 1):
            dist = np.sqrt((points[i + 1][0] - points[i][0]) ** 2 +
                           (points[i + 1][1] - points[i][1]) ** 2)
            distances.append(dist)

        if not distances:
            return 0.0

        mean_dist = np.mean(distances)
        spread = np.sum([abs(d - mean_dist) for d in distances]) / len(distances)

        return spread


    def save_results(self, analysis_results):
        """Save comprehensive search results"""
        results_dir = self.base_results_dir / "final"
        results_dir.mkdir(parents=True, exist_ok=True)

        # Save main results
        main_results = {
            "search_parameters": vars(self.args),
            "analysis_results": analysis_results,
            "completion_time": datetime.now().isoformat(),
        }

        with open(results_dir / "pepnas_search_results.json", "w") as f:
            json.dump(main_results, f, indent=2)

        # Save detailed generation data
        generation_df = pd.DataFrame()
        for gen_data in self.generation_history:
            for individual_data in gen_data['fitness_stats']:
                generation_df = pd.concat([generation_df, pd.DataFrame([{
                    'generation': individual_data['generation'],
                    'individual_id': individual_data['individual_id'],
                    'primary_fitness': individual_data['primary_fitness'],
                }])], ignore_index=True)

        generation_df.to_csv(results_dir / "generation_details.csv", index=False)

        # Save best architectures per generation
        best_per_gen = []
        for gen_analysis in analysis_results['generation_analysis']['best_per_generation']:
            best_per_gen.append({
                'generation': gen_analysis['generation'],
                'fitness': gen_analysis['fitness'],
                'architecture': gen_analysis['best_individual']['config']
            })

        with open(results_dir / "best_per_generation.json", "w") as f:
            json.dump(best_per_gen, f, indent=2)

        print(f" Results saved to {results_dir}")

    def save_run_script(self, results_dir):
        """Save script to run the best discovered architecture"""
        config = self.best_individual.config
        script = f"""#!/bin/bash
# PEPNAS Discovered Architecture
# Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
# Primary Fitness ({self.args.metric}): {self.best_fitness:.4f}
# Generation Created: {self.best_individual.generation_created}

python main.py \\
    --exp_time $(date +%Y%m%d%H%M%S) \\
    --seed {int(self.rd)} \\
    
    --env {self.args.env} \\
    --model {self.args.model} \\
    --procs {self.args.procs} \\
    --algo {self.args.algo} \\
    --log-interval {self.args.log_interval} \\
    --save-interval {self.args.save_interval} \\
    --epochs {self.args.epochs} \\
    --batch-size {self.args.batch_size} \\
    --discount {self.args.discount} \\
    --lr {self.args.lr} \\
    --gae-lambda {self.args.gae_lambda} \\
    --entropy-coef {self.args.entropy_coef} \\
    --value-loss-coef {self.args.value_loss_coef} \\
    --max-grad-norm {self.args.max_grad_norm} \\
    --optim-eps {self.args.optim_eps} \\
    --optim-alpha {self.args.optim_alpha} \\
    --clip-eps {self.args.clip_eps} \\
    --recurrence {self.args.recurrence} \\
    --worst-episodes-to-show {self.args.worst_episodes_to_show} \\ 
    --method pepnas \\
    --frames {self.args.frames} \\
    --episodes {self.args.episodes} \\
    
    --kernel-size {config.kernel_size} \\
    --conv-depth {config.conv_depth} \\
    --first-channel {config.first_channel} \\
    --pooling-layer {config.pooling_layer} \\
    --pooling-type {config.pooling_type} \\
    --conv-ac {config.conv_ac} \\
    --word-embedding-size {config.word_embedding_size} \\
    --text-embedding-size {config.text_embedding_size} \\
    --text-depth {config.text_depth} \\
    --dropout {config.dropout} \\
    --fusion-mode {config.fusion_mode} \\
    --embedding-size {config.mbedding_size} \\
    --fusion-ac {config.fusion_ac} \\
    --hidden-size {config.hidden_size}  
"""
        with open(results_dir / "run_best_architecture.sh", "w") as f:
            f.write(script)

        # Set executable permissions
        os.chmod(results_dir / "run_best_architecture.sh", 0o755)

        # Also save a detailed analysis report
        self.save_detailed_report(results_dir)

    def save_detailed_report(self, results_dir):
        """Save detailed text report of the search"""
        report_content = f"""
        
# PEPNAS Search Report
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Search Configuration
- Population Size: {self.args.population}
- Generations: {self.args.generations}
- Primary Metric: {self.args.metric}
- Mutation Rate: {self.args.mutation_rate}
- Crossover Rate: {self.args.crossover_rate}
- Progressive Evaluation: {self.initial_epochs} -> {self.max_epochs} epochs

## Search Results
- Total Evaluations: {len(self.archive)}
- GPU Hours Used: {self.gpu_hours:.2f}
- Best Primary Fitness: {self.best_fitness:.4f}
- Final Pareto Front Size: {len(self.pareto_front)}

## Best Architecture Found
Generation Created: {self.best_individual.generation_created}
Primary Fitness ({self.args.metric}): {self.best_fitness:.4f}

Architecture Configuration:
{self.format_architecture_config(self.best_individual.config)}

## Generation Analysis
"""

        # Add generation-by-generation analysis
        for gen_data in self.generation_history:
            fitness_values = [f['primary_fitness'] for f in gen_data['fitness_stats']]
            report_content += f"""
### Generation {gen_data['generation'] + 1}
- Best Fitness: {max(fitness_values):.4f}
- Average Fitness: {np.mean(fitness_values):.4f}
- Worst Fitness: {min(fitness_values):.4f}
- Standard Deviation: {np.std(fitness_values):.4f}
"""

        # Add Pareto front analysis
        if self.pareto_front:
            report_content += f"""
## Pareto Front Analysis
Number of Pareto-optimal solutions: {len(self.pareto_front)}
Hypervolume: {self.calculate_hypervolume():.4f}
Spread: {self.calculate_spread():.4f}

### Pareto-optimal Architectures:
"""
            for i, individual in enumerate(self.pareto_front):
                report_content += f"""
#### Solution {i + 1}
- Primary Fitness: {individual.primary_fitness:.4f}
- Secondary Fitness: {individual.secondary_fitness:.4f}
- Complexity Score: {individual.get_complexity_score():.4f}
- Generation Created: {individual.generation_created}
{self.format_architecture_config(individual.config)}
"""

        with open(results_dir / "detailed_report.md", "w") as f:
            f.write(report_content)

    def format_architecture_config(self, config):
        """Format architecture configuration for report"""
        return f"""
Time Encoder: heads={config.time_heads}, dim={config.time_dimension}, ratio={config.time_ratio}, depth={config.time_depth}
Traffic Encoder: activation={config.traffic_activation}, dim={config.traffic_dimension}, ratio={config.traffic_ratio}, depth={config.traffic_depth}
Sequence Encoder: heads={config.seq_heads}, dim={config.seq_dimension}, ratio={config.seq_ratio}, depth={config.seq_depth}
Fusion Encoder: activation={config.fusion_activation}, dim={config.fusion_dimension}, ratio={config.fusion_ratio}, depth={config.fusion_depth}
"""

    def search(self):
        """Execute PEPNAS search with enhanced analysis"""
        start_time = time.time()
        self.initialize_population()

        for gen_idx in range(self.args.generations):
            print(f"\n GENERATION {gen_idx + 1}/{self.args.generations}")
            print("=" * 60)

            # Evaluate population
            generation_fitness = []
            for ind_idx, individual in enumerate(self.population):
                fitness = self.evaluate_individual(individual, ind_idx, gen_idx)
                generation_fitness.append({
                    'individual_id': ind_idx,
                    'primary_fitness': fitness,
                    'config': individual.config.to_dict(),
                    'generation': gen_idx
                })

                # Update best individual
                if fitness > self.best_fitness:
                    self.best_fitness = fitness
                    self.best_individual = individual
                    print(f" NEW BEST! Fitness: {fitness:.4f}")

            # Store generation statistics
            self.generation_history.append({
                'generation': gen_idx,
                'fitness_stats': generation_fitness,
                'best_fitness': max([f['primary_fitness'] for f in generation_fitness]),
                'avg_fitness': np.mean([f['primary_fitness'] for f in generation_fitness]),
                'pareto_front_size': len(self.pareto_front)
            })

            # Add to archive
            self.archive.extend(self.population.copy())

            # Evolve for next generation (except last generation)
            if gen_idx < self.args.generations - 1:
                self.evolve_population(gen_idx)

        # # Final analysis
        # duration = time.time() - start_time
        # self.final_analysis(duration)



if __name__ == "__main__":
    args = parse_arguments()
    searcher = PEPNASSearcher(args)
    searcher.search()
    searcher.final_analysis()
