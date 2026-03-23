import subprocess
import sys
import os
import time
import shutil
import tempfile
import threading
from pathlib import Path
from datetime import datetime
import json
import torch
import re
import numpy as np
from contextlib import contextmanager
import pandas as pd

# -*- coding: utf-8 -*-
import sys
import io

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from utils.search_space import ArchitectureConfig
from result_extractor import extract_results_from_directory

class OptimizedPPOEnvironmentInterface:

    def __init__(self, rd, cn, gn, base_dir, config, max_temp_dirs=3, cleanup_threshold_gb=1.0, temp_base_dir=None):
        """
        Initialize
        Args:
            max_temp_dirs
            cleanup_threshold_gb
        """
        self.rd = rd

        self.config = config

        # print("Setting ENAS Search Interface Random Seed!!!")
        torch.manual_seed(int(rd))
        # print(f"torch random seed set to {rd}")

        self.cn = cn
        self.gn = gn

        self.path_suffix = f"c{self.cn}_g{self.gn}/rd{int(rd)}"
        self.base_dir = base_dir

        if temp_base_dir is None:
            self.workspace_dir = self.base_dir
        else:
            self.workspace_dir = temp_base_dir
        Path(self.workspace_dir).mkdir(parents=True, exist_ok=True)

        self.search_history = []


    def save_detailed_analysis(self, df, best_speed, best_reward, best_throughput):
        results_dir = f"{self.base_dir}/analysis"
        Path(results_dir).mkdir(parents=True, exist_ok=True)

        df.to_csv(f"{results_dir}/search_history.csv", index=False)

        generation_stats = {}
        for gen in df['generation'].unique():
            gen_data = df[df['generation'] == gen]
            generation_stats[int(gen)] = {
                'R': {
                    'mean': float(gen_data['R'].mean()),
                    'max': float(gen_data['R'].max()),
                    'min': float(gen_data['R'].min())
                },
                'rR': {
                    'mean': float(gen_data['rR'].mean()),
                    'max': float(gen_data['rR'].max()),
                    'min': float(gen_data['rR'].min())
                },
                'F': {
                    'mean': float(gen_data['F'].mean()),
                    'max': float(gen_data['F'].max()),
                    'min': float(gen_data['F'].min())
                }
            }

        analysis_summary = {
            "algorithm": "ENAS",
            "search_parameters": {
                "generations": self.gn,
                "candidates_per_generation": self.cn,
                "optimization_metric": "return",
                "total_candidates_evaluated": len(df),
                "uses_utils_architecture_space": True,
                "architecture_space_source": "utils/search_space.py"
            },
            "best_candidates": {
                "best_R": {
                    "value": float(best_speed['R']),
                    "generation": int(best_speed['generation'] + 1),
                    "candidate": int(best_speed['candidate'] + 1),
                    "experiment_id": best_speed['experiment_id'],
                    "architecture": best_speed['architecture']
                },
                "best_rR": {
                    "value": float(best_reward['rR']),
                    "generation": int(best_reward['generation'] + 1),
                    "candidate": int(best_reward['candidate'] + 1),
                    "experiment_id": best_reward['experiment_id'],
                    "architecture": best_reward['architecture']
                },
                "best_F": {
                    "value": float(best_throughput['F']),
                    "generation": int(best_throughput['generation'] + 1),
                    "candidate": int(best_throughput['candidate'] + 1),
                    "experiment_id": best_throughput['experiment_id'],
                    "architecture": best_throughput['architecture']
                }
            },
            "generation_stats": generation_stats,
            "analysis_timestamp": datetime.now().isoformat()
        }

        with open(f"{results_dir}/analysis_summary.json", "w") as f:
            json.dump(analysis_summary, f, indent=2)
        print(f" Detailed analysis saved to {results_dir}")


    def save_search_results(self, final_genotype):
        results_dir = f"{self.base_dir}/final_results"
        Path(results_dir).mkdir(parents=True, exist_ok=True)

        results = {
            "algorithm": "ENAS",
            "generations": self.gn,
            "optimization_metric": "R",
            "discovered_architecture": final_genotype.to_dict(),
            "architecture_space_info": {
                "source": "utils/search_space.py",
                "image_choices": {
                    "kernel_size": ArchitectureSearchSpace(self.rd).KERNEL_SIZE,
                    "conv_depth": ArchitectureSearchSpace(self.rd).CONV_DEPTH,
                    "first_channel": ArchitectureSearchSpace(self.rd).POOLING_LAYER,
                    "pooling_layer": ArchitectureSearchSpace(self.rd).FIRST_CHANNEL,
                    "pooling_type": ArchitectureSearchSpace(self.rd).POOLING_TYPE,
                    "conv_ac": ArchitectureSearchSpace(self.rd).CONV_ACTIVATION
                },
                "text_choices": {
                    "word_embedding_size": ArchitectureSearchSpace(self.rd).WORD_EMBEDDING_SIZE,
                    "text_embedding_size": ArchitectureSearchSpace(self.rd).TEXT_EMBEDDING_SIZE,
                    "text_depth": ArchitectureSearchSpace(self.rd).TEXT_DEPTH,
                    "dropout": ArchitectureSearchSpace(self.rd).DROPOUT
                },
                "fusion_choices": {
                    "fusion_mode": ArchitectureSearchSpace(self.rd).FUSION_MODE,
                    "embedding_size": ArchitectureSearchSpace(self.rd).EMBEDDING_SIZE,
                    "fusion_ac": ArchitectureSearchSpace(self.rd).FUSION_ACTIVATION,
                    "hidden_size": ArchitectureSearchSpace(self.rd).HIDDEN_SIZE
                }
            },
            "integration_info": {
                "uses_existing_training": True,
                "uses_result_extractor": True,
                "metric_source": "extract_results_from_directory function",
            },
            "completion_time": datetime.now().isoformat()
        }

        with open(f"{results_dir}/enas_search_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f" ENAS search results saved to {results_dir}")

    @contextmanager
    def _get_experiment_workspace(self, generation, candidate):
        experiment_id = f"enas_search_{generation:03d}_{candidate:03d}_{int(time.time()):04d}"
        experiment_dir = f"{self.workspace_dir}/{experiment_id}"
        Path(experiment_dir).mkdir(parents=True, exist_ok=True)
        yield experiment_dir


    def analyze_search_results(self, final_genotype):
        if not self.search_history:
            print(" No search history available for analysis")
            return

        print(f"\n COMPREHENSIVE ENAS SEARCH ANALYSIS")
        print("=" * 80)

        df = pd.DataFrame(self.search_history)

        print(f"\n BEST CANDIDATES ANALYSIS:")
        print("-" * 50)

        # Best speed
        best_R_idx = df['R'].idxmax()
        best_R = df.loc[best_R_idx]
        print(f" Best Speed: {best_R['R']:.4f}")
        print(f"   Generation {best_R['generation']}, Candidate {best_R['candidate']}")
        print(f"   Experiment: {best_R['experiment_id']}")

        # Best reward
        best_rR_idx = df['rR'].idxmax()
        best_rR = df.loc[best_rR_idx]
        print(f" Best Reward: {best_rR['rR'].mean():.4f}")
        print(f"   Generation {best_rR['generation']}, Candidate {best_rR['candidate']}")
        print(f"   Experiment: {best_rR['experiment_id']}")

        # Best throughput
        best_F_idx = df['F'].idxmax()
        best_F = df.loc[best_F_idx]
        print(f" Best F: {best_F['F']:.4f}")
        print(f"   Generation {best_F['generation']}, Candidate {best_F['candidate']}")
        print(f"   Experiment: {best_F['experiment_id']}")

        print(f"\n GENERATION-WISE PERFORMANCE:")
        print("-" * 50)
        for gen in range(self.gn):
            gen_data = df[df['generation'] == gen]
            if not gen_data.empty:
                print(f"Generation {gen}:")
                print(
                    f"  Return    - Avg: {gen_data['R'].mean():.4f}, Max: {gen_data['average_speed'].max():.4f}")
                print(
                    f"  Reshaped return   - Avg: {gen_data['rR'].mean():.4f}, Max: {gen_data['average_reward'].max():.4f}")
                print(
                    f"  Frames per episode - Avg: {gen_data['F'].mean():.4f}, Max: {gen_data['average_throughput'].max():.4f}")

        print(f"\n FINAL DISCOVERED ARCHITECTURE:")
        print("-" * 50)
        print(f"Architecture: {final_genotype}")

        # Save analysis results
        self.save_detailed_analysis(df, best_R, best_rR, best_F)

        return {
            'best_speed': best_R.to_dict(),
            'best_reward': best_rR.to_dict(),
            'best_throughput': best_F.to_dict(),
            'final_architecture': final_genotype.to_dict()
        }

    def evaluate_architecture(self, architecture, generation, candidate, metric='return'):
        """
        Evaluate architectures
        """
        print(f" Evaluating architecture (Gen {generation+1}, Candidate {candidate+1}) with metric: {metric}")

        experiment_id = f"{self.path_suffix}/enas_search_{generation:03d}_{candidate:03d}_{int(time.time()):04d}"
        # experiment_dir = self.workspace_dir / experiment_id
        # experiment_dir.mkdir(parents=True, exist_ok=True)

        model = self.config.get('model')
        algo = self.config.get('algo')

        full_experiment_path = f"storage/{model}/{algo}/enas/{experiment_id}"

        # print(f"Experiment direction{full_experiment_path}")

        try:
            # Process architecture config
            arch_config = self._process_architecture_config(architecture)

            # Construct evaluation command
            cmd = [
                "python", "main.py",
                "--env", str(self.config.get('env')),
                "--model", str(self.config.get('model')),
                "--procs", str(self.config.get('procs')),
                "--algo", str(self.config.get('algo')),
                "--log-interval", str(self.config.get('log_interval')),
                "--save-interval", str(self.config.get('save_interval')),
                "--epochs", str(self.config.get('epochs')),
                "--batch-size", str(self.config.get('batch_size')),
                "--discount", str(self.config.get('discount')),
                "--lr", str(self.config.get('lr')),
                "--gae-lambda", str(self.config.get('gae_lambda')),
                "--entropy-coef", str(self.config.get('entropy_coef')),
                "--value-loss-coef", str(self.config.get('value_loss_coef')),
                "--max-grad-norm", str(self.config.get('max_grad_norm')),
                "--optim-eps", str(self.config.get('optim_eps')),
                "--optim-alpha", str(self.config.get('optim_alpha')),
                "--clip-eps", str(self.config.get('clip_eps')),
                "--recurrence", str(self.config.get('recurrence')),
                "--worst-episodes-to-show", str(self.config.get('worst_episodes_to_show')),
                "--exp_time", experiment_id,
                "--seed", str(self.rd),
                "--method", "enas",
                "--frames", str(self.config.get('frames')),
                "--episodes", str(self.config.get('episodes')),
                "--kernel-size", str(arch_config.kernel_size),
                "--conv-depth", str(arch_config.conv_depth),
                "--first-channel", str(arch_config.first_channel),
                "--pooling-layer", str(arch_config.pooling_layer),
                "--pooling-type", arch_config.pooling_type,
                "--conv-ac", str(arch_config.conv_ac),
                "--word-embedding-size", str(arch_config.word_embedding_size),
                "--text-embedding-size", str(arch_config.text_embedding_size),
                "--text-depth", str(arch_config.text_depth),
                "--dropout", str(arch_config.dropout),
                "--fusion-mode", str(arch_config.fusion_mode),
                "--embedding-size", str(arch_config.embedding_size),
                "--fusion-ac", arch_config.fusion_ac,
                "--hidden-size", str(arch_config.hidden_size),
            ]

            if self.config.get('frames_per_proc') is not None:
                cmd.extend(["--frames-per-proc", str(self.config.get('frames_per_proc'))])
            if self.config.get('text'):
                cmd.append("--text")
            if self.config.get('memory'):
                cmd.append("--memory")
            if self.config.get('argmax'):
                cmd.append("--argmax")

            print(f"      Running: {' '.join(cmd[:8])} ... [architecture params]")

            # Run command
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"      Training and testing completed successfully")

            # Wait for file writing
            time.sleep(1)

            # Extract metrics
            metrics = {}
            if Path(full_experiment_path).exists():
                try:
                    metrics = extract_results_from_directory(
                        full_experiment_path, False
                    )
                except Exception as e:
                    print(f"      Warning: Metric extraction failed: {e}")
            else:
                print(f"      Warning: Results directory {full_experiment_path} not found")

            print(f" Extracted metrics: {metrics}")

            # Record search history
            candidate_data = {
                'generation': generation,
                'candidate': candidate,
                'experiment_id': experiment_id,
                'architecture': arch_config.to_dict(),
                'average_R': metrics.get('R', -1),
                'average_rR': metrics.get('rR', -1),
                'average_F': metrics.get('F', -1),
                'optimization_loss': metrics.get(metric, -1),
                'timestamp': datetime.now().isoformat()
            }
            self.search_history.append(candidate_data)

            return {
                'value': metrics.get(f"R"),
                'metrics': metrics,
                'gpu_seconds': self._estimate_gpu_time(self.config.get('frames'), self.config.get('epochs'))
            }

        except subprocess.CalledProcessError as e:
            print(f" Evaluation failed (Gen {generation}, Candidate {candidate}): {e}")
            print(f"    Command: {' '.join(cmd)}")
            print(f"    Error output: {e.stderr}")
            return {
                'value': -1000,
                'metrics': {},
                'gpu_seconds': self._estimate_gpu_time(self.config.get('frames'), self.config.get('epochs'))
            }
        except Exception as e:
            print(f" Evaluation failed (Gen {generation}, Candidate {candidate}): {e}")
            return {
                'value': -1000,
                'metrics': {},
                'gpu_seconds': self._estimate_gpu_time(self.config.get('frames'), self.config.get('epochs'))
            }

    def _process_architecture_config(self, architecture):
        """Process architecture config"""
        if isinstance(architecture, ArchitectureConfig):
            return architecture
        elif isinstance(architecture, dict):
            return ArchitectureConfig(
                kernel_size=architecture.get('kernel_size'),
                conv_depth=architecture.get('conv_depth'),
                first_channel=architecture.get('first_channel'),
                pooling_type=architecture.get('pooling_type'),
                pooling_layer=architecture.get('pooling_layer'),
                conv_ac=architecture.get('conv_ac'),
                word_embedding_size=architecture.get('word_embedding_size'),
                text_embedding_size=architecture.get('text_embedding_size'),
                text_depth=architecture.get('text_depth'),
                dropout=architecture.get('dropout'),
                fusion_mode=architecture.get('fusion_mode'),
                embedding_size=architecture.get('embedding_size'),
                fusion_ac=architecture.get('fusion_ac'),
                hidden_size=architecture.get('hidden_size'),
            )
        else:
            raise ValueError(f"Unsupported architecture type: {type(architecture)}")

    def _save_configs(self, experiment_dir, arch_config, exp_id):
        """Save config files"""

        # Experiment config
        exp_config = {
            'nas_method': 'enas',
            'exp_time': exp_id,
            'architecture': arch_config.to_dict(),
        }

        Path(f"{experiment_dir}/configs").mkdir(exist_ok=True)
        with open(f"{experiment_dir}/configs/architecture_config.json", 'w') as f:
            json.dump(arch_config.to_dict(), f, indent=2)

    def _create_experiment_config(self, arch_config, exp_id):
        """Create experiment config"""
        return {
            'nas_method': 'enas',
            'exp_time': exp_id,
            'architecture': arch_config.to_dict(),
        }

    def _run_evaluation(self, runner, experiment_dir, metric):
        """Run evaluation and extract metrics"""
        # Train
        print(" Starting training...")
        runner.run_training()

        # Test
        print(" Starting testing...")
        runner.run_testing()

        # Extract metrics
        # metrics = self._extract_metrics_optimized(temp_dir, metric)
        metrics = extract_results_from_directory(experiment_dir, False)
        print(f" Extracted metrics: {metrics}")

        self._save_analysis_text(metrics, experiment_dir)

        return metrics

    def _save_analysis_text(self, metrics, temp_dir):
        """Save analysis results"""
        analysis_dir = f"{temp_dir}/analysis"
        Path(analysis_dir).mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{analysis_dir}/analysis_results_{timestamp}.txt"

        content = f"""Analysis Results - Generated at {datetime.now().isoformat()}
    ============================================================

    Training results:
        rR: {metrics.get('rR', 'N/A'):.6f}
    
    Testing results:
        R: {metrics.get('R', 'N/A'):.6f}
        F: {metrics.get('F', 'N/A'):.6f}

    Minimal analysis completed!
    """

        with open(filename, 'w') as f:
            f.write(content)

        print(f" Analysis results saved to {filename}")

    def _estimate_gpu_time(self, training_steps, eval_steps):
        """Estimate GPU time"""
        time_per_step = 0.01
        total_time = (training_steps + eval_steps) * time_per_step

        if torch.cuda.is_available():
            total_time *= torch.cuda.device_count()

        return total_time

PPOEnvironmentInterface = OptimizedPPOEnvironmentInterface


# Example
if __name__ == "__main__":
    print(" Testing optimized temporary directory management...")

    interface = OptimizedPPOEnvironmentInterface(max_temp_dirs=2, cleanup_threshold_gb=0.1)

    from utils.search_space import ArchitectureSearchSpace

    for i in range(5):
        print(f"\n Evaluation {i+1}/5")

        arch = ArchitectureSearchSpace.get_random_config()
        result = interface.evaluate_architecture(
            architecture=arch,
            metric='return'
        )

        print(f" Result: {result['value']}")


    print(" Test completed!")