import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List


class LLMResultsHandler:
    """Handle results storage and analysis for LLM search"""

    def _store_iteration_results(self, architecture: Dict[str, Any], results: Dict[str, Any],
                                 llm_response: str, smee_results: Dict[str, Any] = None, iteration: int = None):
        """Store results for current iteration including SMEE results and GPU time"""
        if iteration is None:
            iteration = self.current_iteration

        # Calculate iteration GPU time
        iteration_gpu_time = results.get('gpu_time', 0.0)

        # Add SMEE GPU times
        smee_gpu_time = 0.0
        if smee_results:
            for module_name, module_data in smee_results.items():
                smee_gpu_time += module_data['results'].get('gpu_time', 0.0)

        total_iteration_gpu_time = iteration_gpu_time + smee_gpu_time

        iteration_data = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "architecture": architecture,
            "results": results,
            "llm_response": llm_response,
            "search_time_minutes": (time.time() - self.search_start_time) / 60,
            "gpu_time_seconds": total_iteration_gpu_time,
            "main_experiment_gpu_time": iteration_gpu_time,
            "smee_gpu_time": smee_gpu_time,
        }

        # Add SMEE results if available
        if smee_results:
            iteration_data["smee_results"] = smee_results

            # Calculate SMEE analysis
            smee_analysis = self._analyze_smee_results(smee_results, results)
            iteration_data["smee_analysis"] = smee_analysis

        self.experiment_results.append(iteration_data)

        # Save to file
        # with open(self.results_file, 'w') as f:
        #     json.dump(self.experiment_results, f, indent=2)
        self.results_file = self.results_root_dir / "experiment_results.json"
        with open(self.results_file, 'w') as f:
            json.dump(self.experiment_results, f, indent=2)

        print(f"Iteration {iteration} results stored")
        print(
            f" Iteration GPU time: {total_iteration_gpu_time:.2f}s (Main: {iteration_gpu_time:.2f}s, SMEE: {smee_gpu_time:.2f}s)")
        print(f" Total accumulated GPU time: {self.total_gpu_time:.2f}s")

        if smee_results:
            print(f"SMEE results included for {len(smee_results)} module experiments")

    def _store_iteration_results_cn(self, candidate_results: List[Dict], llm_response: str):
        """Store results for multiple candidates in one iteration"""
        iteration_data = {
            "iteration": self.current_iteration,
            "timestamp": datetime.now().isoformat(),
            "candidates": [],
            "llm_response": llm_response,
            "search_time_minutes": (time.time() - self.search_start_time) / 60
        }

        total_gpu_time = 0.0

        for idx, candidate in enumerate(candidate_results):
            main_gpu = candidate['results'].get('gpu_time', 0)
            smee_gpu = sum([m['results'].get('gpu_time', 0)
                            for m in candidate['smee_results'].values()]) if candidate['smee_results'] else 0
            candidate_gpu = main_gpu + smee_gpu

            # Store candidate data
            candidate_data = {
                "candidate_id": idx,
                "architecture": candidate['architecture'],
                "results": candidate['results'],
                "smee_results": candidate['smee_results'],
                "gpu_time_seconds": candidate_gpu,
                "script_path": candidate['script_path']
            }
            iteration_data["candidates"].append(candidate_data)
            total_gpu_time += candidate_gpu

        # Update GPU time
        self.total_gpu_time += total_gpu_time
        iteration_data["total_gpu_time"] = total_gpu_time

        # Save to file
        self.experiment_results_cn.append(iteration_data)
        self.results_file = self.results_root_dir / "experiment_results_cn.json"
        with open(self.results_file, 'w') as f:
            json.dump(self.experiment_results_cn, f, indent=2)

    def _analyze_smee_results(self, smee_results: Dict[str, Any], full_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze SMEE results to understand module contributions"""

        analysis = {
            "module_performance": {},
            "best_single_module": None,
            "module_ranking": [],
            "performance_improvement": {}
        }

        full_rR = full_results.get('average_rR', 0)

        # Analyze each module's contribution
        module_scores = {}
        for module_name, module_data in smee_results.items():
            if module_data['results'].get('status') == 'success':
                module_rR = module_data['results'].get('average_rR', 0)
                module_R = module_data['results'].get('average_R', 0)

                # Calculate performance score
                module_score = module_rR * 0.6 + (module_R / 10.0) * 0.4  # Normalize speed
                module_scores[module_name] = module_score

                analysis["module_performance"][module_name] = {
                    "rR": module_rR,
                    "R": module_R,
                    "score": module_score,
                    "rR_vs_full": module_rR - full_rR
                }

        # Find best single module change
        if module_scores:
            best_module = max(module_scores.items(), key=lambda x: x[1])
            analysis["best_single_module"] = {
                "module": best_module[0],
                "score": best_module[1]
            }

            # Rank modules by performance
            analysis["module_ranking"] = sorted(module_scores.items(), key=lambda x: x[1], reverse=True)

        return analysis

    def _run_smee_experiments(self, current_architecture: Dict[str, Any]) -> Dict[str, Any]:
        """Run Single Module Enhanced Evaluation experiments"""

        if not hasattr(self, 'previous_architecture') or not self.previous_architecture:
            print("No previous architecture available for SMEE. Using baseline.")
            # Use baseline architecture as previous
            self.previous_architecture = {
                'kernel_size': 2, 'conv_depth': 3, 'first_channel': 16, 'pooling_layer': 1, 'pooling_type': 'max', 'conv_ac': 'sigmoid',
                'word_embedding_size': 32, 'text_embedding_size': 128, 'text_depth': 1, 'dropout': 0.0,
                'fusion_mode': 'cat', 'embedding_size': 128, 'fusion_ac': 'sigmoid', 'hidden_size': 64
            }

        smee_results = {}

        # Define the 4 SMEE experiments
        smee_experiments = {
            'image_only': {
                **self.previous_architecture,
                'kernel_size': current_architecture['kernel_size'],
                'conv_depth': current_architecture['conv_depth'],
                'first_channel': current_architecture['first_channel'],
                'pooling_layer': current_architecture['pooling_layer'],
                'pooling_type': current_architecture['pooling_type'],
                'conv_ac': current_architecture['conv_ac']
            },
            'text_only': {
                **self.previous_architecture,
                'word_embedding_size': current_architecture['word_embedding_size'],
                'text_embedding_size': current_architecture['text_embedding_size'],
                'text_depth': current_architecture['text_depth'],
                'dropout': current_architecture['dropout']
            },
            'fusion_only': {
                **self.previous_architecture,
                'fusion_mode': current_architecture['fusion_mode'],
                'embedding_size': current_architecture['embedding_size'],
                'fusion_ac': current_architecture['fusion_ac'],
                'hidden_size': current_architecture['hidden_size']
            }
        }

        # Run each SMEE experiment
        for exp_name, exp_arch in smee_experiments.items():
            print(f"  Running SMEE experiment: {exp_name}")

            try:
                # Generate experiment script
                script_path = self._generate_smee_ttp_experiment_script(exp_arch, exp_name)

                # Run experiment
                results = self._run_ttp_experiment(script_path, True)

                # Store results
                smee_results[exp_name] = {
                    'architecture': exp_arch,
                    'results': results,
                    'script_path': str(script_path)
                }

                # Get performance metric
                if results.get('status') == 'success':
                    R = results.get('average_R', 0)
                    rR = results.get('average_rR', 0)
                    print(f"    {exp_name} completed: return={R:.4f}, reshaped return={rR:.4f}")
                else:
                    print(f"    {exp_name} failed")

            except Exception as e:
                print(f"    {exp_name} failed: {str(e)}")
                smee_results[exp_name] = {
                    'architecture': exp_arch,
                    'results': {'status': 'failed', 'error': str(e)},
                    'script_path': None
                }

        # Update previous architecture for next iteration
        self.previous_architecture = current_architecture.copy()

        return smee_results

    def _generate_smee_ttp_experiment_script(self, architecture: Dict[str, Any], exp_name: str) -> Path:
        """Generate SMEE experiment script"""

        exp_time = datetime.now().strftime('%Y%m%d%H%M%S')
        script_name = f"smee_{exp_name}_iter_{self.current_iteration}_{exp_time}.sh"
        script_path = self.exp_dir / script_name
        # relative_path = self.results_root_dir.relative_to(Path("results/llm"))

        # Generate script content
        script_content = f"""#!/bin/bash
# SMEE Experiment: {exp_name} - Iteration {self.current_iteration}
# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
# Only {exp_name.replace('_only', '').replace('_', ' ')} encoder changed from previous architecture
# Architecture Parameters:
# Image Encoder: kernel_size={architecture['kernel_size']}, conv_depth={architecture['conv_depth']}, first_channel={architecture['first_channel']}, pooling_layer={architecture['pooling_layer']}, pooling_type={architecture['pooling_type']}, conv_ac={architecture['conv_ac']}
# Text Encoder: word_embedding_size={architecture['word_embedding_size']}, text_embedding_size={architecture['text_embedding_size']}, text_depth={architecture['text_depth']}, dropout={architecture['dropout']}
# Fusion Encoder: fusion_mode={architecture['fusion_mode']}, embedding_size={architecture['embedding_size']}, fusion_ac={architecture['fusion_ac']}, hidden_size={architecture['hidden_size']}

python main.py \\
    --env {self.config.get('env')} \\
    --model {self.config.get('model')} \\
    --procs {self.config.get('procs')} \\
    --algo {self.config.get('algo')} \\
    --log-interval {self.config.get('log_interval')} \\
    --save-interval {self.config.get('save_interval')} \\
    --epochs {self.config.get('epochs')} \\
    --batch-size {self.config.get('batch_size')} \\
    --discount {self.config.get('discount')} \\
    --lr {self.config.get('lr')} \\
    --gae-lambda {self.config.get('gae_lambda')} \\
    --entropy-coef {self.config.get('entropy_coef')} \\
    --value-loss-coef {self.config.get('value_loss_coef')} \\
    --max-grad-norm {self.config.get('max_grad_norm')} \\
    --optim-eps {self.config.get('optim_eps')} \\
    --optim-alpha {self.config.get('optim_alpha')} \\
    --clip-eps {self.config.get('clip_eps')} \\
    --recurrence {self.config.get('recurrence')} \\
    --worst-episodes-to-show {self.config.get('worst_episodes_to_show')} \\ 
    --method llm \\
    --exp_time {f"{self.relative_dir}/{exp_time}"} \\
    --seed {int(self.rd)} \\
    --frames {self.config.get('frames', 1000000)} \\
    --episodes {self.config.get('episodes', 100)} \\
    --kernel-size {architecture['kernel_size']} \\
    --conv-depth {architecture['conv_depth']} \\
    --first-channel {architecture['first_channel']} \\
    --pooling-layer {architecture['pooling_layer']} \\
    --pooling-type {architecture['pooling_type']} \\
    --conv-ac {architecture['conv_ac']} \\
    --word-embedding-size {architecture['word_embedding_size']} \\
    --text-embedding-size {architecture['text_embedding_size']} \\
    --text-depth {architecture['text_depth']} \\
    --dropout {architecture['dropout']} \\
    --fusion-mode {architecture['fusion_mode']} \\
    --embedding-size {architecture['embedding_size']} \\
    --fusion-ac {architecture['fusion_ac']} \\
    --hidden-size {architecture['hidden_size']}  \\
"""

        if self.config.get('frames_per_proc') is not None:
            script_content += f"""\n   --frames_per_proc {self.config.get('frames_per_proc')}  \\"""
        if self.config.get('text'):
            script_content += f"""\n   --text  \\"""
        if self.config.get('memory'):
            script_content += f"""\n   --memory  \\"""
        if self.config.get('argmax'):
            script_content += f"""\n   --argmax  \\"""

        # Write script file
        with open(script_path, 'w') as f:
            f.write(script_content)

        # Make script executable
        os.chmod(script_path, 0o755)

        return script_path



    def _generate_final_results(self):
        """Generate final search results and best architecture script with GPU time summary"""

        if not self.experiment_results:
            print("No results to analyze")
            return

        # Find best architecture based on average reward from training metrics
        def get_performance_score(result):
            return result['results'].get('R', 0)

        best_result = max(self.experiment_results, key=get_performance_score)

        # Calculate total search time and GPU usage
        search_time = (time.time() - self.search_start_time) / 60
        total_gpu_hours = self.total_gpu_time / 3600

        # Generate GPU usage summary
        gpu_summary = self._generate_gpu_summary()

        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        exp_time_final = datetime.now().strftime('%Y%m%d%H%M%S')

        # Get best performance metrics
        best_rR = best_result['results'].get('rR', 'N/A')
        best_R = best_result['results'].get('R', 'N/A')

        arch = best_result['architecture']

        summary = f"""#!/bin/bash
# LLM({self.config['llm_agent']}) Discovered Best Architecture
# Generated: {timestamp}
# Performance: Reward={best_rR}, Speed={best_R}, Search Time={search_time:.1f} minutes
# GPU Usage: Total={self.total_gpu_time:.1f}s ({total_gpu_hours:.2f}h), Iterations={len(self.experiment_results)}
# Architecture Parameters:
# Image Encoder: kernel_size={arch['kernel_size']}, conv_depth={arch['conv_depth']}, first_channel={arch['first_channel']}, pooling_layer={arch['pooling_layer']}, pooling_type={arch['pooling_type']}, conv_ac={arch['conv_ac']}
# Text Encoder: word_embedding_size={arch['word_embedding_size']}, text_embedding_size={arch['text_embedding_size']}, text_depth={arch['text_depth']}, dropout={arch['dropout']}
# Fusion Encoder: fusion_mode={arch['fusion_mode']}, embedding_size={arch['embedding_size']}, fusion_ac={arch['fusion_ac']}, hidden_size={arch['hidden_size']}

{gpu_summary}

# Run the discovered architecture
python main.py --exp_time {exp_time_final} \\
    --env {self.config.get('env')} \\
    --model {self.config.get('model')} \\
    --procs {self.config.get('procs')} \\
    --algo {self.config.get('algo')} \\
    --log-interval {self.config.get('log_interval')} \\
    --save-interval {self.config.get('save_interval')} \\
    --epochs {self.config.get('epochs')} \\
    --batch-size {self.config.get('batch_size')} \\
    --discount {self.config.get('discount')} \\
    --lr {self.config.get('lr')} \\
    --gae-lambda {self.config.get('gae_lambda')} \\
    --entropy-coef {self.config.get('entropy_coef')} \\
    --value-loss-coef {self.config.get('value_loss_coef')} \\
    --max-grad-norm {self.config.get('max_grad_norm')} \\
    --optim-eps {self.config.get('optim_eps')} \\
    --optim-alpha {self.config.get('optim_alpha')} \\
    --clip-eps {self.config.get('clip_eps')} \\
    --recurrence {self.config.get('recurrence')} \\
    --worst-episodes-to-show {self.config.get('worst_episodes_to_show')} \\ 
    --method llm \\
    --seed {int(self.rd)} \\
    --frames {self.config.get('frames', 1000000)} \\
    --episodes {self.config.get('episodes', 100)} \\
    --kernel-size {arch['kernel_size']} \\
    --conv-depth {arch['conv_depth']} \\
    --first-channel {arch['first_channel']} \\
    --pooling-layer {arch['pooling_layer']} \\
    --pooling-type {arch['pooling_type']} \\
    --conv-ac {arch['conv_ac']} \\
    --word-embedding-size {arch['word_embedding_size']} \\
    --text-embedding-size {arch['text_embedding_size']} \\
    --text-depth {arch['text_depth']} \\
    --dropout {arch['dropout']} \\
    --fusion-mode {arch['fusion_mode']} \\
    --embedding-size {arch['embedding_size']} \\
    --fusion-ac {arch['fusion_ac']} \\
    --hidden-size {arch['hidden_size']}  \\
"""

        if self.config.get('frames_per_proc') is not None:
            summary += f"""\n   --frames_per_proc {self.config.get('frames_per_proc')}  \\"""
        if self.config.get('text'):
            summary += f"""\n   --text  \\"""
        if self.config.get('memory'):
            summary += f"""\n   --memory  \\"""
        if self.config.get('argmax'):
            summary += f"""\n   --argmax  \\"""

        # Save best architecture script
        # best_script = self.exp_dir / "best_architecture_ttp.sh"
        best_script = self.results_root_dir / "best_architecture_ttp.sh"
        with open(best_script, 'w', encoding='utf-8') as f:
            f.write(summary)

        os.chmod(best_script, 0o755)

        # Save detailed summary with GPU information
        detailed_summary = {
            "search_summary": {
                "total_iterations": len(self.experiment_results),
                "search_time_minutes": search_time,
                "total_gpu_time_seconds": self.total_gpu_time,
                "total_gpu_time_hours": total_gpu_hours,
                "average_gpu_time_per_iteration": self.total_gpu_time / len(
                    self.experiment_results) if self.experiment_results else 0,
                "llm_agent": self.config['llm_agent'],
                "best_performance": best_result['results'],
                "smee_enabled": self.config.get('single_module_enhanced_evaluation', False),
                "gpu_available": self.gpu_available,
                "frames": self.config.get('frames', 10000000),
                "episodes": self.config.get('episodes', 100),
            },
            "best_architecture": best_result['architecture'],
            "gpu_usage_breakdown": self._get_gpu_usage_breakdown(),
            "all_results": self.experiment_results
        }
        # summary_file = self.exp_dir / "final_summary.json"
        summary_file = self.results_root_dir / "final_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_summary, f, indent=2)

        print(f" Best architecture found:")
        print(f" Performance: {best_result['results']}")
        print(f"  Architecture: {best_result['architecture']}")
        print(f"  Total search time: {search_time:.2f} minutes")
        print(f" Total GPU time: {self.total_gpu_time:.2f}s ({total_gpu_hours:.2f}h)")
        print(f" Average GPU time per iteration: {self.total_gpu_time / len(self.experiment_results):.2f}s")
        print(f" Results saved to: {self.exp_dir}")

    def _generate_final_results_cn(self):
        if not self.experiment_results:
            print("No results to analyze")
            return

        # Find best architecture based on average reward from training metrics
        def get_performance_score(result):
            return result['results'].get('R', 0)

        best_candidate = None
        best_R = -1

        for iteration in self.experiment_results:
            for candidate in iteration.get('candidates', []):
                R = candidate['results'].get('R', 0)
                if R > best_R:
                    best_R = R
                    best_candidate = candidate

        # Calculate total search time and GPU usage
        search_time = (time.time() - self.search_start_time) / 60
        total_gpu_hours = self.total_gpu_time / 3600

        # Generate GPU usage summary
        gpu_summary = self._generate_gpu_summary()

        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        exp_time_final = datetime.now().strftime('%Y%m%d%H%M%S')

        summary = f"""#!/bin/bash
        # LLM({self.config['llm_agent']}) Discovered Best Architecture (TTP Mode)
        # Generated: {timestamp}
        # Performance: Speed={best_R}, Search Time={search_time:.1f} minutes
        # GPU Usage: Total={self.total_gpu_time:.1f}s ({total_gpu_hours:.2f}h), Iterations={len(self.experiment_results)}
    
        {gpu_summary}
        """

        # Save detailed summary with GPU information
        detailed_summary = {
            "search_summary": {
                "total_iterations": len(self.experiment_results),
                "search_time_minutes": search_time,
                "total_gpu_time_seconds": self.total_gpu_time,
                "total_gpu_time_hours": total_gpu_hours,
                "average_gpu_time_per_iteration": self.total_gpu_time / len(
                    self.experiment_results) if self.experiment_results else 0,
                "llm_agent": self.config['llm_agent'],
                "best_performance": best_R,
                "smee_enabled": self.config.get('single_module_enhanced_evaluation', False),
                "gpu_available": self.gpu_available,
                "frames": self.config.get('frames', 10000000),
                "episodes": self.config.get('episodes', 100),
            },
            "gpu_usage_breakdown": self._get_gpu_usage_breakdown(),
            "all_results": self.experiment_results
        }
        # summary_file = self.exp_dir / "final_summary.json"
        summary_file = self.results_root_dir / "final_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_summary, f, indent=2)

        print(f" Best architecture found:")
        print(f" Performance: {best_R}")
        print(f"  Total search time: {search_time:.2f} minutes")
        print(f" Total GPU time: {self.total_gpu_time:.2f}s ({total_gpu_hours:.2f}h)")
        print(f" Average GPU time per iteration: {self.total_gpu_time / len(self.experiment_results):.2f}s")
        print(f" Results saved to: {self.exp_dir}")

    def _generate_gpu_summary(self) -> str:
        """Generate GPU usage summary for the final script"""
        total_hours = self.total_gpu_time / 3600

        gpu_breakdown = self._get_gpu_usage_breakdown()

        summary_lines = [
            "# GPU Usage Summary:",
            f"# Total GPU Time: {self.total_gpu_time:.1f} seconds ({total_hours:.2f} hours)",
            f"# Number of Iterations: {len(self.experiment_results)}",
            f"# Average GPU Time per Iteration: {self.total_gpu_time / len(self.experiment_results):.1f}s"
        ]

        if gpu_breakdown['main_experiments'] > 0:
            summary_lines.append(f"# Main Experiments GPU Time: {gpu_breakdown['main_experiments']:.1f}s")

        if gpu_breakdown['smee_experiments'] > 0:
            summary_lines.append(f"# SMEE Experiments GPU Time: {gpu_breakdown['smee_experiments']:.1f}s")
            summary_lines.append(
                f"# SMEE GPU Overhead: {gpu_breakdown['smee_experiments'] / gpu_breakdown['main_experiments']:.1f}x")

        return "\n".join(summary_lines)



    def _get_gpu_usage_breakdown(self) -> Dict[str, float]:
        """Get detailed GPU usage breakdown"""
        breakdown = {
            "main_experiments": 0.0,
            "smee_experiments": 0.0,
            "baseline_experiment": 0.0,
            "by_iteration": []
        }

        for result in self.experiment_results:
            iteration_data = {
                "iteration": result.get("iteration", 0),
                "main_gpu_time": result.get("main_experiment_gpu_time", 0.0),
                "smee_gpu_time": result.get("smee_gpu_time", 0.0),
                "total_gpu_time": result.get("gpu_time_seconds", 0.0)
            }
            breakdown["by_iteration"].append(iteration_data)

            if result.get("iteration", 0) == 0:  # Baseline
                breakdown["baseline_experiment"] += iteration_data["total_gpu_time"]
            else:
                breakdown["main_experiments"] += iteration_data["main_gpu_time"]
                breakdown["smee_experiments"] += iteration_data["smee_gpu_time"]

        return breakdown


# Combine all classes into the main LLMArchitectureSearcher
from llm.llm_search_base import LLMArchitectureSearcher as BaseSearcher, load_checkpoint, parse_arguments, \
    validate_arguments
from llm.llm_search_core import LLMSearchCore
from llm.llm_search_conversation import LLMConversationHandler


class LLMArchitectureSearcher(BaseSearcher, LLMSearchCore, LLMConversationHandler, LLMResultsHandler):
    def __init__(self, rd, config):
        LLMSearchCore.__init__(self, rd, config)
        BaseSearcher.__init__(self)
        LLMConversationHandler.__init__(self)
        LLMResultsHandler.__init__(self)

def main():
    """Main function"""
    args = parse_arguments()

    # Validate arguments
    if not validate_arguments(args):
        return

    # Handle resume functionality
    if args.resume:
        searcher = load_checkpoint(args.rd, args.resume)
        if searcher:
            searcher.run_search()
        else:
            print("Failed to resume from checkpoint")
        return

    # Convert arguments to config dictionary
    config = {
        'init_evaluation': args.ie,
        'llm_agent': args.la,
        'search_space': args.sp,
        'knowledge_repository': args.kr,
        'evolution_round': args.er,
        'inspiration_round': args.ir,
        'candidate_number': args.cn,
        'single_module_enhanced_evaluation': args.smee,
        'reward_information': args.ri,
        'feature_information': args.fi,
        'temperature_value': args.tv,
        'iteration_number': getattr(args, 'in'),

        'frames': args.frames,
        'episodes': args.episodes,
        'model': args.model,
        'procs': args.procs,
        'epochs': args.epochs,
        'text': args.text,
        'memory': args.memory,
        'argmax': args.argmax,
        'env': args.env,
        'frames_per_proc': args.frames_per_proc,
        'discount': args.discount,
        'worst_episodes_to_show': args.worst_episodes_to_show,
        'recurrence': args.recurrence,
        'clip_eps': args.clip_eps,
        'optim_alpha': args.optim_alpha,
        'optim_eps': args.optim_eps,
        'max_grad_norm': args.max_grad_norm,
        'value_loss_coef': args.value_loss_coef,
        'entropy_coef': args.entropy_coef,
        'gae_lambda': args.gae_lambda,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'algo': args.algo,
        'save_interval': args.save_interval,
        'log_interval': args.log_interval,

        'timeout': args.timeout
    }

    # Print configuration summary
    print("LLM-based Neural Architecture Search")
    print("=" * 50)
    print(f" LLM Agent: {config['llm_agent']}")
    print(f" Iterations: {config['iteration_number']}")
    print(f"  Temperature: {config['temperature_value']}")
    print(f" Initial Evaluation: {'Yes' if config['init_evaluation'] else 'No'}")
    print(f" SMEE: {'Yes' if config['single_module_enhanced_evaluation'] else 'No'}")

    if config['knowledge_repository']:
        print(f" Knowledge Repository: Yes")
        print(f"   Evolution Rounds: {config['evolution_round']}")
        print(f"   Inspiration Rounds: {config['inspiration_round']}")

    if config['candidate_number'] > 1:
        print(f" Multiple Candidates: {config['candidate_number']} per iteration")

    if config['search_space']:
        print(f" Search Space: {config['search_space']}")

    print("=" * 50)

    # Create and run searcher
    searcher = LLMArchitectureSearcher(args.seed, config)
    searcher.run_search()


if __name__ == "__main__":
    main()