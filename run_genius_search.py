import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


class GENIUSResultsHandler:
    """Handle results storage and analysis for GENIUS search"""

    def _store_iteration_results(self, architecture: Dict[str, Any], results: Dict[str, Any],
                                 llm_response: str, iteration: int = None):
        """Store results for current iteration including SMEE results and GPU time"""
        if iteration is None:
            iteration = self.current_iteration

        # Calculate iteration GPU time
        iteration_gpu_time = results.get('gpu_time', 0.0)

        total_iteration_gpu_time = iteration_gpu_time

        iteration_data = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "architecture": architecture,
            "results": results,
            "llm_response": llm_response,
            "search_time_minutes": (time.time() - self.search_start_time) / 60,
            "gpu_time_seconds": total_iteration_gpu_time,
            "main_experiment_gpu_time": iteration_gpu_time,
        }

        self.experiment_results.append(iteration_data)

        # Save to file
        with open(self.results_file, 'w') as f:
            json.dump(self.experiment_results, f, indent=2)

        print(f"Iteration {iteration} results stored")
        print(
            f" Iteration GPU time: {total_iteration_gpu_time:.2f}s (Main: {iteration_gpu_time:.2f}s)")
        print(f" Total accumulated GPU time: {self.total_gpu_time:.2f}s")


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
# GENIUS Discovered Best Architecture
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
    --method genius \\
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
        best_script = self.exp_dir / "best_architecture_ttp.sh"
        with open(best_script, 'w', encoding='utf-8') as f:
            f.write(summary)
        # log_file = best_script
        # log_content = summary
        # success = SafeFileWriter.safe_write(log_file, log_content, mode='w', encoding='utf-8')
        # if success:
        #     print(f"Txt data saved to: {log_file}")
        # else:
        #     print(f"Failed to save txt data to: {log_file}")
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
                "llm_agent": "gpt4",
                "best_performance": best_result['results'],
                "gpu_available": self.gpu_available,
                "frames": self.config.get('frames', 10000000),
                "episodes": self.config.get('episodes', 100),
            },
            "best_architecture": best_result['architecture'],
            "gpu_usage_breakdown": self._get_gpu_usage_breakdown(),
            "all_results": self.experiment_results
        }
        summary_file = self.exp_dir / "final_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_summary, f, indent=2)
        # 转换为JSON格式并缩进
        # config_path = summary_file
        # config_json = json.dumps(detailed_summary, indent=2)
        # # 使用安全写入工具
        # success = SafeFileWriter.safe_write(str(config_path), config_json, mode='w', encoding='utf-8')
        # if success:
        #     print(f"Json data saved to: {config_path}")
        # else:
        #     print(f"Failed to save json data to: {config_path}")

        print(f" Best architecture found:")
        print(f" Performance: {best_result['results']}")
        print(f"  Architecture: {best_result['architecture']}")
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

        return "\n".join(summary_lines)

    def _get_gpu_usage_breakdown(self) -> Dict[str, float]:
        """Get detailed GPU usage breakdown"""
        breakdown = {
            "main_experiments": 0.0,
            "baseline_experiment": 0.0,
            "by_iteration": []
        }

        for result in self.experiment_results:
            iteration_data = {
                "iteration": result.get("iteration", 0),
                "main_gpu_time": result.get("main_experiment_gpu_time", 0.0),
                "total_gpu_time": result.get("gpu_time_seconds", 0.0)
            }
            breakdown["by_iteration"].append(iteration_data)

            if result.get("iteration", 0) == 0:  # Baseline
                breakdown["baseline_experiment"] += iteration_data["total_gpu_time"]
            else:
                breakdown["main_experiments"] += iteration_data["main_gpu_time"]

        return breakdown


# Combine all classes into the main GENIUSArchitectureSearcher
from genius.genius_search_base import GENIUSArchitectureSearcher as BaseSearcher, load_checkpoint, parse_arguments, \
    validate_arguments
from genius.genius_search_core import GENIUSSearchCore
from genius.genius_search_conversation import GENIUSConversationHandler


class GENIUSArchitectureSearcher(BaseSearcher, GENIUSSearchCore, GENIUSConversationHandler, GENIUSResultsHandler):
    def __init__(self, rd, config, base_dir, exp_prefix):
        BaseSearcher.__init__(self, rd, config, base_dir, exp_prefix)
        GENIUSSearchCore.__init__(self)
        GENIUSConversationHandler.__init__(self)
        GENIUSResultsHandler.__init__(self)

        self.exp_dir = base_dir
        self.exp_prefix = exp_prefix
        self.results_file = self.exp_dir / "search_results.json"
        self.conversation_file = self.exp_dir / "conversation_log.txt"
        self.gpu_log_file = self.exp_dir / "gpu_usage_log.txt"

def main():
    """Main function"""
    args = parse_arguments()

    # Validate arguments
    if not validate_arguments(args):
        return

    g_value = getattr(args, 'in')
    rd_value = int(args.seed)
    exp_prefix = f"g{g_value}/rd{rd_value}"

    print(f"exp_prefix: {exp_prefix}")

    model = args.model
    algo = args.algo

    base_dir = Path(f"storage/{model}/{algo}/genius/{exp_prefix}")
    base_dir.mkdir(parents=True, exist_ok=True)

    print(f"base_dir: {base_dir}")

    # Handle resume functionality
    if args.resume:

        searcher = load_checkpoint(args.rd, args.resume, base_dir, exp_prefix)
        if searcher:
            searcher.run_search()
        else:
            print("Failed to resume from checkpoint")
        return

    # Convert arguments to config dictionary
    config = {
        'llm_agent': "gpt4",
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
    }

    # Print configuration summary
    print("GENIUS-based Neural Architecture Search")
    print("=" * 50)
    print(" LLM Agent: gpt4")
    print(f" Iterations: {config['iteration_number']}")
    print(f"  Temperature: {config['temperature_value']}")

    print("=" * 50)

    # Create and run searcher
    searcher = GENIUSArchitectureSearcher(args.seed, config, base_dir, exp_prefix)
    searcher.run_search()

if __name__ == "__main__":
    main()