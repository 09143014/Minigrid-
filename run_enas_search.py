import argparse
import os
import sys
from pathlib import Path
import time
import json
import torch

import sys
import io

sys.path.append(str(Path(__file__).parent))
from enas.trainer import ENASTrainer
from enas.search_space import TransformerSearchSpace
from enas.interface import OptimizedPPOEnvironmentInterface
from enas.exporter import ArchitectureExporter

ENAS_CONFIG = {
    'controller_dim': 128,
    'controller_lr': 3.5e-4,
    'entropy_coeff': 1e-4,
    'baseline_decay': 0.95,
    'checkpoint_frequency': 5,
    'eval_episodes': 5,
    'frames': '',
    'model': '',
}


def main():
    parser = argparse.ArgumentParser(description='ENAS Architecture Search for PPO Traffic Control')
    parser.add_argument('--generations', type=int, default=10,
                        help='Number of search generations')
    parser.add_argument('--candidates', type=int, default=5,
                        help='Candidates per generation')
    parser.add_argument('--metric', type=str, default='return',
                        choices=['return', 'frames'],
                        help='Performance metric to optimize')
    parser.add_argument('--seed', type=int, default=42,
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

    args = parser.parse_args()

    print("ENAS Architecture Search for PPO Traffic Control")
    print("=" * 60)


    candidates_str = f"c{args.candidates}"
    generations_str = f"g{args.generations}"

    rd_str = f"rd{int(args.seed)}"

    model = args.model
    algo = args.algo


    base_output_dir = f"storage/{model}/{algo}/enas/{candidates_str}_{generations_str}/{rd_str}"
    # base_output_dir = Path("results") / "enas" / cav_str / f"{candidates_str}_{generations_str}" / rd_str
    Path(base_output_dir).mkdir(parents=True, exist_ok=True)
    # ==================================================================

    config = {
        'controller_dim': 128,
        'controller_lr': 3.5e-4,
        'entropy_coeff': 1e-4,
        'baseline_decay': 0.95,
        'checkpoint_frequency': 5,
        'eval_episodes': 5,

        'seed': args.seed,

        'num_generations': args.generations,
        'candidates_per_generation': args.candidates,
        'performance_metric': args.metric,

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



    print(f"Search Configuration:")
    print(f"   Generations: {config['num_generations']}")
    print(f"   Candidates per generation: {config['candidates_per_generation']}")
    print(f"   Optimization metric: {config['performance_metric']}")
    print(f"   Estimated GPU time: ~{config['num_generations'] * config['candidates_per_generation'] * 0.5} GPU-hours")
    print()

    try:

        print(" Setting up PPO interface...")
        ppo_interface = OptimizedPPOEnvironmentInterface(
            rd=args.seed,
            cn=args.candidates,
            gn=args.generations,
            config=config,
            max_temp_dirs=3,
            cleanup_threshold_gb=1.0,
            base_dir=base_output_dir,
            # temp_base_dir=f"{base_output_dir}/temp"
        )

        search_space = TransformerSearchSpace(args.seed)

        trainer = ENASTrainer(
            rd=args.seed,
            environment_interface=ppo_interface,
            search_space=search_space,
            config=config,
            base_output_dir=base_output_dir
        )

        start_time = time.time()
        print(f"Starting architecture search...")
        best_architecture = trainer.search()
        search_time = (time.time() - start_time) / 60

        print(f"\nSearch Complete!")
        print(f"  Total time: {search_time:.1f} minutes")
        print(f" Best reward: {trainer.best_reward:.4f}")
        print(f"  Total GPU hours: {trainer.total_gpu_hours:.2f}")
        print(f"  Best architecture: {best_architecture}")

        print(f"\n Exporting architecture...")
        # exporter = ArchitectureExporter()
        exporter = ArchitectureExporter(config=config, output_dir=base_output_dir)
        output_files = exporter.export_architecture(
            architecture=best_architecture,
            performance_data={
                'best_reward': trainer.best_reward,
                'search_time': search_time,
                'generations': len(trainer.generation_history),
                'total_candidates': len(trainer.generation_history) * config['candidates_per_generation'],
                'gpu_hours': trainer.total_gpu_hours,
                'ttp_mode': True,
                'metric': config['performance_metric'],
            },
            # output_dir="./results/enas/"
            output_dir=base_output_dir
        )

        # _generate_ttp_run_script(args.rd, best_architecture, config, trainer.best_reward, base_output_dir)

        print(f" ENAS Search Complete!")
        print(f" Architecture report: {output_files['txt_file']}")


    except Exception as e:
        print(f" Error during ENAS search: {e}")
        import traceback
        traceback.print_exc()


def _generate_ttp_run_script(rd, architecture, config, best_reward, base_output_dir):
    script_content = f"""#!/bin/bash

# ENAS Discovered Architecture
# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
# Best Reward: {best_reward:.4f}
# Metric: {config['performance_metric']}

python main.py \\
   --env {config.get('env')} \\
    --model {config.get('model')} \\
    --procs {config.get('procs')} \\
    --algo {config.get('algo')} \\
    --log-interval {config.get('log_interval')} \\
    --save-interval {config.get('save_interval')} \\
    --epochs {config.get('epochs')} \\
    --batch-size {config.get('batch_size')} \\
    --discount {config.get('discount')} \\
    --lr {config.get('lr')} \\
    --gae-lambda {config.get('gae_lambda')} \\
    --entropy-coef {config.get('entropy_coef')} \\
    --value-loss-coef {config.get('value_loss_coef')} \\
    --max-grad-norm {config.get('max_grad_norm')} \\
    --optim-eps {config.get('optim_eps')} \\
    --optim-alpha {config.get('optim_alpha')} \\
    --clip-eps {config.get('clip_eps')} \\
    --recurrence {config.get('recurrence')} \\
    --worst-episodes-to-show {config.get('worst_episodes_to_show')} \\ 
    --method enas \\
    --exp_time $(date +%Y%m%d%H%M%S) \\
    --seed {int(rd)}
    --frames {config.get('frames', 1000000)} \\
    --episodes {config.get('episodes', 100)} \\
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

    # script_path = Path("run_enas_discovered_ttp.sh")
    script_path = f"{base_output_dir}/run_enas_discovered_ttp.sh"
    with open(script_path, "w") as f:
        f.write(script_content)

    os.chmod(script_path, 0o755)
    print(f" Run script generated: {script_path}")


if __name__ == "__main__":
    main()