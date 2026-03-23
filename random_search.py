import argparse
import random
import os
import subprocess
import json
from datetime import datetime
from itertools import product
import dataclasses

from utils.search_space import sample_architectures_random
from result_extractor import extract_results_from_directory

def parse_args():
    # Parameters for random search
    parser = argparse.ArgumentParser(description="Random search for architecture hyperparameters")
    parser.add_argument("--seed", type=int, required=True, help="Random seed for search")
    parser.add_argument("--candidates", type=int, required=True, help="Number of candidates to sample")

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


def arch_to_args(arch, base_args):
    """Get args for main.py"""
    args = [
        "--env", base_args.env,
        "--model", base_args.model,
        "--method", "random",
        "--seed", str(base_args.seed),
        "--procs", str(base_args.procs),
        "--algo", base_args.algo,
        "--log-interval", str(base_args.log_interval),
        "--save-interval", str(base_args.save_interval),
        "--frames", str(base_args.frames),
        "--epochs", str(base_args.epochs),
        "--batch-size", str(base_args.batch_size),
        "--discount", str(base_args.discount),
        "--lr", str(base_args.lr),
        "--gae-lambda", str(base_args.gae_lambda),
        "--entropy-coef", str(base_args.entropy_coef),
        "--value-loss-coef", str(base_args.value_loss_coef),
        "--max-grad-norm", str(base_args.max_grad_norm),
        "--optim-eps", str(base_args.optim_eps),
        "--optim-alpha", str(base_args.optim_alpha),
        "--clip-eps", str(base_args.clip_eps),
        "--recurrence", str(base_args.recurrence),
        "--episodes", str(base_args.episodes),
        "--worst-episodes-to-show", str(base_args.worst_episodes_to_show),

        # Architecture parameters
        "--kernel-size", str(arch.kernel_size),
        "--conv-depth", str(arch.conv_depth),
        "--first-channel", str(arch.first_channel),
        "--pooling-layer", str(arch.pooling_layer),
        "--pooling-type", arch.pooling_type,
        "--conv-ac", arch.conv_ac,
        "--word-embedding-size", str(arch.word_embedding_size),
        "--text-embedding-size", str(arch.text_embedding_size),
        "--text-depth", str(arch.text_depth),
        "--dropout", str(arch.dropout),
        "--fusion-mode", arch.fusion_mode,
        "--embedding-size", str(arch.embedding_size),
        "--fusion-ac", arch.fusion_ac,
        "--hidden-size", str(arch.hidden_size),
    ]

    if base_args.frames_per_proc is not None:
        args.extend(["--frames-per-proc", str(base_args.frames_per_proc)])
    if base_args.text:
        args.append("--text")
    if base_args.memory:
        args.append("--memory")
    if base_args.argmax:
        args.append("--argmax")

    return args


def run_main_with_arch(seed, arch, base_args, exp_time):
    """Run main.py to evaluate candidate architecture"""

    # arch_exp_time = f"{seed}/{arch.id}/{exp_time}"
    arch_exp_time = f"rd{seed}/cand{arch.id}"

    cmd = ["python", "main.py"] + arch_to_args(arch, base_args) + ["--exp_time", arch_exp_time]

    print(f"Running architecture {arch.id}: {' '.join(cmd)}")

    # Run
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Extract result
    storage_dir = os.path.join("storage", base_args.model, base_args.algo, "random", arch_exp_time)
    # eval_logs_path = os.path.join(storage_dir, "eval_logs.txt")

    try:

        metrics = extract_results_from_directory(storage_dir, fi_mode=False)
        return metrics['R']

    except Exception as e:
        print(f"Error parsing results for architecture {arch.id}: {e}")
        return None

    return None


def get_storage_dir(model_name, algo, method, seed, exp_time):
    if "RL_STORAGE" in os.environ:
        base_dir = os.environ["RL_STORAGE"]
    else:
        base_dir = "storage"
    # return os.path.join(base_dir, model_name, method, seed, exp_time)
    return os.path.join(base_dir, model_name, algo, method, f"rd{seed}")


def main():
    args = parse_args()

    exp_time = datetime.now().strftime("%y-%m-%d-%H-%M-%S")

    # Sampling candidates
    sampled_architectures = sample_architectures_random(args.candidates, args.seed)
    print(f"Generated {len(sampled_architectures)} candidate architectures")

    # Run and record
    results = []
    best_return = -float("inf")
    best_arch = None

    for arch in sampled_architectures:
        mean_return = run_main_with_arch(args.seed, arch, args, exp_time)

        if mean_return is not None:
            results.append({
                "architecture": arch,
                "mean_return": mean_return,
                "timestamp": datetime.now().strftime("%y-%m-%d-%H-%M-%S")
            })

            # Update result
            if mean_return > best_return:
                best_return = mean_return
                best_arch = arch
                print(f"New best return: {best_return} with architecture {arch.id}")

    # Save results
    storage_dir = get_storage_dir(args.model, args.algo, "random", args.seed, exp_time)
    os.makedirs(storage_dir, exist_ok=True)

    results_file = os.path.join(storage_dir, "search_results.json")
    with open(results_file, "w") as f:
        processed_results = [
            {
                "architecture": dataclasses.asdict(item["architecture"]),
                "mean_return": item["mean_return"],
                "timestamp": item["timestamp"]
            }
            for item in results
        ]
        json.dump({
            "timestamp": exp_time,
            "seed": args.seed,
            "candidates": args.candidates,
            "results": processed_results,
            "best_architecture": dataclasses.asdict(best_arch),
            "best_return": best_return
        }, f, indent=2)

    print(f"Random search completed. Results saved to {results_file}")
    print(f"Best return: {best_return} with architecture {best_arch.id if best_arch else 'N/A'}")


if __name__ == "__main__":
    main()