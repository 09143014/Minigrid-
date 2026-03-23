import argparse
import subprocess
import time
import os
import re
import numpy as np
from datetime import datetime
import shutil


def parse_args():
    parser = argparse.ArgumentParser(description="Main script for training and evaluating RL agents")

    # Shared parameters
    parser.add_argument("--env", required=True, help="name of the environment (REQUIRED)")
    parser.add_argument("--model", required=True, help="name of the model (REQUIRED)")
    parser.add_argument("--procs", type=int, default=16, help="number of processes (default: 16)")
    parser.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")
    parser.add_argument("--method", default="baseline", help="method name (default: baseline)")
    parser.add_argument("--exp_time", default=None, help="experiment time (default: current time)")
    parser.add_argument("--memory", action="store_true", default=False, help="add a LSTM to the model")
    parser.add_argument("--text", action="store_true", default=False, help="add a GRU to the model")

    parser.add_argument("--fi", action="store_true", default=False,
                        help="record feature information when training")
    # Train parameters
    parser.add_argument("--algo", default="ppo", help="algorithm to use: a2c | ppo (default: ppo)")
    parser.add_argument("--log-interval", type=int, default=1, help="number of updates between two logs (default: 1)")
    parser.add_argument("--save-interval", type=int, default=10,
                        help="number of updates between two saves (default: 10)")
    parser.add_argument("--frames", type=int, default=10 ** 7, help="number of frames of training (default: 1e7)")
    parser.add_argument("--epochs", type=int, default=4, help="number of epochs for PPO (default: 4)")
    parser.add_argument("--batch-size", type=int, default=256, help="batch size for PPO (default: 256)")
    parser.add_argument("--frames-per-proc", type=int, default=None, help="number of frames per process before update")
    parser.add_argument("--discount", type=float, default=0.99, help="discount factor (default: 0.99)")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate (default: 0.001)")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="lambda coefficient in GAE formula (default: 0.95)")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="entropy term coefficient (default: 0.01)")
    parser.add_argument("--value-loss-coef", type=float, default=0.5, help="value loss term coefficient (default: 0.5)")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="maximum norm of gradient (default: 0.5)")
    parser.add_argument("--optim-eps", type=float, default=1e-8,
                        help="Adam and RMSprop optimizer epsilon (default: 1e-8)")
    parser.add_argument("--optim-alpha", type=float, default=0.99, help="RMSprop optimizer alpha (default: 0.99)")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="clipping epsilon for PPO (default: 0.2)")
    parser.add_argument("--recurrence", type=int, default=1, help="number of time-steps gradient is backpropagated")

    # Eval parameters
    parser.add_argument("--episodes", type=int, default=100, help="number of episodes of evaluation (default: 100)")
    parser.add_argument("--argmax", action="store_true", default=False,
                        help="action with highest probability is selected")
    parser.add_argument("--worst-episodes-to-show", type=int, default=10, help="how many worst episodes to show")

    # Encoder parameters from model.py
    parser.add_argument("--kernel-size", type=int, default=2, choices=[1, 2],
                        help="Image encoder kernel size (default: 2)")
    parser.add_argument("--conv-depth", type=int, default=3, choices=[2, 3, 4, 5],
                        help="Convolutional layers depth (default: 3)")
    parser.add_argument("--first-channel", type=int, default=16, choices=[8, 16, 32, 64],
                        help="First convolutional channel size (default: 16)")
    parser.add_argument("--pooling-layer", type=int, default=1, help="Layer to apply pooling (default: 1)")
    parser.add_argument("--pooling-type", default="max", choices=["max", "avg"], help="Pooling type (default: max)")
    parser.add_argument("--conv-ac", default="sigmoid", choices=["sigmoid", "tanh", "relu", "elu"],
                        help="Activation for conv layers (default: sigmoid)")
    parser.add_argument("--word-embedding-size", type=int, default=32, choices=[16, 32, 64, 128],
                        help="Word embedding size (default: 32)")
    parser.add_argument("--text-embedding-size", type=int, default=128, choices=[64, 128, 256, 512],
                        help="Text embedding size (default: 128)")
    parser.add_argument("--text-depth", type=int, default=1, choices=[1, 2, 3, 4],
                        help="Text encoder depth (default: 1)")
    parser.add_argument("--dropout", type=float, default=0.0, choices=[0.0, 0.1, 0.2, 0.3],
                        help="Dropout rate (default: 0.0)")
    parser.add_argument("--fusion-mode", default="cat", choices=["cat", "add", "gate", "bilinear"],
                        help="Fusion mode (default: cat)")
    parser.add_argument("--embedding-size", type=int, default=128, choices=[128, 256, 512, 1024],
                        help="Embedding size for fusion (default: 128)")
    parser.add_argument("--fusion-ac", default="sigmoid", choices=["sigmoid", "tanh", "relu", "elu"],
                        help="Activation for fusion (default: sigmoid)")
    parser.add_argument("--hidden-size", type=int, default=64, choices=[32, 64, 128, 256],
                        help="Hidden size for bilinear fusion (default: 64)")

    return parser.parse_args()


def get_storage_dir(model_name, algo, method, exp_time):
    """Get the storage directory based on model name, method and experiment time"""
    if "RL_STORAGE" in os.environ:
        base_dir = os.environ["RL_STORAGE"]
    else:
        base_dir = "storage"
    storage_dir = os.path.join(base_dir, model_name, algo, method, exp_time)
    log_dir = f"{base_dir}\\\{model_name}\\\{algo}\\\{method}\\\{exp_time}"
    print(f"log_dir: {log_dir}")
    return storage_dir, log_dir


def run_training(args, storage_dir, log_dir):
    """Run the training process"""
    # Set environment variable for storage directory
    env = os.environ.copy()
    env["RL_STORAGE"] = os.path.dirname(storage_dir)

    # Build training command
    cmd = [
        "python", "-m", "scripts.train",
        "--log-dir", log_dir,
        "--algo", args.algo,
        "--env", args.env,
        "--model", os.path.basename(storage_dir),
        "--seed", str(args.seed),
        "--log-interval", str(args.log_interval),
        "--save-interval", str(args.save_interval),
        "--procs", str(args.procs),
        "--frames", str(args.frames),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--discount", str(args.discount),
        "--lr", str(args.lr),
        "--gae-lambda", str(args.gae_lambda),
        "--entropy-coef", str(args.entropy_coef),
        "--value-loss-coef", str(args.value_loss_coef),
        "--max-grad-norm", str(args.max_grad_norm),
        "--optim-eps", str(args.optim_eps),
        "--optim-alpha", str(args.optim_alpha),
        "--clip-eps", str(args.clip_eps),
        "--recurrence", str(args.recurrence),
        "--kernel-size", str(args.kernel_size),
        "--conv-depth", str(args.conv_depth),
        "--first-channel", str(args.first_channel),
        "--pooling-layer", str(args.pooling_layer),
        "--pooling-type", str(args.pooling_type),
        "--conv-ac", str(args.conv_ac),
        "--word-embedding-size", str(args.word_embedding_size),
        "--text-embedding-size", str(args.text_embedding_size),
        "--text-depth", str(args.text_depth),
        "--dropout", str(args.dropout),
        "--fusion-mode", str(args.fusion_mode),
        "--embedding-size", str(args.embedding_size),
        "--fusion-ac", str(args.fusion_ac),
        "--hidden-size", str(args.hidden_size),
    ]

    if args.frames_per_proc is not None:
        cmd.extend(["--frames-per-proc", str(args.frames_per_proc)])
    if args.text:
        cmd.append("--text")
    if args.memory:
        cmd.append("--memory")
    if args.fi:
        cmd.append("--fi")

    print(f"Running training command: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)

    # Save training logs
    with open(os.path.join(storage_dir, "train_logs.txt"), "w") as f:
        f.write(result.stdout)
        f.write("\n\nError output:\n")
        f.write(result.stderr)

    return result.returncode


def run_evaluation(args, storage_dir):
    """Run the evaluation process"""
    # Set environment variable for storage directory
    env = os.environ.copy()
    env["RL_STORAGE"] = os.path.dirname(storage_dir)

    # Build evaluation command
    cmd = [
        "python", "-m", "scripts.evaluate",
        "--env", args.env,
        "--model", os.path.basename(storage_dir),
        "--episodes", str(args.episodes),
        "--seed", str(args.seed + 1),  # Evaluate with train seed + 1
        "--procs", str(args.procs),
        "--worst-episodes-to-show", str(args.worst_episodes_to_show),
        "--kernel-size", str(args.kernel_size),
        "--conv-depth", str(args.conv_depth),
        "--first-channel", str(args.first_channel),
        "--pooling-layer", str(args.pooling_layer),
        "--pooling-type", str(args.pooling_type),
        "--conv-ac", str(args.conv_ac),
        "--word-embedding-size", str(args.word_embedding_size),
        "--text-embedding-size", str(args.text_embedding_size),
        "--text-depth", str(args.text_depth),
        "--dropout", str(args.dropout),
        "--fusion-mode", str(args.fusion_mode),
        "--embedding-size", str(args.embedding_size),
        "--fusion-ac", str(args.fusion_ac),
        "--hidden-size", str(args.hidden_size),
    ]

    if args.argmax:
        cmd.append("--argmax")
    if args.memory:
        cmd.append("--memory")
    if args.text:
        cmd.append("--text")

    print(f"Running evaluation command: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)

    # Save evaluation logs
    with open(os.path.join(storage_dir, "eval_logs.txt"), "w") as f:
        f.write(result.stdout)
        f.write("\n\nError output:\n")
        f.write(result.stderr)

    return result.stdout


def parse_train_results(train_logs_path):
    """Parse training results to get last 10 rR mean values"""
    with open(train_logs_path, "r") as f:
        logs = f.readlines()

    rR_means = []
    for line in logs:
        if "rR:μσmM" in line:
            # Extract the mean value (first value after rR:μσmM)
            match = re.search(r"rR:μσmM ([\d\-\.]+) [\d\-\.]+ [\d\-\.]+ [\d\-\.]+", line)
            if match:
                rR_means.append(float(match.group(1)))

    # Get last 10 values and compute their mean
    if len(rR_means) >= 10:
        last_10 = rR_means[-10:]
        return np.mean(last_10)
    elif rR_means:
        return np.mean(rR_means)
    else:
        return None


def parse_eval_results(eval_output):
    """Parse evaluation results to get R and F values"""
    for line in eval_output.split("\n"):
        if "F " in line and "FPS" in line and "D " in line and "R:μσmM" in line:
            # Extract F values
            f_match = re.search(r"F:μσmM ([\d\-\.]+) ([\d\-\.]+) ([\d\-\.]+) ([\d\-\.]+)", line)
            # Extract R values
            r_match = re.search(r"R:μσmM ([\d\-\.]+) ([\d\-\.]+) ([\d\-\.]+) ([\d\-\.]+)", line)

            if f_match and r_match:
                return {
                    "R": {
                        "mean": float(r_match.group(1)),
                        "std": float(r_match.group(2)),
                        "min": float(r_match.group(3)),
                        "max": float(r_match.group(4))
                    },
                    "F": {
                        "mean": float(f_match.group(1)),
                        "std": float(f_match.group(2)),
                        "min": float(f_match.group(3)),
                        "max": float(f_match.group(4))
                    }}
    return None


def main():
    args = parse_args()

    # Set experiment time if not provided
    if args.exp_time is None:
        args.exp_time = datetime.now().strftime("%y-%m-%d-%H-%M-%S")

    # Create storage directory
    storage_dir, log_dir = get_storage_dir(args.model, args.algo, args.method, args.exp_time)
    os.makedirs(storage_dir, exist_ok=True)

    # Save arguments
    with open(os.path.join(storage_dir, "args.txt"), "w") as f:
        f.write(str(args))

    # Run training
    train_exit_code = run_training(args, storage_dir, log_dir)
    if train_exit_code != 0:
        print(f"Training failed with exit code {train_exit_code}")
        return

    # Run evaluation
    eval_output = run_evaluation(args, storage_dir)

    # Parse results
    train_logs_path = os.path.join(storage_dir, "train_logs.txt")
    train_rR_mean = parse_train_results(train_logs_path)
    eval_results = parse_eval_results(eval_output)

    # Save summary results
    with open(os.path.join(storage_dir, "summary.txt"), "w") as f:
        f.write("Experiment Summary\n")
        f.write("==================\n\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Method: {args.method}\n")
        f.write(f"Experiment Time: {args.exp_time}\n")
        f.write(f"Environment: {args.env}\n\n")

        f.write("Training Results:\n")
        if train_rR_mean is not None:
            # Mean of last 10 rR means
            f.write(f"  Rehshaped return (rR): {train_rR_mean:.4f}\n")
        else:
            f.write("  Could not parse training results\n")

        f.write("\nEvaluation Results:\n")
        if eval_results:
            f.write(f"  Return (R):\n")
            f.write(f"    Mean: {eval_results['R']['mean']:.4f}\n")
            f.write(f"    Std: {eval_results['R']['std']:.4f}\n")
            f.write(f"    Min: {eval_results['R']['min']:.4f}\n")
            f.write(f"    Max: {eval_results['R']['max']:.4f}\n")

            f.write(f"  Frames per episode (F):\n")
            f.write(f"    Mean: {eval_results['F']['mean']:.4f}\n")
            f.write(f"    Std: {eval_results['F']['std']:.4f}\n")
            f.write(f"    Min: {eval_results['F']['min']:.4f}\n")
            f.write(f"    Max: {eval_results['F']['max']:.4f}\n")
        else:
            f.write("  Could not parse evaluation results\n")


if __name__ == "__main__":
    main()