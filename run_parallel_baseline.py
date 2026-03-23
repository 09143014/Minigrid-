import subprocess
import time
import os
from datetime import datetime
from multiprocessing import Process


def run_experiment(seed):
    """Run a single experiment with a given seed"""
    current_time = datetime.now().strftime("%y-%m-%d-%H-%M-%S")
    exp_time = f"{seed}/{current_time}"

    model = 'GoToDoor'
    # Build command
    cmd = [
        "python", "main.py",
        "--env", 'MiniGrid-GoToDoor-5x5-v0',
        "--model", model,
        "--seed", str(seed),
        "--method", "baseline",
        "--exp_time", exp_time,
        "--text",
        "--algo", "ppo",
        "--frames", "40000",
    ]

    print(f"Starting experiment with seed {seed}: {' '.join(cmd)}")

    # Run the command
    result = subprocess.run(cmd, capture_output=True, text=True)

    # Save output
    storage_dir = os.path.join("storage", model, "baseline", exp_time)
    os.makedirs(storage_dir, exist_ok=True)

    with open(os.path.join(storage_dir, "parallel_run_logs.txt"), "w") as f:
        f.write(f"Command: {' '.join(cmd)}\n\n")
        f.write("Output:\n")
        f.write(result.stdout)
        f.write("\nError output:\n")
        f.write(result.stderr)

    print(f"Experiment with seed {seed} completed")


def main():

    # Seeds to use for parallel experiments
    seeds = [1, 2, 3, 4]

    # Start processes for each seed
    processes = []
    for seed in seeds:
        p = Process(target=run_experiment, args=(seed,))
        p.start()
        processes.append(p)
        # Small delay to avoid overlapping initializations
        time.sleep(1)

    # Wait for all processes to complete
    for p in processes:
        p.join()

    print("All experiments completed")


if __name__ == "__main__":
    main()