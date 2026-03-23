import subprocess
import time
import os
from datetime import datetime
from multiprocessing import Process

def run_pepnas_search(seed):
    """Single pepnas search"""
    current_time = datetime.now().strftime("%y-%m-%d-%H-%M-%S")
    cn = 2
    gn = 2
    exp_time = f"c{cn}_g{gn}/rd{seed}"

    model = 'GoToDoor'
    algo = "ppo"

    cmd = ["python", "run_pepnas_search.py",
           "--seed", str(seed),
           "--candidates", str(cn),
           "--generations", str(gn),
           "--env", 'MiniGrid-GoToDoor-5x5-v0',
           "--model", model,
           "--algo", algo,
           "--text",
           "--frames", "20000",]

    print(f"Starting pepnas search with seed {seed}: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    storage_dir = os.path.join("storage", model, algo, "pepnas", exp_time)
    os.makedirs(storage_dir, exist_ok=True)

    with open(os.path.join(storage_dir, "parallel_pepnas_logs.txt"), "w") as f:
        f.write(f"Command: {' '.join(cmd)}\n\n")
        f.write("Output:\n")
        f.write(result.stdout)
        f.write("\nError output:\n")
        f.write(result.stderr)

    print(f"PEPNAS search with seed {seed} completed")


def main():

    # seeds = [1, 2, 3, 4]
    seeds = [1, 2]

    processes = []
    for seed in seeds:
        p = Process(target=run_pepnas_search, args=(seed,))
        p.start()
        processes.append(p)
        time.sleep(1)

    for p in processes:
        p.join()

    print("All pepnas search experiments completed")


if __name__ == "__main__":
    main()