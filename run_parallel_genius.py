import subprocess
import time
import os
from datetime import datetime
from multiprocessing import Process

def run_genius_search(seed):
    """Single genius search"""
    current_time = datetime.now().strftime("%y-%m-%d-%H-%M-%S")

    model = 'GoToDoor'
    algo = 'ppo'
    gn = "2"

    cmd = ["python", "run_genius_search.py",
           "--seed", str(int(seed)),
           "--env", 'MiniGrid-GoToDoor-5x5-v0',
           "--model", model,
           "--algo", algo,
           "--text",
           "--frames", "20000",
           "--in", gn,
           ]

    setting_parts = []

    exp_time = f"g{gn}/rd{int(seed)}"

    print(f"Starting genius search with seed {seed}: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    storage_dir = os.path.join("storage", model, algo, "genius", exp_time)
    os.makedirs(storage_dir, exist_ok=True)

    with open(os.path.join(storage_dir, "parallel_genius_logs.txt"), "w") as f:
        f.write(f"Command: {' '.join(cmd)}\n\n")
        f.write("Output:\n")
        f.write(result.stdout)
        f.write("\nError output:\n")
        f.write(result.stderr)

    print(f"GENIUS search with seed {seed} completed")


def main():

    # seeds = [1, 2, 3, 4]
    seeds = [1, 2]

    processes = []
    for seed in seeds:
        p = Process(target=run_genius_search, args=(seed,))
        p.start()
        processes.append(p)
        time.sleep(1)

    for p in processes:
        p.join()

    print("All genius search experiments completed")


if __name__ == "__main__":
    main()