import subprocess
import time
import os
from datetime import datetime
from multiprocessing import Process

def run_llm_search(seed):
    """Single llm search"""
    current_time = datetime.now().strftime("%y-%m-%d-%H-%M-%S")

    model = 'GoToDoor'
    algo = 'ppo'
    la = "deepseek"
    tv = 0.0
    cn = "1"
    gn = "2"

    ie = True
    ri = True
    fi = True
    smee = False
    sp = False

    cmd = ["python", "llm_architecture_search.py",
           "--seed", str(int(seed)),
           "--env", 'MiniGrid-GoToDoor-5x5-v0',
           "--model", model,
           "--algo", algo,
           "--text",
           "--frames", "20000",
           "--la", la,
           "--tv", str(tv),
           "--cn", cn,
           "--in", gn,
           ]

    if ie:
        cmd.append("--ie")
    if ri:
        cmd.append("--ri")
    if fi:
        cmd.append("--fi")
    if smee:
        cmd.append("--smee")
    if sp:
        cmd.append("--sp")

    setting_parts = []
    if ie:
        setting_parts.append('ie')
    else:
        setting_parts.append('nie')
    if ri:
        setting_parts.append('ri')
    if fi:
        setting_parts.append('fi')
    if smee:
        setting_parts.append('smee')
    if sp:
        setting_parts.append('usp')
    setting_str = '_'.join(setting_parts)

    exp_time = f"{la}/tv{int(round(tv*10))}/c{cn}_g{gn}/{setting_str}/rd{int(seed)}"

    print(f"Starting llm search with seed {seed}: {' '.join(cmd)}")

    result = subprocess.run(cmd, capture_output=True, text=True)

    storage_dir = os.path.join("storage", model, algo, "llm", exp_time)
    os.makedirs(storage_dir, exist_ok=True)

    with open(os.path.join(storage_dir, "parallel_llm_logs.txt"), "w") as f:
        f.write(f"Command: {' '.join(cmd)}\n\n")
        f.write("Output:\n")
        f.write(result.stdout)
        f.write("\nError output:\n")
        f.write(result.stderr)

    print(f"LLM search with seed {seed} completed")


def main():

    # seeds = [1, 2, 3, 4]
    seeds = [1, 2]

    processes = []
    for seed in seeds:
        p = Process(target=run_llm_search, args=(seed,))
        p.start()
        processes.append(p)
        time.sleep(1)

    for p in processes:
        p.join()

    print("All llm search experiments completed")


if __name__ == "__main__":
    main()