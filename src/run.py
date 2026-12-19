"""python src/run.py --target T [--channels N] [--origins K] [--vals K] [--rounds R] [--per P] [--out DIR]"""
import argparse, os, time
import numpy as np
import harness as H, models as M
from data import *

def pick(n):
    ch = channel_order()
    if n and n < len(ch): ch = [ch[i] for i in np.sort(np.random.default_rng(0).choice(len(ch), n, replace=False))]
    return ch

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--target", required=True); a.add_argument("--channels", type=int, default=0)
    a.add_argument("--origins", type=int, default=8); a.add_argument("--vals", type=int, default=4); a.add_argument("--rounds", type=int, default=H.ROUNDS)
    a.add_argument("--per", type=int, default=H.PER_ROUND); a.add_argument("--seeds", type=int, default=3); a.add_argument("--out", default="results/parts"); a = a.parse_args()
    os.makedirs(a.out, exist_ok=True); t = time.time()
    p = build_panel(load_events(), pick(a.channels)); h = H.history(p); print("panel+history", round(time.time() - t, 1), "s", flush=True)
    H.run_target(p, h, a.target, M.ALL, H.TEST[:a.origins], H.VAL[-a.vals:], H.Log(f"{a.out}/runs_{a.target}.csv"),
                 a.rounds, a.per, H.SEEDS[:a.seeds], a.out)
    print("total s", round(time.time() - t), flush=True)
