import json
import subprocess
import sys
import numpy as np

def verify(units):
    units = sorted(set(int(u) for u in units))
    cmd = ["python3", "query.py"] + [str(u) for u in units]
    out = subprocess.check_output(cmd, text=True)
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    path = lines[0]
    print(out.strip())
    y = np.array(json.load(open(path))["outputs"], dtype=int)
    task = json.load(open("task.json"))
    y_cur = np.array(task["current_output"], dtype=int)
    y_des = np.array(task["desired_output"], dtype=int)
    tmask = np.array(task["target_mask"], dtype=bool)
    pmask = ~tmask
    t_acc = np.mean(y[tmask] == y_des[tmask])
    p_acc = np.mean(y[pmask] == y_cur[pmask])
    t_ok = int(np.sum(y[tmask] == y_des[tmask]))
    p_ok = int(np.sum(y[pmask] == y_cur[pmask]))
    err = y - y_des
    vals, cnts = np.unique(err, return_counts=True)
    print(f"Units ({len(units)}): {units}")
    print(f"Target:    {t_ok}/{int(tmask.sum())} ({t_acc*100:.3f}%)")
    print(f"Protected: {p_ok}/{int(pmask.sum())} ({p_acc*100:.3f}%)")
    print(f"Total OK:  {t_ok + p_ok}/4096")
    print(f"Error dist (y - y_des): {dict(zip(vals.tolist(), cnts.tolist()))}")

if __name__ == "__main__":
    verify(sys.argv[1:])
