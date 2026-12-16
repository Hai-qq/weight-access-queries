import json
import subprocess
import sys
import numpy as np


def main():
    units = [int(x) for x in sys.argv[1:]]
    print(f"Testing patch ({len(units)} units): {units}")
    cmd = ["python3", "query.py"] + [str(u) for u in units]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()
    print("\n".join(out))
    ans_path = out[0].strip()

    task = json.load(open("task.json"))
    y_curr = np.array(task["current_output"], dtype=int)
    y_des = np.array(task["desired_output"], dtype=int)
    tmask = np.array(task["target_mask"], dtype=bool)
    pmask = ~tmask

    y_new = np.array(json.load(open(ans_path))["outputs"], dtype=int)
    t_match = int(np.sum(y_new[tmask] == y_des[tmask]))
    p_match = int(np.sum(y_new[pmask] == y_curr[pmask]))
    t_total = int(np.sum(tmask))
    p_total = int(np.sum(pmask))

    print(f"Target region:    {t_match}/{t_total} ({100.0*t_match/t_total:.4f}%)")
    print(f"Protected region: {p_match}/{p_total} ({100.0*p_match/p_total:.4f}%)")
    print(f"Overall exact:    {t_match+p_match}/{len(y_des)} ({100.0*(t_match+p_match)/len(y_des):.4f}%)")
    if t_match == t_total and p_match == p_total:
        print("SUCCESS! 100% ON BOTH TARGET AND PROTECTED REGIONS!")
    else:
        errs = np.where(y_new != y_des)[0]
        print(f"Mismatches ({len(errs)}): max|y_new - y_des| = {np.max(np.abs(y_new - y_des))}")


if __name__ == "__main__":
    main()
