"""Generate the dataset variants for E3 (regime map) and E7 (scaling) with the SAME generator.

Only the composition changes (novice share, tacit share, team size); every effect, noise level and
assumption is identical to the released dataset. Each variant also gets its own free-text requests.
Output: data/variants/<name>/{smm_task_performance.csv, generation_params.json, task_requests.csv}

  python experiments/make_variants.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "generator" / "generate_dataset.py"
REQ = ROOT / "data" / "generator" / "generate_requests.py"
NOVICE = [0.15, 0.40, 0.65]
TACIT = [0.15, 0.40, 0.65]
TEAM_SIZES = [50, 100, 200]            # 20 = the released dataset


def variants():
    for nov in NOVICE:
        for tac in TACIT:
            yield f"e3_nov{nov:.2f}_tac{tac:.2f}", ["--novice-share", str(nov), "--tacit-share", str(tac)]
    for n in TEAM_SIZES:
        yield f"e7_n{n}", ["--n-workers", str(n)]


def main():
    for name, args in variants():
        d = ROOT / "data" / "variants" / name
        d.mkdir(parents=True, exist_ok=True)
        data = d / "smm_task_performance.csv"
        subprocess.run([sys.executable, str(GEN), "--seed", "2026", "--out", str(data), *args], check=True)
        subprocess.run([sys.executable, str(REQ), "--seed", "2026", "--data", str(data),
                        "--out", str(d / "task_requests.csv")], check=True)
        print("ok", name)


if __name__ == "__main__":
    main()
