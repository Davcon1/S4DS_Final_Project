"""Reproduce every result in results/ from data/hour.csv.

The analysis scripts in src/ read hour.csv from, and write their outputs to, the folder
they are run from. This runner copies data/hour.csv into results/, runs each step there
in order, saves each step's printed output in results/logs/, removes the copy of hour.csv,
and copies the two figures the paper uses into paper/.

  step       command (run in results/)                    makes
  david      python ../src/david.py                       Table 1, appendix tuning/MAE table, Figure 1
  arush      python ../src/arush.py                       Figure 2 (residuals by hour, inner CV only)
  arush2     python ../src/arush.py secondary             secondary rows: hour-by-lag interactions,
                                                          smearing; errors relative to demand
  bianca     python ../src/bianca.py 6 david_predictions.csv
                                                          secondary rows: no weather
  secondary  python ../src/david_secondary.py             secondary rows: integer hour, seeds,
                                                          out-of-fold smearing, no-weather month counts
  checkpoint python ../src/baseline.py                    July checkpoint only (not run by default)

Usage:  python run_all.py                 every step except checkpoint, in the order above
        python run_all.py bianca secondary   only the steps named (they still run in order)

About 17 minutes on 2 CPU cores. The numbers reproduce exactly only on Linux with the
package versions in requirements.txt (see README.md).
"""

import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC, DATA, RESULTS, PAPER = (os.path.join(ROOT, d) for d in ("src", "data", "results", "paper"))

STEPS = [
    ("david", ["david.py"]),
    ("arush", ["arush.py"]),
    ("arush2", ["arush.py", "secondary"]),
    ("bianca", ["bianca.py", "6", "david_predictions.csv"]),
    ("secondary", ["david_secondary.py"]),
    ("checkpoint", ["baseline.py"]),
]
DEFAULT = [name for name, _ in STEPS if name != "checkpoint"]
PAPER_FIGURES = ["david.png", "arush.png"]


def run(name, args, env):
    """Run one step in results/, echoing its output and saving it to results/logs/<name>.log."""
    cmd = [sys.executable, os.path.join(SRC, args[0])] + args[1:]
    log_path = os.path.join(RESULTS, "logs", name + ".log")
    print("\n=== %s: %s" % (name, " ".join(["python", "../src/" + args[0]] + args[1:])), flush=True)
    started = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=RESULTS, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
    if proc.returncode != 0:
        raise SystemExit("step %s failed (exit code %d); see %s" % (name, proc.returncode, log_path))
    print("=== %s done in %.0f s" % (name, time.time() - started), flush=True)


def main(requested):
    unknown = [n for n in requested if n not in dict(STEPS)]
    if unknown:
        raise SystemExit("unknown step(s): %s. Steps: %s" % (", ".join(unknown), ", ".join(n for n, _ in STEPS)))
    chosen = [(n, a) for n, a in STEPS if n in (requested or DEFAULT)]

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    env.pop("PYTHONPATH", None)
    os.makedirs(os.path.join(RESULTS, "logs"), exist_ok=True)
    data_copy = os.path.join(RESULTS, "hour.csv")
    shutil.copyfile(os.path.join(DATA, "hour.csv"), data_copy)
    try:
        for name, args in chosen:
            run(name, args, env)
    finally:
        os.remove(data_copy)

    for fig in PAPER_FIGURES:
        if os.path.exists(os.path.join(RESULTS, fig)):
            shutil.copyfile(os.path.join(RESULTS, fig), os.path.join(PAPER, fig))
    print("\nAll done. Outputs are in results/, logs in results/logs/, and %s were copied to paper/."
          % " and ".join(PAPER_FIGURES))


if __name__ == "__main__":
    main(sys.argv[1:])
