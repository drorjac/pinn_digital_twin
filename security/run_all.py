"""Run the whole worst-case analysis of the distilled rain-map student.

    python -m security.run_all            # quick CPU check (~20 min): few steps, 2-3 epochs
    python -m security.run_all --small    # the reported run (~1.5 h on 8 cores)
    python -m security.run_all --full     # evasion with 25-epoch defenses, 400 steps, PGD-50 x 3 (several hours)

Order: evasion, extraction, poisoning. Results in security/results/. Weights trained here go to security/cache/
(gitignored). Needs FieldSense's multisensor cube for "openmrg" (raintwin.cube) and cache/teacher_openmrg.npz +
cache/ch11_RCP_s*.pt from chapter 11.
"""
import sys
import time

from security import common as C
from security import evasion, extraction, poisoning

if __name__ == "__main__":
    a = sys.argv[1:]
    mode = "full" if "--full" in a else "small" if "--small" in a else "quick"
    t = time.time()
    C.log(f"--- evasion ({mode})"); evasion.run(mode)
    C.log("--- extraction"); extraction.run(quick=mode == "quick")
    C.log("--- poisoning"); poisoning.run(quick=mode == "quick")
    C.log(f"all done in {(time.time() - t) / 60:.1f} min")
