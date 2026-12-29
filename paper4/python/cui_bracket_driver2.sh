#!/bin/sh
# Restart of the alpha = 1.15 semantic-side step of cui_bracket_driver.sh (that driver aborted after the alpha = 1.3 step,
# because its file was edited while it ran; results/cui_refine_lam0.01_a1.3.log was then regenerated from the complete checkpoint).
set -e
cd "$(dirname "$0")"; L=../results
REFINE_BRANCH=sem REFINE_PTS=0.40,0.42,0.44,0.46,0.48,0.50 REFINE_RS=0.018,0.040 REFINE_CK=cui_refine_a1.15sem_M.npz \
  python cui_refine.py 0.01 1.15 > $L/cui_refine_lam0.01_a1.15_sem.log 2>> $L/cui_bracket_progress.log
echo ALL-DONE >> $L/cui_bracket_progress.log
