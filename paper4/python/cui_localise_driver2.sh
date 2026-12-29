#!/bin/sh
# Re-tabulation of the seed-14 point set of cui_localise.py after the worker-initialisation fix (the first table,
# cui_localise_M_bad.npz, held the cui_regions points under wrong labels; its log is results/cui_localise_lam0.01_bad.log).
# Waits for cui_bracket_driver.sh so the two do not compete for the cores.
cd "$(dirname "$0")"; L=../results; P=$L/cui_localise2_progress.log
until grep -q ALL-DONE $L/cui_bracket_progress.log 2>/dev/null; do sleep 60; done
echo "start $(date)" > $P
python cui_localise.py tab 100000 >> $P 2>&1
python cui_localise.py eval 0.01 > $L/cui_localise_lam0.01.log 2>&1
echo ALL-DONE >> $P
