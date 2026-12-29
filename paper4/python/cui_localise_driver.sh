#!/bin/sh
# Runs after cui_a125_driver.sh: tabulation and evaluation for cor:localise (paper4.tex). Resumable.
cd "$(dirname "$0")"
L=../results
until grep -q ALL-DONE $L/cui_refine_progress.log 2>/dev/null; do sleep 60; done
python cui_localise.py tab 100000 >> $L/cui_localise_tab_progress.log 2>&1
python cui_localise.py eval 0.01 > $L/cui_localise_lam0.01.log 2>&1
echo ALL-DONE >> $L/cui_localise_tab_progress.log
