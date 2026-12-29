#!/bin/sh
# Driver for settling alpha = 1.25 and narrowing the bracket (paper4.tex, cor:uncond, tab:uncond). Run from anywhere; resumable per step.
set -e
cd "$(dirname "$0")"
L=../results
grep -q "^alpha=1.25 sem" $L/cui_ampub_lam0.01_a1.25.log 2>/dev/null || python cui_ampub.py 0.01 1.25 2000,3000,4000 20 > $L/cui_ampub_lam0.01_a1.25.log 2>&1
grep -q "^grid min" $L/cui_refine_lam0.01_a1.25.log 2>/dev/null || python cui_refine.py 0.01 1.25 > $L/cui_refine_lam0.01_a1.25.log 2>> $L/cui_refine_progress.log
grep -q "^alpha=1.40 sem" $L/cui_ampub_lam0.01_extra.log 2>/dev/null || python cui_ampub.py 0.01 1.1,1.15,1.2,1.3,1.35,1.4 1000,1500,2000,3000 5 > $L/cui_ampub_lam0.01_extra.log 2>&1
python cui_regions.py eval 0.01 1.1,1.15,1.2,1.3,1.35,1.4 $L/cui_linub_lam0.01.log > $L/cui_regions_lam0.01_extra.log 2>&1
echo ALL-DONE >> $L/cui_refine_progress.log
