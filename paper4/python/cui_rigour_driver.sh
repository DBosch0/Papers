#!/bin/sh
# Driver for the paper4 cor:uncond numerics (restarted 2026-12-14 after a crash). Run from code/. Resumable: rerun this script.
set -e
cd "$(dirname "$0")/../code"
[ -s ../results/cui_linub_lam0.01.log ] && grep -q "alpha= 4.00" ../results/cui_linub_lam0.01.log || \
  python cui_linub.py 0.01 0.5,0.75,1,1.25,1.5,1.75,2,2.5,3,4 6000 100000 > ../results/cui_linub_lam0.01.log 2>&1
python cui_regions.py tab 100000 >> ../results/cui_regions_tab_progress.log 2>&1
python cui_regions.py eval 0.01 0.5,0.75,1,1.25,1.5,1.75,2,2.5,3,4 ../results/cui_linub_lam0.01.log > ../results/cui_regions_lam0.01.log 2>&1
python cui_uncond_table.py > /dev/null
echo ALL-DONE >> ../results/cui_regions_tab_progress.log
