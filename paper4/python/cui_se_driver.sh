#!/bin/sh
# Re-evaluates the restricted infima of cor:uncond and cor:localise (paper4.tex) with the 100-sub-batch s.e. of cui_se.py.
# The previous logs (10-batch s.e.) are kept as results/*_10batch.log. Uses the existing tabulations (no new tabulation).
cd "$(dirname "$0")"; L=../results; P=$L/cui_se_progress.log
echo "start $(date)" > $P
python cui_regions.py eval 0.01 0.5,0.75,1,1.25,1.5,1.75,2,2.5,3,4 $L/cui_linub_lam0.01.log > $L/cui_regions_lam0.01.log 2>&1; echo "regions done $(date)" >> $P
python cui_regions.py eval 0.01 1.1,1.15,1.2,1.3,1.35,1.4 $L/cui_linub_lam0.01.log > $L/cui_regions_lam0.01_extra.log 2>&1; echo "extra done $(date)" >> $P
python cui_localise.py eval 0.01 > $L/cui_localise_lam0.01.log 2>&1; echo "localise done $(date)" >> $P
echo ALL-DONE >> $P
