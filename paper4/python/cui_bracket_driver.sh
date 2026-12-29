#!/bin/sh
# Driver: N = 1e6 confirmation of the narrowed bracket (paper4.tex, tab:uncond): positional side at alpha = 1.3 (the infimum over |th'| <= 0.16,
# cor:uncond (a)) and semantic side at alpha = 1.15 (the infimum over |th'| >= 0.16 and |m| <= 0.06, cor:uncond (b), (c)), after the localisation run. Resumable per step.
set -e
cd "$(dirname "$0")"
L=../results
until grep -q ALL-DONE $L/cui_localise_tab_progress.log 2>/dev/null; do sleep 60; done
grep -q "^grid min" $L/cui_refine_lam0.01_a1.3.log 2>/dev/null || REFINE_RS=0.024,0.052 REFINE_CK=cui_refine_a1.3_M.npz \
  python cui_refine.py 0.01 1.3 > $L/cui_refine_lam0.01_a1.3.log 2>> $L/cui_bracket_progress.log
grep -q "^grid min" $L/cui_refine_lam0.01_a1.15_sem.log 2>/dev/null || REFINE_BRANCH=sem REFINE_PTS=0.40,0.42,0.44,0.46,0.48,0.50 \
  REFINE_RS=0.018,0.040 REFINE_CK=cui_refine_a1.15sem_M.npz python cui_refine.py 0.01 1.15 > $L/cui_refine_lam0.01_a1.15_sem.log 2>> $L/cui_bracket_progress.log
echo ALL-DONE >> $L/cui_bracket_progress.log
