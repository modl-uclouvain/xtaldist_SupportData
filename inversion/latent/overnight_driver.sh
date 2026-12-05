#!/bin/bash
# Detached driver (survives the end of the interactive session), 2026-11-27:
#  1. when the generator sampling job (17176164) has finished, submit the debug test of the generator decoding chain;
#  2. submit the final-decoder latent chains in waves (wave_submit.sh).
# The full generator decoding is submitted only after the test has been inspected. Log: latent/overnight_driver.log
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
L=latent/overnight_driver.log
echo "$(date) start" >> $L
(
  while squeue -h -j 17176163,17176164 2>/dev/null | grep -q .; do sleep 120; done
  st=$(sacct -j 17176164 -X -n --format=State | tr -d ' ')
  echo "$(date) sampling job state: $st" >> $L
  if [ "$st" = COMPLETED ] && [ -s latent/l3/flow/l3_rows.csv ]; then
    bash latent/submit_latent_final.sh flow test >> $L 2>&1
  fi
) &
bash latent/wave_submit.sh l2:20 l1:88 gauss:33 local:33
wait
echo "$(date) driver done" >> $L
