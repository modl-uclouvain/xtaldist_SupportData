#!/bin/bash
# Submit final-decoder latent chains in waves: each set is submitted when the user's queued + running jobs on the
# `shared` partition (500-job limit) leave room for its array elements. Usage: bash latent/wave_submit.sh l1:88 l2:20 ...
# (set:shared elements). Log: latent/wave_submit.log
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
for item in "$@"; do
  S=${item%%:*}; NEED=${item##*:}
  while [ $(( $(squeue --me -r -h -p shared | wc -l) + NEED )) -gt 495 ]; do sleep 300; done
  echo "$(date) submit $S" >> latent/wave_submit.log
  bash latent/submit_latent_final.sh $S >> latent/wave_submit.log 2>&1
done
echo "$(date) all submitted" >> latent/wave_submit.log
