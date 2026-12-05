#!/bin/bash
# Submits the local660 decode once the user's queued+running job count leaves room (QOS limit 500; it needs 198).
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
while [ "$(squeue --me -h -r | wc -l)" -gt 290 ]; do sleep 120; done
bash latent/submit_latent_final.sh local660 > logs_i4/submit_local660_$(date +%H%M).log 2>&1
