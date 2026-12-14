#!/usr/bin/env bash
# Run on the login node. This only queries Slurm and scratch.
set -euo pipefail
printf 'Account %s on %s\n' "$USER" "$(hostname)"
printf '\nGPU partition and node states\n'
sinfo -p gpu -N -o '%N %t %G %f' | sort -u
printf '\nMy jobs\n'
squeue -u "$USER"
printf '\nMy account associations\n'
sacctmgr -nP show assoc where user="$USER" format=Account,Partition,QOS,GrpTRES,MaxTRESPerJob || true
printf '\nDefault GPU QoS limits\n'
sacctmgr -nP show qos where name=gpu format=Name,MaxTRESPU,GrpTRES,MaxWall || true
printf '\nScratch filesystem capacity\n'
df -h "/scratch/$USER"
