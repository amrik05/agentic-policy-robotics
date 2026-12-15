#!/usr/bin/env bash
#SBATCH --job-name=high-noise-results
#SBATCH --partition=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
set -euo pipefail
umask 077
p="${1:?Pass the Amarel project path}"
output="$p/exports/full-high-noise-object-v1"
mkdir -p "$output"
archive=$(mktemp "$output/.metrics.XXXXXX")
trap 'rm -f "$archive"' EXIT
python3 "$p/bin/export-results.py" "$p" > "$archive"
tar -tzf "$archive" > "$output/files.txt"
python3 "$p/bin/summarize-matched.py" "$archive" "$output/matched-success.csv"
mv -f "$archive" "$output/metrics.tar.gz"
ids=$(cut -f2 "$p/logs/full-high-noise-eval/jobs.tsv" | paste -sd, -)
sacct -X -j "$ids" -n -P -o JobID,State,Elapsed,ExitCode > "$output/eval-job-status.tsv"
cat "$output/matched-success.csv"
printf 'Exported %s\n' "$output"
