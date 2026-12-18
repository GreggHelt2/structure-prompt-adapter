#!/usr/bin/env bash
# In-container H100 driver: REGIONAL per-class DESIGNABILITY, LONG arm, REFOLD-ONLY (dev plan/176 rung4-des-long).
#
# Refolds the EXISTING C-RegLoc long designs (dev plan/174 experiment (2), results/122 long arm; already in
# GCS) through ProteinMPNN -> OpenFold3, contract v3 (bs=1 deterministic). NO regeneration. Designability =
# best-of-N=8 Cα scRMSD < 2.0 Å. Mirrors run_regional_localization.sh's hydrate / lane / VRAM-sampler / upload
# scaffolding, but the per-fold work is score_lambda_designability.py (which "only refolds EXISTING
# backbones"), not probe_localization generation.
#
# ⭐ Contract v3 WITHOUT a code edit: score_lambda_designability at --of3-batch-size 1 uses no batch shim,
# of3_nokernel.yml, and OF3Refolder's default determinism (= ON for bs=1). The driver ASSERTS the contract-v3
# banner in the OF3 logs before declaring success (do not trust the flag, verify the banner).
#
# ⭐ Laning: FOLD_LANES concurrent score_lambda_designability processes over DISJOINT fold subsets (--folds).
# OF3 refold is launch-bound, so lanes overlap launch latency up to a VRAM/saturation ceiling. The H100 fits
# far more than the A5000's P=3 (80 GiB, ~6-10 GB/refold stream); prior H100 v3 designability used FOLD_LANES=3
# (dev plan/170 §8f, plan/172). The background VRAM sampler + SUGGESTED_FOLD_LANES at the end lets a 1-2 fold
# PROBE set the full-run lane count empirically (C-RegLoc long reaches L=632, beyond those L<=400 anchors).
#
# Env (set by submit_longfold_job.sh RUN_SCRIPT override):
#   FOREIGN        comma-separated long fold ids (dev regional_long_10x3.json all_ids); REQUIRED
#   DESIGNS_GCS    gs:// prefix of the existing long designs; default the C-RegLoc long gen run
#   FOLD_LANES     concurrent score_lambda_designability processes over disjoint folds; default 3
#   NSEQ           ProteinMPNN seqs/design (best-of-N); default 8
#   REPO_REF/BUCKET as usual
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/_cloud_preamble.sh"
log(){ printf '[regdesig-cloud %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

BUCKET="${BUCKET:-gs://genomancer-spa-cache}"
SCRATCH="${SCRATCH:-/workspace}"
DESIGNS_GCS="${DESIGNS_GCS:-$BUCKET/eval/regional_long/long-20261217-024349}"
OF3_CKPT_URI="${OF3_CKPT_URI:-$BUCKET/weights/of3-p2-155k.pt}"
FOLD_LANES="${FOLD_LANES:-3}"
NSEQ="${NSEQ:-8}"
MPNN_SEED="${MPNN_SEED:-42}"
RESTAG="${RESTAG:-$(date -u +%Y%m%d-%H%M%S)}"
OUT_GCS="${OUT_GCS:-$BUCKET/eval/regional_long_desig/${RESTAG}}"
REPO="${REPO:-/opt/spa}"
MPNN_REPO="${MPNN_REPO:-/workspace/ProteinMPNN}"
[ -n "${FOREIGN:-}" ] || { log "FATAL: FOREIGN (fold ids) is empty"; exit 2; }

spa_gpu_ld_path
python -c "import torch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"
spa_install_repo "$REPO"
# ProteinMPNN (Stage 2) + OF3 ckpt (Stage 3), the two designability prerequisites run_longfold_steer hydrates.
[ -d "$MPNN_REPO" ] || git clone --depth 1 https://github.com/dauparas/ProteinMPNN "$MPNN_REPO"
mkdir -p /workspace/weights
gcloud storage cp "$OF3_CKPT_URI" /workspace/weights/of3-p2-155k.pt
export OF3_CKPT=/workspace/weights/of3-p2-155k.pt
export PROTEINMPNN_REPO="$MPNN_REPO"

# --- hydrate the EXISTING long designs (lane*/bal_<fold>/{free,localized_l1}_*.pdb) from GCS ---
SRC="$SCRATCH/designs_src"; STAGED="$SCRATCH/staged"; OUT="$SCRATCH/out"
mkdir -p "$SRC" "$STAGED" "$OUT"
IFS=',' read -ra IDS <<< "$FOREIGN"
log "hydrate ${#IDS[@]} folds' designs from $DESIGNS_GCS"
for id in "${IDS[@]}"; do gcloud storage cp -r "$DESIGNS_GCS/$id" "$SRC/" >/dev/null 2>&1 || { log "FATAL: no designs for $id at $DESIGNS_GCS"; exit 3; }; done

# --- restage into score_lambda_designability's <run>/<fold>/<arm>/*.pdb layout (arm = dir; NO rename) ---
# The source is <id>/lane*/bal_<id>/{free,localized_l1}_<i>.pdb; the scorer wants <id>/<arm>/*.pdb.
for id in "${IDS[@]}"; do
  for arm in free localized_l1; do
    d="$STAGED/$id/$arm"; mkdir -p "$d"
    find "$SRC/$id" -path "*/bal_$id/${arm}_*.pdb" -exec cp -n {} "$d/" \;
    n=$(find "$d" -name '*.pdb' | wc -l)
    [ "$n" -gt 0 ] || { log "FATAL: $id/$arm staged 0 pdbs"; exit 4; }
  done
done
NFOLD=${#IDS[@]}
log "staged $NFOLD folds x {free,localized_l1}; launching FOLD_LANES=$FOLD_LANES score processes over disjoint folds"

# --- background VRAM sampler (the probe's purpose: set FOLD_LANES empirically; reused from run_regional_localization) ---
VRAM_LOG="$SCRATCH/vram_samples.csv"
( while :; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > "$VRAM_LOG" &
SAMPLER_PID=$!; trap 'kill "$SAMPLER_PID" 2>/dev/null || true' EXIT

# --- disjoint fold subset per lane (contiguous chunks of the id list) ---
foldsub(){ local ln=$1 nl=$2 n=$NFOLD q r s c i o=""; q=$((n/nl)); r=$((n%nl));
  if [ "$ln" -lt "$r" ]; then c=$((q+1)); s=$((ln*(q+1))); else c=$q; s=$((r*(q+1)+(ln-r)*q)); fi
  for ((i=0;i<c;i++)); do o+="${IDS[$((s+i))]},"; done; echo "${o%,}"; }

t0=$(date +%s); pids=()
for ((ln=0; ln<FOLD_LANES; ln++)); do
  SUB="$(foldsub "$ln" "$FOLD_LANES")"
  if [ -z "$SUB" ]; then continue; fi   # ⛔ NOT `[ -z ] && continue`: under set -e a false test exits the script
  log "lane $ln: folds $SUB"
  # ⭐ tee to BOTH the container stdout (so a crash/traceback is VISIBLE in the Vertex logs live, not
  # trapped in a file the FAIL branch may never reach if the container is OOM-killed) AND the lane log.
  # set -o pipefail makes the pipeline return python's non-zero even though tee/sed exit 0, so failure
  # detection still works; $! is the subshell, wait on it returns the pipeline (= python) status.
  { python "$REPO/scripts/eval/score_lambda_designability.py" \
      --run-dir "$STAGED" --arms free,localized_l1 --folds "$SUB" \
      --num-seqs "$NSEQ" --proteinmpnn-seed "$MPNN_SEED" --of3-batch-size 1 \
      --out-dir "$OUT/lane$ln" 2>&1 | tee "$OUT/lane$ln.log" | sed "s/^/[lane$ln] /"; } &
  pids+=("$!")
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
MIN=$(( ($(date +%s)-t0)/60 ))
if [ "$fail" != 0 ]; then
  log "FAIL after ${MIN} min -- lane log tails + GCS upload:"
  for lg in "$OUT"/lane*.log; do log "---- $lg (tail 120) ----"; tail -n 120 "$lg" 2>/dev/null || true; done
  gcloud storage cp "$OUT"/lane*.log "$OUT_GCS/" >/dev/null 2>&1 || true
  exit 1
fi

# --- contract-v3 assertion: of3_determinism_patch prints the banner to the OF3 SUBPROCESS stderr
# (file=sys.stderr), which OF3Refolder._run_openfold CAPTURES and writes to
# <out>/<fold>/of3/of3_batch/of3_subprocess.log (openfold3.py:286) -- the SAME file the working
# run_longfold_steer.sh checks, and CONFIRMED present+carrying the banner in the A5000 run's real
# artifacts. (The banner does NOT reach the lane stdout log, because subprocess.run captures it.)
# ⛔ GUARD every grep with a brace-group `|| true`: an UNGUARDED `V3=$(grep ... | wc -l)` under
# `set -euo pipefail` inherits grep's exit 1 on a zero match and set -e kills the driver BEFORE it can
# log -- the silent-death failure mode of the earlier probes. With the guard, a zero/partial match now
# fails CLEANLY through the exit-5 branch (logged), so the next run shows the cause instead of dying mute.
LOGS=$(find "$OUT" -name of3_subprocess.log 2>/dev/null | wc -l)
V3=$( { grep -rl 'contract v3' "$OUT" --include=of3_subprocess.log 2>/dev/null || true; } | wc -l)
DEG=$( { grep -rl 'no datapoint identity' "$OUT" --include=of3_subprocess.log 2>/dev/null || true; } | wc -l)
log "OF3 subprocess logs=$LOGS carry 'contract v3'=$V3 degradation=$DEG"
if [ "$LOGS" -eq 0 ] || [ "$V3" -ne "$LOGS" ] || [ "$DEG" -ne 0 ]; then
  log "⛔ contract-v3 banner check FAILED (logs=$LOGS v3=$V3 degrade=$DEG); uploading for inspection, exiting 5"
  gcloud storage cp -r "$OUT" "$OUT_GCS/" >/dev/null 2>&1 || true
  exit 5
fi
log "✅ contract v3 confirmed in all $LOGS OF3 subprocess logs; no degradation. $NFOLD folds in ${MIN} min."

# --- upload results + the probe's VRAM/lane suggestion ---
gcloud storage cp -r "$OUT" "$OUT_GCS/results" >/dev/null
kill "$SAMPLER_PID" 2>/dev/null || true
if [ -s "$VRAM_LOG" ]; then
  read -r PEAK TOTAL < <(awk -F',' 'NR==1{gsub(/ /,"",$2); t=$2} {gsub(/ /,"",$1); if($1+0>m)m=$1+0} END{print m" "t}' "$VRAM_LOG")
  USABLE=$(( TOTAL * 92 / 100 )); PERLANE=$(( PEAK / FOLD_LANES )); [ "$PERLANE" -lt 1 ] && PERLANE=1
  SUGG=$(( USABLE / PERLANE )); [ "$SUGG" -lt 1 ] && SUGG=1
  RATE=$(awk -v m="$MIN" -v n="$((NFOLD*16*NSEQ))" 'BEGIN{ if(m>0) printf "%.1f", m*60.0/n; else print "na" }')
  log "PEAK VRAM ${PEAK}/${TOTAL} MiB at FOLD_LANES=${FOLD_LANES} (~${PERLANE}/lane). SUGGESTED_FOLD_LANES=${SUGG} (${USABLE} usable/${PERLANE}). effective ~${RATE}s/refold. refolds=$((NFOLD*16*NSEQ))."
  gcloud storage cp "$VRAM_LOG" "$OUT_GCS/vram_samples.csv" >/dev/null 2>&1 || true
fi
log "DONE: results at $OUT_GCS/results"
