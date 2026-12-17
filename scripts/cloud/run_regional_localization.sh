#!/usr/bin/env bash
# In-container H100 driver for the REGIONAL (localization) SPA experiment (2), LONG arm (dev plan/174 §10).
#
# probe_localization balanced frame: design L=2S, N-terminal steered S=[0,S) -> prompt G (len S, same-size),
# free F=[S,2S). TWO conditions (--no-global): free (lambda0) + localized (lambda1). K=1 x 8 seeds. Run A
# spa-Nx1536-uncond, sampler rfd3 (200/gamma_0 0.6/step 1.5), contract-v3 deterministic gen, adherence-only.
# Scores inline (S-steer, F-drag) in-container; results + designs uploaded to GCS, pulled + aggregated locally.
#
# REUSES the perclass_chosen_v1 ESM3 cache (NO re-encode; verified byte-identical to a fresh encode) and the
# perclass_chosen_v1_pdb bundle (symlinked to the AF-<id>-... pattern probe_localization expects).
#
# Env (set by submit_regional_job.sh / submit_longfold_job.sh RUN_SCRIPT override):
#   FOREIGN      comma-separated long fold ids (dev regional_long_10x3.json all_ids); REQUIRED
#   GEN_LANES    per-fold seed-lane count (H100 VRAM is uncertain, so set from the 1-fold probe); default 1
#   SEEDS        comma seeds; default 0,1,2,3,4,5,6,7
#   MAX_LEN      drop/skip folds with L=2S above this; default 640
#   REPO_REF     (used by the submit boot clone)
#   BUCKET       gs bucket; default gs://genomancer-spa-cache
set -euo pipefail
# Shared cloud-driver preamble (dev plan/156): spa_gpu_ld_path puts the container's CUDA libs on
# LD_LIBRARY_PATH, the invariant step every H100 driver needs before torch can see the GPU. Sourced the
# same way run_longfold_steer.sh does; _cloud_preamble.sh exists specifically to stop a bespoke driver
# dropping this (its own header names the missing-LD_LIBRARY_PATH crash as the reason).
. "$(dirname "${BASH_SOURCE[0]}")/_cloud_preamble.sh"
log(){ printf '[regional-cloud %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

BUCKET="${BUCKET:-gs://genomancer-spa-cache}"
SCRATCH="${SCRATCH:-/workspace}"
SPA_CKPT_REL="${SPA_CKPT_REL:-checkpoints/spa-Nx1536-uncond/spa_C_final.pt}"
RFD3_CKPT_URI="${RFD3_CKPT_URI:-$BUCKET/weights/rfd3_latest.ckpt}"
CACHE_TAR="${CACHE_TAR:-$BUCKET/prompt_caches/perclass_chosen_v1.tar}"
PDB_BUNDLE_TAR="${PDB_BUNDLE_TAR:-$BUCKET/prompt_caches/perclass_chosen_v1_pdb.tar}"
GEN_LANES="${GEN_LANES:-1}"
SEEDS="${SEEDS:-0,1,2,3,4,5,6,7}"
MAX_LEN="${MAX_LEN:-640}"
NDRAW="$(echo "$SEEDS" | tr ',' '\n' | grep -c .)"
RESTAG="${RESTAG:-$(date -u +%Y%m%d-%H%M%S)}"
OUT_GCS="${OUT_GCS:-$BUCKET/eval/regional_long/${RESTAG}}"
[ -n "${FOREIGN:-}" ] || { log "FATAL: FOREIGN (fold ids) is empty"; exit 2; }

REPO="${REPO:-/opt/spa}"   # git-cloned public repo (submit boot); spa is pip-installed, so use absolute
                           # paths and do not cd, matching run_longfold_steer.sh.
# GPU sanity: set the CUDA lib path FIRST (the real cause of the two failed probes in §10.3 was this
# missing step, NOT the cd), then the identical torch check run_longfold_steer.sh uses.
spa_gpu_ld_path
python -c "import torch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"
# Install the freshly-cloned repo as the `spa` package. The boot (BOOT_CHECKOUT) only git-checks-out
# /opt/spa; it does NOT pip-install, so `import spa` fails without this. run_longfold_steer.sh does exactly
# this at its line 78; omitting it is why probe_localization.py hit `ModuleNotFoundError: No module named
# 'spa'`. --no-deps because the deps are baked into the spa-combined image.
spa_install_repo "$REPO"

# --- hydrate: ESM3 cache (no re-encode), PDB bundle (symlink to AF-<id>-...), spa ckpt ---
PCACHE="$SCRATCH/pcache"; PDBRAW="$SCRATCH/pdb_raw"; PDBDIR="$SCRATCH/pdb"; WEIGHTS="$SCRATCH/weights"
mkdir -p "$PCACHE" "$PDBRAW" "$PDBDIR" "$WEIGHTS" "$SCRATCH/out"
log "hydrate ESM3 cache $CACHE_TAR"
gcloud storage cp "$CACHE_TAR" "$SCRATCH/pcache.tar"; tar -xf "$SCRATCH/pcache.tar" -C "$PCACHE"
# the tar may hold <id>.pt at top level or under a dir; flatten
find "$PCACHE" -name '*.pt' -exec sh -c 'mv -n "$1" "'"$PCACHE"'/" 2>/dev/null || true' _ {} \; 2>/dev/null || true
log "hydrate PDB bundle $PDB_BUNDLE_TAR + symlink to AF-<id>-F1-model_v4_esmfold_v1.pdb"
gcloud storage cp "$PDB_BUNDLE_TAR" "$SCRATCH/pdb.tar"; tar -xf "$SCRATCH/pdb.tar" -C "$PDBRAW"
for f in $(find "$PDBRAW" -name '*.pdb'); do id="$(basename "$f" .pdb)"; ln -sf "$f" "$PDBDIR/AF-${id}-F1-model_v4_esmfold_v1.pdb"; done
log "hydrate spa ckpt + rfd3 ckpt"
gcloud storage cp "$BUCKET/$SPA_CKPT_REL" "$WEIGHTS/spa.pt"
gcloud storage cp "$RFD3_CKPT_URI" "$WEIGHTS/rfd3_latest.ckpt"
# probe_localization._rfd3_ckpt() is HARDCODED to ~/projects/spa/models/rfdiffusion3/rfd3_latest.ckpt (no
# env override), so symlink the hydrated ckpt there rather than edit the public script.
RFD3_HARDCODED="$HOME/projects/spa/models/rfdiffusion3/rfd3_latest.ckpt"
mkdir -p "$(dirname "$RFD3_HARDCODED")"; ln -sf "$WEIGHTS/rfd3_latest.ckpt" "$RFD3_HARDCODED"

# --- seed subset for a lane (contiguous chunks of 0..NDRAW-1) ---
seedsub(){ local ln=$1 nl=$2 n=$3 q r s c i o=""; q=$((n/nl)); r=$((n%nl));
  if [ "$ln" -lt "$r" ]; then c=$((q+1)); s=$((ln*(q+1))); else c=$q; s=$((r*(q+1)+(ln-r)*q)); fi
  local seedarr; IFS=',' read -ra seedarr <<< "$SEEDS"
  for ((i=0;i<c;i++)); do o+="${seedarr[$((s+i))]},"; done; echo "${o%,}"; }

t0=$(date +%s); nf=0
# Background VRAM sampler (reuses the nvidia-smi memory.used pattern from run_mpnn_crossarch_local.sh):
# records peak GPU memory so the 1-fold probe can SET GEN_LANES for the full run empirically. H100 VRAM is
# uncertain and the A5000 spa_pmax fit does NOT transfer to sm_90, so we measure instead of guess. Lanes are
# separate processes each loading its own model copy, so peak scales ~linearly with GEN_LANES (shared CUDA
# context only), which makes the linear max-lane estimate CONSERVATIVE.
VRAM_LOG="$SCRATCH/vram_samples.csv"
( while :; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null; sleep 2; done ) > "$VRAM_LOG" &
SAMPLER_PID=$!
trap 'kill "$SAMPLER_PID" 2>/dev/null || true' EXIT
IFS=',' read -ra IDS <<< "$FOREIGN"
log "start: ${#IDS[@]} folds, draws=$NDRAW, GEN_LANES=$GEN_LANES, max_len=$MAX_LEN, out=$OUT_GCS"
for id in "${IDS[@]}"; do
  ROOT="$SCRATCH/out/$id"; mkdir -p "$ROOT"
  pids=()
  for ((ln=0; ln<GEN_LANES; ln++)); do
    SUB="$(seedsub "$ln" "$GEN_LANES" "$NDRAW")"; [ -z "$SUB" ] && continue
    python "$REPO/scripts/eval/probe_localization.py" \
      --foreign "$id" --frames balanced --lambdas 1 --num-designs 1 \
      --seeds "$SUB" --no-global --ckpt "$WEIGHTS/spa.pt" --sampler-arm rfd3 --deterministic \
      --max-len "$MAX_LEN" --prompt-cache-dir "$PCACHE" --pdb-dir "$PDBDIR" \
      --out-dir "$ROOT/lane$ln" > "$ROOT/lane$ln.log" 2>&1 &
    pids+=("$!")
  done
  fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
  if [ "$fail" != 0 ]; then
    # Dump the TAIL of each lane log (the Python exception prints LAST, so head-only truncates it) AND
    # upload the full logs to GCS, since the container is torn down on exit and the logs are otherwise lost.
    log "FAIL $id -- lane log tails + GCS upload:"
    for lg in "$ROOT"/lane*.log; do log "---- $lg (tail 150) ----"; tail -n 150 "$lg" 2>/dev/null || true; done
    gcloud storage cp "$ROOT"/lane*.log "$OUT_GCS/$id/" >/dev/null 2>&1 || true
    exit 1
  fi
  log "done $id -> upload"
  gcloud storage cp -r "$ROOT" "$OUT_GCS/$id" >/dev/null
  nf=$((nf+1))
done
log "DONE: $nf folds in $(( ($(date +%s)-t0)/60 )) min; results at $OUT_GCS"

# --- peak VRAM + suggested GEN_LANES for the full run (plan/174 §10.3's documented probe purpose) ---
kill "$SAMPLER_PID" 2>/dev/null || true
if [ -s "$VRAM_LOG" ]; then
  read -r PEAK TOTAL < <(awk -F',' 'NR==1{gsub(/ /,"",$2); t=$2} {gsub(/ /,"",$1); if($1+0>m)m=$1+0} END{print m" "t}' "$VRAM_LOG")
  USABLE=$(( TOTAL * 92 / 100 ))                                   # ~8% headroom
  PERLANE=$(( PEAK / GEN_LANES )); [ "$PERLANE" -lt 1 ] && PERLANE=1   # lanes are separate processes => linear
  SUGG=$(( USABLE / PERLANE )); [ "$SUGG" -lt 1 ] && SUGG=1
  log "PEAK VRAM: ${PEAK} MiB of ${TOTAL} (at GEN_LANES=${GEN_LANES} => ~${PERLANE} MiB/lane). SUGGESTED_GEN_LANES=${SUGG} (conservative linear est; ${USABLE} usable / ${PERLANE} per lane). Cap at NDRAW=${NDRAW}."
  gcloud storage cp "$VRAM_LOG" "$OUT_GCS/vram_samples.csv" >/dev/null 2>&1 || true
fi
