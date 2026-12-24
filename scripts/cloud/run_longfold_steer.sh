#!/usr/bin/env bash
# In-container LONG-PROMPT STEERING sweep on the H100 (dev docs/plan/153 section 10): the
# character-stratified soft-only self-prompt experiment. For each of 28 CDDB test-split folds (7 per
# class: pure-a / pure-b / mixed / irregular, 262-373 aa) run the flywheel BASELINE (lambda=0,
# unconditional RFD3) vs SPA (lambda=1, soft-only self-prompt, NO motif) at eval.length = fold length.
#   STAGE=adherence     : gen-only (inverse_fold=false, NO refolder) -> tm_norm_prompt adherence (+ P1
#                         from the baseline pool). 16 draws/arm (2 seeds x K=8). Core readout; cheap.
#   STAGE=designability : + ProteinMPNN -> OpenFold3 (nokernel, bs=8 via batch_patch_shim) -> scRMSD.
#                         8 draws/arm (seeds=[0]), gated on Stage 1.
#
# DATA: uses the ESTABLISHED H100 pattern (run_train.sh / run_cache_gen.sh), NOT a bespoke prep:
#   - ESM3 prompts: load_cache.sh untars the full esm3_cache.tar to NVMe once, then each fold's tensor
#     is a lookup $ESM3_CACHE_DIR/AF-<id>-F1-model_v4_esmfold_v1.pt (the exact cached tensors; no regen,
#     no GPU, no subset extraction). All 28 verified present in the cache (plan/153 section 10.1).
#   - Reference PDBs: the full CDDB is pulled + untarred from NGC to $PDB_DIR (the established
#     run_train.sh pattern); each fold's .pdb is a lookup there. (No bespoke staging.)
# Self-contained H100 epoch: determinism RELAXED to fixed-seeds-only (plan/153 section 10.2); RFD3 gen
# shim kept (free, eval.deterministic=true); OF3 bs=8 accepts per-row non-reproducibility (plan/97: 0
# designability verdict flips). Mirrors run_eval.sh's per-fold flywheel call (b1_full, EXPERIMENTS.md:185).
# NB: NOT `set -e`. DRAFT: validate with DRY_RUN=1, then a tiny smoke (1 fold per class) first.
set -uo pipefail

# Shared cloud-driver helpers (dev plan/156): retention upload + the invariant preamble steps.
. "$(dirname "${BASH_SOURCE[0]}")/_cloud_preamble.sh"
. "$(dirname "${BASH_SOURCE[0]}")/_push_results.sh"

PROJECT="${PROJECT:-spa-dev-499900}"
BUCKET="${BUCKET:-gs://genomancer-spa-cache}"
CACHE_TAR="${CACHE_TAR:-$BUCKET/esm3_cache.tar}"               # the full ESM3 prompt cache (all CDDB splits)
NGC_RESOURCE="${NGC_RESOURCE:-nvidia/clara/proteina-atomistica_data:release}"  # CDDB PDBs (run_train pattern)
RESULTS_URI="${RESULTS_URI:-$BUCKET/eval/longfold_steer/results}"
RFD3_CKPT_URI="${RFD3_CKPT_URI:-$BUCKET/weights/rfd3_latest.ckpt}"
OF3_CKPT_URI="${OF3_CKPT_URI:-$BUCKET/weights/of3-p2-155k.pt}"
SPA_CKPT_REL="${SPA_CKPT_REL:-checkpoints/spa-Nx1536-uncond/spa_C_final.pt}"
SPA_REPO="${SPA_REPO:-/opt/spa}"
MPNN_REPO="${MPNN_REPO:-/opt/ProteinMPNN}"
STAGE="${STAGE:-adherence}"                 # adherence | designability
PUSH_MODE=$([ "$STAGE" = "designability" ] && echo desig || echo gen)  # structures to retain (dev plan/156)
ARM="${ARM:-rfd3}"                          # rfd3 = 200 / gamma_0 0.6 (RFD3 paper sampler; plan/153 section 10.3)
MANIFEST_REL="${MANIFEST_REL:-configs/eval/manifest_longfold_steer.json}"
# Scratch = the a3 local-SSD RAID0 (mounts at /workspace on this image; auto-RAID0, ~750 GB), same as
# run_train.sh / run_cache_gen.sh. The 234 GiB cache untars here at ~1 GB/s.
SCRATCH="${SCRATCH:-/workspace}"
ESM3_CACHE_DIR="${ESM3_CACHE_DIR:-$SCRATCH/esm3_cache}"
DATA_DIR="${DATA_DIR:-$SCRATCH/data}"       # CDDB download + untar (PDB_DIR detected under it)
GEN_ONLY="${GEN_ONLY:-}"   # set=1 -> GENERATE + upload structures only: NO CDDB pull, NO inline adherence TM (prompt_struct omitted, flywheel skips adherence; scored LATER on the A5000). plan/167 §11 design B.
# --- HARD⊕SOFT per-class mode (dev plan/168, default OFF = soft-only behaviour byte-unchanged) ---
# Set MOTIF_MANIFEST to a manifest carrying count1_contig/count2_contig per fold -> each design pins a
# hard self-motif (count=1 one contiguous unit, count=2 two segments) in BOTH arms (baseline λ0 +
# spa λ1). Always GEN_ONLY design B (generate on the H100, score adherence + design-side motif_rmsd on the
# A5000). The motif needs each fold's source PDB, which GEN_ONLY otherwise skips, so a small PDB bundle is
# staged (<id>.pdb). plan/168.
MOTIF_MANIFEST="${MOTIF_MANIFEST:-}"
MOTIF_COUNTS="${MOTIF_COUNTS:-1 2}"
PDB_BUNDLE_TAR="${PDB_BUNDLE_TAR:-$BUCKET/prompt_caches/perclass_chosen_v1_pdb.tar}"
MOTIF_PDB_DIR="${MOTIF_PDB_DIR:-$SCRATCH/perclass_pdb}"
# Optional N (ProteinMPNN num_seqs) override for the motif DESIGNABILITY path (plan/172 runs N=4 at ~half
# the H100 cost). Captured HERE, before the soft-only block (~:149) assigns NSEQ from MANIFEST_REL, so the
# motif path can honour an env NSEQ without inheriting the soft-only manifest's value. Empty -> fall back to
# the motif manifest's num_seqs (~:287).
MOTIF_NSEQ="${NSEQ:-}"
# Motif λ + conditions (plan/172 §4a Pass-2). Defaults preserve Pass-1 (λ1, both arms); for the λ2 Pass-2
# set MOTIF_LAMBDA=2 MOTIF_CONDITIONS=[spa] to generate only the λ2 spa arm and pair against the stored
# Pass-1 λ0 motif-only baseline. ⚠️ A λ2 run MUST use a distinct RESULTS_URI so it does not clobber λ1.
MOTIF_LAMBDA="${MOTIF_LAMBDA:-1}"
MOTIF_CONDITIONS="${MOTIF_CONDITIONS:-[baseline,spa]}"
# MOTIF_SELF_PROMPT: true = non-overlap mask (motif rows masked out of the soft prompt; results/94 + paper §3.5, as-run);
# false = UNMASKED whole-chain soft prompt covers the motif rows too (plan/169; inert vs masked, ±0.006 results/118 §2).
MOTIF_SELF_PROMPT="${MOTIF_SELF_PROMPT:-true}"
# ⛔ Motif mode skips the CDDB pull (GEN_ONLY=1 below): the motif coords come from the <id>.pdb bundle
# (:124-131), and the DESIGNABILITY path needs no CDDB reference either (designability = self-consistency
# scRMSD from the refolds, scored with prompt=None; flywheel.py:277,288). So this stays set for designability
# too; only the refold STAGE is added in run_motif_cell. (plan/172 §3: do NOT relax this to unset GEN_ONLY,
# which would trigger the ~455k-PDB CDDB pull for nothing.)
[ -n "$MOTIF_MANIFEST" ] && GEN_ONLY=1   # motif mode is always design B; PDBs come from the bundle, not the CDDB pull
OUT="$SCRATCH/longfold_out"

log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

# --- GPU sanity ---
spa_gpu_ld_path
python -c "import torch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"
[ "$STAGE" = "designability" ] && conda run -n spa-verify-of3 python -c "import torch, triton; print('OF3 env: triton', triton.__version__)"

# --- SPA repo + ProteinMPNN (MPNN only for designability) ---
spa_install_repo "$SPA_REPO"
[ "$STAGE" = "designability" ] && { [ -d "$MPNN_REPO" ] || git clone --depth 1 https://github.com/dauparas/ProteinMPNN "$MPNN_REPO"; }

# --- Secrets (NGC for the CDDB pull, as run_train.sh) ---
export NGC_CLI_API_KEY="$(gcloud secrets versions access latest --secret=spa-ngc-key --project="$PROJECT")"
export NGC_CLI_ORG=nvidia
export NGC_CLI_FORMAT_TYPE=ascii

# --- Weights ---
mkdir -p /workspace/weights "$DATA_DIR" "$OUT"
gcloud storage cp "$RFD3_CKPT_URI" /workspace/weights/rfd3_latest.ckpt
gcloud storage cp "$BUCKET/$SPA_CKPT_REL" /workspace/weights/spa.pt
[ "$STAGE" = "designability" ] && gcloud storage cp "$OF3_CKPT_URI" /workspace/weights/of3-p2-155k.pt

# --- CDDB PDBs: reference for inline adherence (prompt_struct). GEN_ONLY (plan/167 §11 design B) SKIPS this:
#     generate-only needs no reference PDB, so the full ~455k-PDB CDDB pull + untar is avoided entirely
#     (saves the pull time AND the NVMe RAID0 pressure of ESM3 cache + full CDDB). PDBs are scored locally. ---
if [ -n "$GEN_ONLY" ]; then
  PDB_DIR=""
  log "GEN_ONLY=1: skipping the CDDB pull/untar (no inline adherence; structures scored locally on the A5000)"
else
  log "downloading CDDB from NGC -> $DATA_DIR"
  ngc registry resource download-version "$NGC_RESOURCE" --dest "$DATA_DIR"
  TARBALL="$(find "$DATA_DIR" -name 'atomistica_cd_dataset.tar.gz' | head -1)"
  log "untarring $TARBALL"
  tar -xzf "$TARBALL" -C "$DATA_DIR"
  PDB_DIR="$(find "$DATA_DIR" -type d -name pdb | head -1)"
  log "CDDB PDB dir: $PDB_DIR ($(ls "$PDB_DIR" 2>/dev/null | wc -l) files)"
fi

# --- ESM3 prompt cache: hydrate CACHE_TAR to NVMe once (ESTABLISHED pattern; load_cache.sh).
#     plan/167 sets CACHE_TAR to the 172 MiB perclass_chosen_v1 bundle instead of the 234 GiB esm3_cache.tar. ---
if [ ! -d "$ESM3_CACHE_DIR" ] || [ -z "$(ls -A "$ESM3_CACHE_DIR" 2>/dev/null)" ]; then
  log "load ESM3 cache: $CACHE_TAR -> $ESM3_CACHE_DIR"
  GCLOUD="$(command -v gcloud)" bash "$SPA_REPO/scripts/cloud/load_cache.sh" "$CACHE_TAR" "$ESM3_CACHE_DIR"
fi
# Bundle-cache naming bridge (plan/167 §11): STEM() looks up $ESM3_CACHE_DIR/AF-<id>-F1-model_v4_esmfold_v1.pt
# at the TOP level. The perclass bundle untars into a SUBDIR (perclass_chosen_v1/<id>.pt), so find every .pt
# RECURSIVELY and symlink it to its top-level STEM name. For the flat full esm3_cache.tar (already AF- at top
# level) the target IS the file, so it is skipped (no-op).
nlink=0
while IFS= read -r pt; do
  base="$(basename "$pt" .pt)"
  case "$base" in
    AF-*-F1-model_v4_esmfold_v1) stem="$base" ;;        # already stem-named (flat full-tar)
    *) stem="AF-${base}-F1-model_v4_esmfold_v1" ;;       # bare <id> (the perclass bundle)
  esac
  tgt="$ESM3_CACHE_DIR/$stem.pt"
  [ "$pt" = "$tgt" ] && continue                         # already correctly placed at top level
  [ -e "$tgt" ] || { ln -s "$pt" "$tgt" && nlink=$((nlink+1)); }
done < <(find "$ESM3_CACHE_DIR" -name '*.pt')
[ "$nlink" -gt 0 ] && log "bundle-cache bridge: linked $nlink .pt -> top-level AF-<id>-F1-model_v4_esmfold_v1.pt (STEM lookup)"
log "ESM3 cache: $(find "$ESM3_CACHE_DIR" -name '*.pt' 2>/dev/null | wc -l) .pt present"

# --- HARD⊕SOFT (plan/168): stage the per-fold source PDBs for the hard motif. GEN_ONLY skips the CDDB
#     pull, so the motif (which needs each fold's coordinates) is fed from the small <id>.pdb bundle. ---
if [ -n "$MOTIF_MANIFEST" ]; then
  if [ ! -d "$MOTIF_PDB_DIR" ] || [ -z "$(ls -A "$MOTIF_PDB_DIR" 2>/dev/null)" ]; then
    mkdir -p "$MOTIF_PDB_DIR"
    log "load motif PDB bundle: $PDB_BUNDLE_TAR -> $MOTIF_PDB_DIR"
    gcloud storage cp "$PDB_BUNDLE_TAR" "$MOTIF_PDB_DIR/pdb.tar" && tar -xf "$MOTIF_PDB_DIR/pdb.tar" -C "$MOTIF_PDB_DIR"
  fi
  log "motif PDBs: $(ls "$MOTIF_PDB_DIR"/*.pdb 2>/dev/null | wc -l) present"
fi

# --- Config from the manifest (in the cloned repo) ---
MAN="$SPA_REPO/$MANIFEST_REL"
[ -f "$MAN" ] || { log "FATAL: manifest $MAN not found"; exit 1; }
LAM=$(python -c "import json;print(json.load(open('$MAN'))['lambda_scale'])")
# LAMBDAS env overrides the manifest's single lambda with a SWEEP, e.g. LAMBDAS="1.5,2" -> eval.lambda_scale=[1.5,2].
# baseline (lambda=0) is ALWAYS run via eval.conditions=[baseline,spa]; one spa arm is produced per swept lambda.
# This is the same lambda-list path results/96 (row68) swept through run_flywheel.py. plan/153 §9 #4 (G0 λ-extend).
LAM="${LAMBDAS:-$LAM}"
RESTAG=""; [ -n "${LAMBDAS:-}" ] && RESTAG="_lam$(echo "$LAMBDAS" | tr ',' '-')"  # sweep results go to a distinct name, never clobber the {0,1} run
# A LAMBDAS sweep is ADDITIVE: the lambda=0 ("no SPA") baseline already exists from the {0,1} run, so by
# default a sweep runs SPA-ONLY arms (eval.conditions=[spa]) and the aggregator differences them against the
# stored baseline. Set CONDITIONS="[baseline,spa]" to force a fresh baseline. plan/153 §10.4 (additive extend).
if [ -n "${CONDITIONS:-}" ]; then CONDS="$CONDITIONS";
elif [ -n "${LAMBDAS:-}" ]; then CONDS="[spa]";
else CONDS="[baseline,spa]"; fi
K=$(python -c "import json;print(json.load(open('$MAN'))['num_designs'])")
NSEQ=$(python -c "import json;print(json.load(open('$MAN'))['num_seqs'])")
if [ "$STAGE" = "designability" ]; then SEEDS="${SEEDS:-[0]}"; else SEEDS="${SEEDS:-$(python -c "import json;print(json.load(open('$MAN'))['seeds'])")}"; fi
[ -n "${K_OVERRIDE:-}" ] && K="$K_OVERRIDE"
export SUBSET_IDS="${SUBSET_IDS:-}"   # comma list of fold ids -> run only these (region split / smoke); empty = all 28
OF3_BATCH_SHIM="$SPA_REPO/scripts/eval/of3_batch_patch.py"
STEM(){ echo "AF-$1-F1-model_v4_esmfold_v1"; }
log "config: stage=$STAGE spa_ckpt=$SPA_CKPT_REL lambda=$LAM conditions=$CONDS K=$K N=$NSEQ seeds=$SEEDS arm=$ARM subset=${SUBSET_IDS:-ALL} restag=${RESTAG:-none}"

# --- plan/167 SWEEP + LANING knobs (default off = legacy serial single-arm behaviour) ---
SCALAR_LAMBDA="${SCALAR_LAMBDA:-}"   # set=1 -> each lambda is a SCALAR cell (eval.lambda_scale=<x>, not a list), per-lambda out dir
FOLD_LANES="${FOLD_LANES:-1}"        # >1 -> run this many (fold,lambda) cells CONCURRENTLY on the one 80 GiB H100
if [ -n "$SCALAR_LAMBDA" ]; then LAM_CELLS="$(echo "$LAM" | tr ',' ' ')"; else LAM_CELLS="$LAM"; fi
if [ "$FOLD_LANES" -gt 1 ]; then
  # VRAM-safe P: reserved MiB ~= 1643 + 0.1573*L^2 (measured gen footprint incl. model; dev plan/100 3.5), 80 GiB budget.
  MAXL=$(python -c "import json;print(max(p['length'] for p in json.load(open('$MAN'))['prompts']))")
  PMAX=$(python -c "print(int(81920/(1643+0.1573*$MAXL**2)))")
  log "FOLD_LANES=$FOLD_LANES; footprint-safe P at the longest fold L=$MAXL is ~$PMAX (80 GiB budget); the smoke validates VRAM"
  [ "$FOLD_LANES" -gt "$PMAX" ] && log "⚠️ FOLD_LANES ($FOLD_LANES) > footprint-safe ~$PMAX at L=$MAXL; OOM risk, rely on the smoke"
  # The fold-lanes run CONCURRENTLY, so the per-process generation mutex (spa.eval.gpu_lock, engaged by
  # run_flywheel via flywheel.py:37) would SERIALIZE them (plan/167 §11 bug 1: the cancelled smoke showed
  # lane 2 waiting on lane 1's lock). Disable it: the lanes are VRAM-bounded by the footprint-safe P above,
  # which is exactly what the mutex otherwise guards. SPA_GEN_LOCK_REASON is required (gpu_lock.py:61).
  export SPA_GEN_LOCK=0
  export SPA_GEN_LOCK_REASON="FOLD_LANES=$FOLD_LANES VRAM-bounded by footprint-safe P~$PMAX on the 80GiB H100 (plan/167 §11); concurrent generation is safe"
  log "FOLD_LANES>1: generation mutex DISABLED so the lanes run concurrently (VRAM-bounded, not serialized)"
fi

# --- DYNAMIC VRAM-BUDGETED fold-laning (plan/100 §6a.2a: the A5000 spa_pmax approach, ported to the H100) ---
# Instead of a FIXED FOLD_LANES, bound concurrency by each fold's RFD3-gen footprint so SHORT folds pack
# denser (5-10 lanes) while the longest self-cap (~3 at L=400). Same formula; a cell launches ONLY if it
# still fits, so concurrency is order-independent and never OOMs regardless of the cell-list order.
DYNAMIC_LANES="${DYNAMIC_LANES:-}"               # set=1 -> VRAM-budgeted concurrency (overrides FOLD_LANES)
VRAM_BUDGET_MIB="${VRAM_BUDGET_MIB:-78000}"      # 80 GiB minus margin; the formula over-predicts vs measured (probe 648101150398087168: L=400 25.12 GiB reserved vs formula 26.0)
if [ -n "$DYNAMIC_LANES" ]; then
  export SPA_GEN_LOCK=0
  export SPA_GEN_LOCK_REASON="DYNAMIC_LANES: concurrency VRAM-bounded by 1643+0.1573*L^2 <= ${VRAM_BUDGET_MIB} MiB (plan/100 §6a.2a); concurrent generation is safe"
  log "DYNAMIC_LANES on: per-fold footprint 1643+0.1573*L^2, budget ${VRAM_BUDGET_MIB} MiB; gen mutex disabled"
elif [ "${FOLD_LANES:-1}" -gt 1 ]; then
  # ⛔ ANTI-REVERT TRIPWIRE (Gregg, 2026-12-18): a FIXED FOLD_LANES on an H100 gen job is a recurring
  # mistake. It is capped by the LONGEST fold (e.g. 3 at L=400) and UNDER-USES the card on shorter folds
  # (L=204 fits ~9). The A5000's dynamic laning is PROVEN and PORTS here (plan/100 §6a.2a).
  log "⚠️⚠️ FIXED FOLD_LANES=$FOLD_LANES on an H100 gen job UNDER-USES the card (short folds pack 5-10)."
  log "⚠️⚠️ Prefer DYNAMIC_LANES=1 (plan/100 §6a.2a). Fixed is a KNOWN recurring revert; use it only on purpose."
fi
declare -A _LANE_COST=()   # background pid -> its footprint MiB (so a finishing lane frees exactly its share)
_LANE_MIB=0
_footprint_mib(){ python -c "print(int(1643+0.1573*$1*$1))"; }
_reap_lanes(){ local p; for p in "${!_LANE_COST[@]}"; do kill -0 "$p" 2>/dev/null || { _LANE_MIB=$((_LANE_MIB-${_LANE_COST[$p]})); unset '_LANE_COST[$p]'; }; done; }
# _launch_budgeted <L> <cmd...> : wait until <cmd>'s footprint fits the remaining budget, then launch in background.
_launch_budgeted(){ local L=$1; shift; local c; c=$(_footprint_mib "$L"); _reap_lanes
  while [ "${#_LANE_COST[@]}" -gt 0 ] && [ $((_LANE_MIB + c)) -gt "$VRAM_BUDGET_MIB" ]; do sleep 2; _reap_lanes; done
  "$@" & local pid=$!; _LANE_COST[$pid]=$c; _LANE_MIB=$((_LANE_MIB + c))
  log "  lane+ pid=$pid L=$L cost=${c}MiB in-flight=${#_LANE_COST[@]} mib=${_LANE_MIB}/${VRAM_BUDGET_MIB}"
}

# --- Per-(fold,lambda)-cell loop (id<TAB>length), fold-laned FOLD_LANES at a time ---
python -c "import json,os
sub=set(x for x in os.environ.get('SUBSET_IDS','').split(',') if x)
for p in json.load(open('$MAN'))['prompts']:
    if not sub or p['id'] in sub: print(p['id']+chr(9)+str(p['length']))" > "$OUT/prompts.tsv"
spa_require_sampler_arm "${BASH_SOURCE[0]}"   # expands $ARM -> SAMPLER_ARGS (same as run_eval.sh)
# run ONE (fold, lambda) cell. run_cell <id> <len> <lam> <po> <rtag>
run_cell () {
  local id=$1 len=$2 lam=$3 po=$4 rtag=$5 stem; stem="$(STEM "$id")"
  local pt="$ESM3_CACHE_DIR/$stem.pt" pdb="$PDB_DIR/$stem.pdb"
  [ -f "$pt" ]  || { log "$id/l$lam FAILED: cache tensor missing ($pt)"; return 1; }
  # GEN_ONLY (design B) needs no reference PDB: adherence is scored later on the A5000, not inline here.
  [ -n "$GEN_ONLY" ] || [ -f "$pdb" ] || { log "$id/l$lam FAILED: reference PDB missing ($pdb)"; return 1; }
  local LAMARG CONDARG
  # SCALAR_LAMBDA: config-authoritative scalar (plan/167); else the legacy list [$lam] (name-lambda path).
  if [ -n "$SCALAR_LAMBDA" ]; then LAMARG="eval.lambda_scale=$lam"; CONDARG="eval.conditions=[spa]";
  else LAMARG="eval.lambda_scale=[$lam]"; CONDARG="eval.conditions=$CONDS"; fi
  log "cell $id/l$lam (L=$len, soft-only self-prompt, stage=$STAGE)"
  local ARGS=( variant=C_n_by_1536 hardware=cloud_h100
         "$CONDARG" "$LAMARG"
         "eval.num_designs=$K" "eval.seeds=$SEEDS"
         "${SAMPLER_ARGS[@]}"
         eval.deterministic=true
         "eval.ckpt=/workspace/weights/spa.pt"
         "eval.prompt_cache=$pt" "eval.prompt_id=$id"
         "eval.length=$len"
         "paths.rfd3_ckpt=/workspace/weights/rfd3_latest.ckpt"
         "eval.out_dir=$po" )
  # Inline adherence needs the reference structure; GEN_ONLY omits it so flywheel skips adherence
  # (flywheel.py:223-226 prints "skipping adherence" and generates cleanly) and we score locally. §11 design B.
  [ -z "$GEN_ONLY" ] && ARGS+=( "+eval.flywheel.prompt_struct=$pdb" )
  if [ "$STAGE" = "designability" ]; then
    ARGS+=( "eval.proteinmpnn.num_seqs=$NSEQ" "paths.proteinmpnn_repo=$MPNN_REPO"
            "+eval.flywheel.refolder._target_=spa.eval.openfold3.OF3Refolder"
            "+eval.flywheel.refolder.ckpt_path=/workspace/weights/of3-p2-155k.pt"
            "+eval.flywheel.refolder.out_dir=$po" )
    if [ "${REFOLD_DETERMINISTIC:-0}" = "1" ]; then
      # contract v3 (plan/170 §8b): bs=1, deterministic refolder, NO batch shim. OF3Refolder RAISES if
      # deterministic=true with a shim (src/spa/eval/openfold3.py:133-140). P=3 is via FOLD_LANES, free
      # under v3 (the reproducibility identity is per-call, not per-batch). Pools with the v3 corpus
      # (results/63/101/117). Verify the 'contract v3' banner in of3_subprocess.log after the run.
      ARGS+=( "+eval.flywheel.refolder.deterministic=true"
              "+eval.flywheel.refolder.runner_yaml=$SPA_REPO/configs/of3/of3_nokernel.yml" )
    else
      # bs=8 NON-deterministic (legacy default, unchanged): batch_patch_shim + of3_nokernel_bs8.yml
      # (data_module_args.batch_size=8) + deterministic=false.
      ARGS+=( "+eval.flywheel.refolder.deterministic=false"
              "+eval.flywheel.refolder.runner_yaml=$SPA_REPO/configs/of3/of3_nokernel_bs8.yml"
              "+eval.flywheel.refolder.batch_patch_shim=$OF3_BATCH_SHIM" )
    fi
  else
    ARGS+=( "eval.flywheel.inverse_fold=false" )
  fi
  mkdir -p "$po"
  if [ -n "${DRY_RUN:-}" ]; then
    python "$SPA_REPO/scripts/eval/run_flywheel.py" --cfg job "${ARGS[@]}" >/dev/null 2>"$po.dry.err" \
      && { log "$id/l$lam DRY_RUN parse OK"; touch "$po/.CELL_DONE"; } || { log "$id/l$lam DRY_RUN parse FAILED"; tail -5 "$po.dry.err" >&2; return 1; }
    spa_push_results "$po" "$RESULTS_URI/$STAGE/cells" "$PUSH_MODE"   # prints the planned upload under DRY_RUN
    return 0
  fi
  python "$SPA_REPO/scripts/eval/run_flywheel.py" "${ARGS[@]}" </dev/null \
    && { gcloud storage cp "$po/flywheel_results.json" "$RESULTS_URI/$STAGE/$id$rtag.json" 2>/dev/null; \
         spa_push_results "$po" "$RESULTS_URI/$STAGE/cells" "$PUSH_MODE"; \
         touch "$po/.CELL_DONE"; log "$id/l$lam OK -> $RESULTS_URI/$STAGE/$id$rtag.json + structures"; } \
    || { log "$id/l$lam FAILED (continuing)"; return 1; }
}

# --- HARD⊕SOFT (plan/168): one (fold,count) cell = BOTH arms (baseline λ0 motif-only + spa λ1 motif⊕soft).
#     The motif (one contiguous unit for count=1, two segments for count=2) is pinned in both arms; the soft
#     prompt masks the motif rows (non-overlap, self_prompt=true). GEN_ONLY design B: no inline adherence,
#     no refold; adherence + design-side motif_rmsd are scored on the A5000. run_motif_cell <id> <len> <count> <contig> <po> ---
run_motif_cell () {
  local id=$1 len=$2 cnt=$3 contig=$4 po=$5 stem; stem="$(STEM "$id")"
  local pt="$ESM3_CACHE_DIR/$stem.pt" pdb="$MOTIF_PDB_DIR/$id.pdb"
  [ -f "$pt" ]  || { log "$id/c$cnt FAILED: cache tensor missing ($pt)"; return 1; }
  [ -f "$pdb" ] || { log "$id/c$cnt FAILED: motif source PDB missing ($pdb)"; return 1; }
  log "motif cell $id/c$cnt (L=$len, hard⊕soft, baseline+spa λ1, contig=$contig)"
  # NB: eval.length is NOT set; the motif contig sets the design length (== prompt N, M=N mask). plan/168.
  local ARGS=( variant=C_n_by_1536 hardware=cloud_h100
         "eval.conditions=$MOTIF_CONDITIONS" "eval.lambda_scale=[$MOTIF_LAMBDA]"
         "eval.num_designs=$K" "eval.seeds=$SEEDS"
         "${SAMPLER_ARGS[@]}" eval.deterministic=true
         "eval.ckpt=/workspace/weights/spa.pt"
         "eval.prompt_cache=$pt" "eval.prompt_id=$id"
         "+eval.motif.source_pdb=$pdb" "+eval.motif.contig='$contig'" "+eval.motif.self_prompt=$MOTIF_SELF_PROMPT"
         "paths.rfd3_ckpt=/workspace/weights/rfd3_latest.ckpt"
         "eval.out_dir=$po" )
  # STAGE=designability: add ProteinMPNN -> OpenFold3 (self-consistency scRMSD), mirroring the soft-only
  # run_cell (:207-225). No prompt_struct (whole-chain adherence is the separate results/118 balanced-120
  # measurement); designability needs none (flywheel.py:277,288). Adherence keeps inverse_fold=false,
  # byte-unchanged. (plan/172 §3: this is the one new piece, porting the designability stage into the motif cell.)
  if [ "$STAGE" = "designability" ]; then
    ARGS+=( "eval.proteinmpnn.num_seqs=$NSEQ" "paths.proteinmpnn_repo=$MPNN_REPO"
            "+eval.flywheel.refolder._target_=spa.eval.openfold3.OF3Refolder"
            "+eval.flywheel.refolder.ckpt_path=/workspace/weights/of3-p2-155k.pt"
            "+eval.flywheel.refolder.out_dir=$po" )
    if [ "${REFOLD_DETERMINISTIC:-0}" = "1" ]; then
      # contract v3 (plan/170 §8b): bs=1, deterministic refolder, NO batch shim; P=3 via FOLD_LANES (free
      # under v3). OF3Refolder RAISES if deterministic=true with a shim (openfold3.py:134-140). Verify the
      # 'contract v3' banner after the run (asserted below, before the motif block's exit).
      ARGS+=( "+eval.flywheel.refolder.deterministic=true"
              "+eval.flywheel.refolder.runner_yaml=$SPA_REPO/configs/of3/of3_nokernel.yml" )
    else
      # bs=8 NON-deterministic (legacy default): batch_patch_shim + of3_nokernel_bs8.yml.
      ARGS+=( "+eval.flywheel.refolder.deterministic=false"
              "+eval.flywheel.refolder.runner_yaml=$SPA_REPO/configs/of3/of3_nokernel_bs8.yml"
              "+eval.flywheel.refolder.batch_patch_shim=$OF3_BATCH_SHIM" )
    fi
  else
    ARGS+=( "eval.flywheel.inverse_fold=false" )
  fi
  mkdir -p "$po"
  if [ -n "${DRY_RUN:-}" ]; then
    python "$SPA_REPO/scripts/eval/run_flywheel.py" --cfg job "${ARGS[@]}" >/dev/null 2>"$po.dry.err" \
      && { log "$id/c$cnt DRY_RUN parse OK"; touch "$po/.CELL_DONE"; } || { log "$id/c$cnt DRY_RUN parse FAILED"; tail -6 "$po.dry.err" >&2; return 1; }
    spa_push_results "$po" "$RESULTS_URI/hardsoft/cells" "$PUSH_MODE"
    return 0
  fi
  if python "$SPA_REPO/scripts/eval/run_flywheel.py" "${ARGS[@]}" </dev/null; then
    # designability: upload the per-cell metrics JSON to the soft-only run_cell layout so VERIFY/aggregation
    # find it; the refold .cif tree rides the desig push below (spa_push_results cp -r). Adherence (no JSON
    # path here) is unchanged.
    # ⛔ FIX 2026-12-24 (plan/172 §4b, results/128 §4): dest = $(basename "$po").json, which MATCHES the cells/
    # dir name ($OUT/<id>_c<cnt>[_l<λ>], set at the loop below). The OLD dest ${id}_c${cnt}.json dropped λ, so a
    # MOTIF_LAMBDAS SWEEP (per-λ loop) overwrote one file per fold and only the LAST λ survived here (the per-λ
    # data still lived complete under cells/, which is why row-7 results/128 was unaffected: it reads cells/).
    # Deriving from $po (a function ARG, not the shared global $MOTIF_LAMBDA) is both λ-correct and RACE-FREE
    # under FOLD_LANES>1, and byte-identical to the old name for a SINGLE-λ run (po has no _l suffix then), so
    # results/118/120's aggregators that read <id>_c<cnt>.json are unaffected.
    [ "$STAGE" = "designability" ] && gcloud storage cp "$po/flywheel_results.json" "$RESULTS_URI/$STAGE/$(basename "$po").json" 2>/dev/null
    spa_push_results "$po" "$RESULTS_URI/hardsoft/cells" "$PUSH_MODE"; touch "$po/.CELL_DONE"
    log "$id/c$cnt OK -> structures"
  else
    log "$id/c$cnt FAILED (continuing)"; return 1
  fi
}

if [ -n "$MOTIF_MANIFEST" ]; then
  MMAN="$SPA_REPO/$MOTIF_MANIFEST"
  [ -f "$MMAN" ] || { log "FATAL: motif manifest $MMAN not found"; exit 1; }
  # ⛔ K/N/SEEDS come from the MOTIF manifest, NOT the soft-only MANIFEST_REL default. The programme is
  # K=1 × 8 seeds (plan/100); reading them from manifest_longfold_steer.json gave K=8 × 2 seeds, which is
  # a different reproducibility identity and not poolable with the K=1 short half. Override here.
  # ⛔ UNCONDITIONAL (not :-): line ~128 already set K/SEEDS from the soft-only MANIFEST_REL default
  # (K=8, seeds=[0,1]), so a `${SEEDS:-...}` would keep that stale value. The motif manifest is
  # authoritative for this experiment (K=1 × 8 seeds, plan/100). Override to pass MOTIF_SEEDS for a subset.
  K=$(python -c "import json;print(json.load(open('$MMAN')).get('num_designs',1))")
  # NSEQ: env override wins (plan/172 designability runs N=4, ~half the H100 cost), else the motif manifest's
  # num_seqs. MOTIF_NSEQ was captured at the top before the soft-only block overwrote NSEQ.
  NSEQ="${MOTIF_NSEQ:-$(python -c "import json;print(json.load(open('$MMAN')).get('num_seqs',8))")}"
  SEEDS="${MOTIF_SEEDS:-$(python -c "import json;print(json.load(open('$MMAN')).get('seeds',[0,1,2,3,4,5,6,7]))")}"
  log "motif mode K/N/SEEDS from $MOTIF_MANIFEST: K=$K N=$NSEQ seeds=$SEEDS (plan/100 K=1 identity)"
  # (fold,count) cell list: id<TAB>len<TAB>count<TAB>contig, honouring SUBSET_IDS + MOTIF_COUNTS.
  MOTIF_COUNTS="$MOTIF_COUNTS" python -c "import json,os
sub=set(x for x in os.environ.get('SUBSET_IDS','').split(',') if x)
counts=os.environ['MOTIF_COUNTS'].split()
for p in json.load(open('$MMAN'))['prompts']:
    if sub and p['id'] not in sub: continue
    for c in counts:
        key='count%s_contig'%c
        if key in p: print(p['id']+chr(9)+str(p['length'])+chr(9)+c+chr(9)+p[key])" > "$OUT/motif_cells.tsv"
  nm=$(wc -l < "$OUT/motif_cells.tsv")
  log "HARD⊕SOFT mode (plan/168): $nm (fold,count) cells, counts=$MOTIF_COUNTS, FOLD_LANES=$FOLD_LANES, subset=${SUBSET_IDS:-ALL}"
  ncell=0
  MOTIF_LAMBDAS="${MOTIF_LAMBDAS:-$MOTIF_LAMBDA}"   # comma/space list -> sweep λ in ONE job; default = single MOTIF_LAMBDA (backward compat)
  _nlam=$(printf '%s' "${MOTIF_LAMBDAS//,/ }" | wc -w)
  for mlam in ${MOTIF_LAMBDAS//,/ }; do
    MOTIF_LAMBDA="$mlam"
    [ "$_nlam" -gt 1 ] && log "===== motif λ=$mlam ($(wc -l < "$OUT/motif_cells.tsv") folds) ====="
    while IFS=$'\t' read -r id len cnt contig; do
      [ -z "$id" ] && continue
      ncell=$((ncell+1))
      if [ "$_nlam" -gt 1 ]; then po="$OUT/${id}_c${cnt}_l${mlam}"; else po="$OUT/${id}_c${cnt}"; fi
      if [ -n "$DYNAMIC_LANES" ]; then
        _launch_budgeted "$len" run_motif_cell "$id" "$len" "$cnt" "$contig" "$po"
      elif [ "$FOLD_LANES" -gt 1 ]; then
        run_motif_cell "$id" "$len" "$cnt" "$contig" "$po" &
        while [ "$(jobs -rp | wc -l)" -ge "$FOLD_LANES" ]; do wait -n; done
      else
        run_motif_cell "$id" "$len" "$cnt" "$contig" "$po"
      fi
    done < "$OUT/motif_cells.tsv"
  done
  wait
  ok=$(find "$OUT" -name .CELL_DONE 2>/dev/null | wc -l)
  log "===== HARDSOFT-PERCLASS (plan/168) DONE: $ok/$ncell cells -> $RESULTS_URI/hardsoft ====="
  # contract-v3 assertion (plan/170 §8b/§8f): the soft-only dispatch below has the identical check, but the
  # motif path exits here first, so assert it here too. When a deterministic refold was REQUESTED, verify the
  # banner actually FIRED (the effect, not the request). Fail LOUD on any stock/v2 or degraded refold.
  if [ "$STAGE" = "designability" ] && [ "${REFOLD_DETERMINISTIC:-0}" = "1" ]; then
    LOGS=$(find "$OUT" -name of3_subprocess.log 2>/dev/null | wc -l)
    V3=$(grep -rl 'contract v3' "$OUT" --include=of3_subprocess.log 2>/dev/null | wc -l)
    DEGRADE=$(grep -rl 'no datapoint identity' "$OUT" --include=of3_subprocess.log 2>/dev/null | wc -l)
    log "contract-v3 check: of3_subprocess.log=$LOGS carry 'contract v3'=$V3 degradation=$DEGRADE"
    [ "$LOGS" -gt 0 ]     || { log "⛔ no OF3 subprocess logs: cannot confirm contract v3"; exit 1; }
    [ "$V3" -eq "$LOGS" ] || { log "⛔ contract-v3 banner MISSING in $((LOGS-V3)) of $LOGS refold logs: STOCK/v2 risk"; exit 1; }
    [ "$DEGRADE" -eq 0 ]  || { log "⛔ $DEGRADE refold logs show contract-v3 DEGRADATION ('no datapoint identity')"; exit 1; }
    log "✅ contract v3 confirmed in all $LOGS refold logs; no degradation."
  fi
  exit 0
fi

# --- dispatch: (fold x lambda) cells, FOLD_LANES at a time (default FOLD_LANES=1 = serial, legacy) ---
ncell=0
while IFS=$'\t' read -r id len; do
  for lam in $LAM_CELLS; do
    ncell=$((ncell+1))
    if [ -n "$SCALAR_LAMBDA" ]; then po="$OUT/${id}_l${lam}"; rtag="_l${lam}"; else po="$OUT/$id"; rtag="$RESTAG"; fi
    if [ -n "$DYNAMIC_LANES" ]; then
      _launch_budgeted "$len" run_cell "$id" "$len" "$lam" "$po" "$rtag"
    elif [ "$FOLD_LANES" -gt 1 ]; then
      run_cell "$id" "$len" "$lam" "$po" "$rtag" &
      while [ "$(jobs -rp | wc -l)" -ge "$FOLD_LANES" ]; do wait -n; done
    else
      run_cell "$id" "$len" "$lam" "$po" "$rtag"
    fi
  done
done < "$OUT/prompts.tsv"
wait
ok=$(find "$OUT" -name .CELL_DONE 2>/dev/null | wc -l)
log "===== LONGFOLD-STEER $STAGE DONE: $ok/$ncell cells -> $RESULTS_URI/$STAGE ====="

# --- contract-v3 assertion (plan/170 §8b): when the deterministic refolder was REQUESTED, verify the
# banner actually FIRED (the effect, not the request; root CLAUDE.md "provenance proves requested, not
# effect"). Fail the job LOUD if any refold is stock/v2 or degraded. Banner strings match the local
# short driver (run_perclass_short_l01_designability.sh); same OF3Refolder code path. ---
if [ "$STAGE" = "designability" ] && [ "${REFOLD_DETERMINISTIC:-0}" = "1" ]; then
  LOGS=$(find "$OUT" -name of3_subprocess.log 2>/dev/null | wc -l)
  V3=$(grep -rl 'contract v3' "$OUT" --include=of3_subprocess.log 2>/dev/null | wc -l)
  DEGRADE=$(grep -rl 'no datapoint identity' "$OUT" --include=of3_subprocess.log 2>/dev/null | wc -l)
  log "contract-v3 check: of3_subprocess.log=$LOGS carry 'contract v3'=$V3 degradation=$DEGRADE"
  [ "$LOGS" -gt 0 ]     || { log "⛔ no OF3 subprocess logs: cannot confirm contract v3"; exit 1; }
  [ "$V3" -eq "$LOGS" ] || { log "⛔ contract-v3 banner MISSING in $((LOGS-V3)) of $LOGS refold logs: STOCK/v2 risk"; exit 1; }
  [ "$DEGRADE" -eq 0 ]  || { log "⛔ $DEGRADE refold logs show contract-v3 DEGRADATION ('no datapoint identity')"; exit 1; }
  log "✅ contract v3 confirmed in all $LOGS refold logs; no degradation."
fi
