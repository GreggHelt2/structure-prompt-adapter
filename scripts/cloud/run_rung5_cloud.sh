#!/usr/bin/env bash
# In-container rung5 LONG-arm per-class SINGLE-REGION composition on the H100 (dev plan/176 row 10, spec
# 174 §9.3): 1 soft region (R1->G1) + 1 hard pinned motif + a free R2 tail, one design, per fold class.
# The single-region reduction of run_rung6b_cloud.sh; adapted from it with three changes: (1) iterate single
# FOLDS (one G1 per cell) not cross-class PAIRS, (2) R2 is FREE (g2=g1 placeholder, r2_len=R2_FREE_LEN=16),
# (3) emit all 4 arms via TWO probe_two_steer invocations per (fold,seed), both --cells free:free,g1:free:
#   motif-present {free:free=motif-only, g1:free=soft⊕motif}  --no-motif {free:free=free, g1:free=soft-only}.
#
# Geometry: [R1 | spacer16 | Fixed Motif (A2-20, 19 aa) | spacer16 | R2(free 16)], L=|G1|+67. Steered R1 λ
# held at LAMBDAS (=1). Sampler ARM=rfd3 (200/γ₀0.6/step1.5), --deterministic (contract-v3 gen), K=1.
#   STAGE=adherence     : gen-only (probe_two_steer, NO OF3) -> design PDBs + per-cell provenance + manifest.
#   STAGE=designability : (plan/176 row 14, GATED) refold the g1_free PDBs (soft⊕motif arm). Row 14 governs
#                         full 4-arm coverage; this branch is dormant for the row-10 adherence run.
# PERSISTENCE: every artifact pushed to RESULTS_URI. NOT set -e: one cell failing must not abort the sweep.
# Submit via submit_m1breadth_job.sh RUN_SCRIPT=run_rung5_cloud.sh FOLDS=<comma G1 ids> (its FOLDS/MOTIF/
# SPA_CKPT_URI/PREP_URI/RESULTS_URI passthrough already covers this). DRAFT -> DRY_RUN then a 1-fold smoke.
set -uo pipefail

PROJECT="${PROJECT:-spa-dev-499900}"
BUCKET="${BUCKET:-gs://genomancer-spa-cache}"
PREP_URI="${PREP_URI:-$BUCKET/eval/rung5/prep}"                 # AF-<id>-...pdb for every G1 and the motif source
RESULTS_URI="${RESULTS_URI:-$BUCKET/eval/rung5/results}"
RFD3_CKPT_URI="${RFD3_CKPT_URI:-$BUCKET/weights/rfd3_latest.ckpt}"
OF3_CKPT_URI="${OF3_CKPT_URI:-$BUCKET/weights/of3-p2-155k.pt}"
SPA_CKPT_URI="${SPA_CKPT_URI:-$BUCKET/checkpoints/spa-Nx1536-uncond/spa_C_final.pt}"   # ⭐ UNCOND (not multigran)
SPA_REPO="${SPA_REPO:-/opt/spa}"
MPNN_REPO="${MPNN_REPO:-/opt/ProteinMPNN}"

STAGE="${STAGE:-adherence}"                                      # adherence | designability
# ⭐ FOLDS = comma list of single G1 ids (each design = one fold; R2 is free). Replaces rung6b's PAIRS.
FOLDS="${FOLDS:-}"
MOTIF="${MOTIF:-A0A2X2KHU0:A2-20}"                               # the fixed pinned motif <uniprot>:<seg> (19 aa, poster)
LAMBDAS="${LAMBDAS:-1}"                                          # steered R1 lambda (operating point)
R2_FREE_LEN="${R2_FREE_LEN:-16}"                                 # unsteered R2 free tail (plan/176 row 10)
INNER_SPACER="${INNER_SPACER:-16}"; TERM_SPACER="${TERM_SPACER:-0}"
K="${K:-1}"; NSEQ="${NSEQ:-8}"; SEEDS="${SEEDS:-0,1,2,3,4,5,6,7}"
OF3_BATCH_SIZE="${OF3_BATCH_SIZE:-8}"
ARM="${ARM:-rfd3}"                                              # sampler arm: rfd3 = 200/0.6/1.5
PREP=/workspace/prep; OUT=/workspace/rung5

log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
manifest(){ local out="$1"; shift; python -c 'import json,sys; open(sys.argv[1],"w").write(json.dumps(dict(kv.split("=",1) for kv in sys.argv[2:]),indent=2)+"\n")' "$out" "$@"; }
glen(){ python -c "import sys;sys.path.insert(0,'$SPA_REPO/src');from spa.eval.score import _as_struct,_ca_array;print(len(_ca_array(_as_struct('$PREP/AF-$1-F1-model_v4_esmfold_v1.pdb'))))"; }

export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/nvidia/bin:${PATH}"; ldconfig 2>/dev/null || true
python -c "import torch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"
[ "$STAGE" = "designability" ] && conda run -n spa-verify-of3 python -c "import triton; print('OF3 env: triton', triton.__version__)"

[ -d "$SPA_REPO/.git" ] || git clone --depth 1 --branch "${REPO_REF:-main}" "${REPO_URL:-https://github.com/GreggHelt2/structure-prompt-adapter}" "$SPA_REPO"
pip install -e "$SPA_REPO" --no-deps -q
[ -d "$MPNN_REPO" ] || git clone --depth 1 https://github.com/dauparas/ProteinMPNN "$MPNN_REPO"

mkdir -p /workspace/weights "$PREP" "$OUT"
gcloud storage cp "$RFD3_CKPT_URI" /workspace/weights/rfd3_latest.ckpt
gcloud storage cp "$SPA_CKPT_URI"  /workspace/weights/spa_uncond.pt
[ "$STAGE" = "designability" ] && gcloud storage cp "$OF3_CKPT_URI" /workspace/weights/of3-p2-155k.pt
gcloud storage cp "$PREP_URI/*" "$PREP/" 2>/dev/null || gcloud storage cp -r "$PREP_URI/." "$PREP/"

export RFD3_CKPT=/workspace/weights/rfd3_latest.ckpt
export OF3_CKPT=/workspace/weights/of3-p2-155k.pt
if [ "$STAGE" = "designability" ]; then export OF3_RUNNER_YAML="$SPA_REPO/configs/of3/of3_nokernel.yml"; fi
export PROTEINMPNN_REPO="$MPNN_REPO"
export SPA_PROMPT_CACHE=/workspace/prompt_cache; mkdir -p "$SPA_PROMPT_CACHE"
# ⭐ ESM3 CACHE REUSE (dev plan/177, Gregg 2026-12-25): hydrate the PUBLISHED perclass_chosen_v1 cache and
# bridge <id>.pt -> AF-<id>-...pt (probe_two_steer's SPA_PROMPT_CACHE key). A fresh encode is byte-identical
# (dev 174 §10.1); misses fall back to a fresh in-container encode. Set CACHE_TAR= (empty) to disable.
CACHE_TAR="${CACHE_TAR:-$BUCKET/prompt_caches/perclass_chosen_v1.tar}"
if [ -n "$CACHE_TAR" ] && gcloud storage cp "$CACHE_TAR" /workspace/pc.tar 2>/dev/null; then
  mkdir -p /workspace/pc && tar -xf /workspace/pc.tar -C /workspace/pc
  n=0
  while IFS= read -r pt; do
    id=$(basename "$pt" .pt)
    ln -sf "$pt" "$SPA_PROMPT_CACHE/AF-${id}-F1-model_v4_esmfold_v1.pt"
    n=$((n+1))
  done < <(find /workspace/pc -name '*.pt')
  log "ESM3 cache reuse: bridged $n folds from perclass_chosen_v1 (no re-encode; misses fall back to fresh)"
else
  log "ESM3 cache: fresh in-container encode (CACHE_TAR unset or not fetched: '$CACHE_TAR')"
fi
SPA_CKPT=/workspace/weights/spa_uncond.pt
MID="${MOTIF%%:*}"; MSEG="${MOTIF##*:}"
log "motif=$MID:$MSEG (19aa) ; sampler arm=$ARM (200/0.6/1.5) ; ckpt=UNCOND ; K=$K N=$NSEQ ; R2_free=$R2_FREE_LEN ; stage=$STAGE"

IFS=',' read -ra FR <<< "$FOLDS"
OK=0; TOTAL=0
SEEDLIST=$(tr ',' ' ' <<< "$SEEDS")

if [ "$STAGE" = "adherence" ]; then
# ---- ADHERENCE (gen): per (fold, seed, {motif,nomotif}); 4 arms via 2 probe_two_steer invocations/cell ----
for G1 in "${FR[@]}"; do
  [ -n "$G1" ] || { log "  [skip] empty fold id"; continue; }
  R1_LEN=$(glen "$G1") || { log "  [skip] cannot read |$G1|"; continue; }
  G2="$G1"; R2_LEN="$R2_FREE_LEN"                                # R2 is FREE: g2 placeholder = g1 (never applied)
  CONTIG="${R1_LEN},${INNER_SPACER},${MSEG},${INNER_SPACER},${R2_LEN}"
  for s in $SEEDLIST; do
    for grp in motif nomotif; do
      TOTAL=$((TOTAL+1))
      NOMOTIF=(); [ "$grp" = "nomotif" ] && NOMOTIF=(--no-motif)
      key="${G1}_${grp}_s${s}"; po="$OUT/adherence/$key"; mkdir -p "$po"
      if python "$SPA_REPO/scripts/eval/probe_two_steer.py" \
           --ckpt "$SPA_CKPT" --rfd3-ckpt "$RFD3_CKPT" --motif-source "$MID" --motif-seg "$MSEG" \
           --g1 "$G1" --r1-len "$R1_LEN" --g2 "$G2" --r2-len "$R2_LEN" \
           --r1-lambda "$LAMBDAS" --r2-lambda "$LAMBDAS" --inner-spacer "$INNER_SPACER" --term-spacer "$TERM_SPACER" \
           "${NOMOTIF[@]}" --cells "free:free,g1:free" --num-designs "$K" --seed "$s" \
           --deterministic --sampler-arm "$ARM" --pdb-dir "$PREP" --out-dir "$po" </dev/null; then
        manifest "$po/manifest.json" stage=adherence g1_soft_prompt="$G1" r1_len="$R1_LEN" \
          r2_free_len="$R2_LEN" motif_source="$MID" motif_segment="$MSEG" arm_group="$grp" \
          r1_lambda="$LAMBDAS" seed="$s" inner_spacer="$INNER_SPACER" term_spacer="$TERM_SPACER" \
          contig="$CONTIG" sampler_arm="$ARM" num_designs="$K" ckpt=UNCOND \
          spa_ckpt="$SPA_CKPT_URI" rfd3_ckpt="$RFD3_CKPT_URI" gcs_cell_prefix="$RESULTS_URI/adherence/cells/$key"
        gcloud storage cp -r "$po" "$RESULTS_URI/adherence/cells/" 2>/dev/null || log "  [warn] push failed $key"
        OK=$((OK+1)); log "  [adh] $key OK"
      else log "  [adh] $key FAILED (continuing)"; fi
    done
  done
done

else
# ---- DESIGNABILITY (refold-EXISTING, contract v3): ALL 4 arms, per (fold, arm) across the seeds ----------
# plan/176 row 14. The gen designs already exist in $RESULTS_URI/adherence/cells (no regeneration). Single-
# region 2x2: 4 arms = {motif,nomotif} adherence group x {free_free,g1_free} cell-arm PDB (results/130):
#   free       = nomotif/free_free (λ0, no motif)   soft_only  = nomotif/g1_free (λ1, no motif)
#   motif_only = motif/free_free   (λ0, Fixed Motif) soft_motif = motif/g1_free  (λ1, composite)
# designable = whole-chain best-of-N Cα scRMSD < 2.0 Å, motif-INDEPENDENT (score.py:793), so the no-motif
# arms pass --no-motif and the motif arms report motif survival. bs=1 + --deterministic = contract v3 (NO
# shim). ONE scorer call per (fold,arm) amortizes the OF3 model-load across the seeds. DES_LANES independent
# bs=1 lanes (laning is throughput-only; the v3 identity is PER-CALL, never per-batch). Mirrors the proven
# run_rung6b_cloud.sh row-15 designability branch. ----
DES_LANES="${DES_LANES:-3}"
ARMS=("free:nomotif:free_free:0" "soft_only:nomotif:g1_free:0" "motif_only:motif:free_free:1" "soft_motif:motif:g1_free:1")

des_arm(){  # <g1> <contig> <aname> <grp> <cellarm> <hasmotif>
  local G1=$1 CONTIG=$2 aname=$3 grp=$4 cellarm=$5 hasmotif=$6 s f
  local pdbs=()
  for s in $SEEDLIST; do
    for f in "$OUT/adherence/${G1}_${grp}_s${s}"/*/"${cellarm}"_*.pdb; do [ -f "$f" ] && pdbs+=("$f"); done
  done
  [ "${#pdbs[@]}" -gt 0 ] || { log "  [des] ${G1}/$aname: no ${cellarm} PDBs (run adherence first)"; return 1; }
  local po="$OUT/designability/${G1}/$aname"; mkdir -p "$po"
  local MOTIFARGS
  if [ "$hasmotif" = "1" ]; then MOTIFARGS=(--contig "$CONTIG" --motif-source "$PREP/AF-${MID}-F1-model_v4_esmfold_v1.pdb"); else MOTIFARGS=(--no-motif); fi
  log "  [des] ${G1}/$aname: ${#pdbs[@]} designs (N=$NSEQ, bs=1, contract v3, motif=$hasmotif)"
  if python "$SPA_REPO/scripts/eval/score_threeway_designability.py" \
       --pdbs "${pdbs[@]}" "${MOTIFARGS[@]}" \
       --num-seqs "$NSEQ" --of3-batch-size 1 --deterministic --out-dir "$po" </dev/null; then
    python3 - "$po/designability.json" "$aname" "$G1" "${pdbs[@]}" <<'PY' 2>/dev/null || true
import json,sys
jf,aname,g1=sys.argv[1:4]; pdbs=sys.argv[4:]
rows=json.load(open(jf))
for i,r in enumerate(rows):
    r["arm"]=aname; r["g1"]=g1
    if i < len(pdbs): r["pdb_path"]=pdbs[i]
json.dump(rows,open(jf,"w"),indent=2,default=str)
PY
    gcloud storage cp -r "$po" "$RESULTS_URI/designability/cells/${G1}/" 2>/dev/null || log "  [warn] push failed ${G1}/$aname"
    log "  [des] ${G1}/$aname OK"; return 0
  else log "  [des] ${G1}/$aname SCORE FAILED (continuing)"; return 1; fi
}

log "designability concurrency: DES_LANES=$DES_LANES (contract-v3 bs=1 lanes)"
for G1 in "${FR[@]}"; do
  [ -n "$G1" ] || continue
  R1_LEN=$(glen "$G1") || { log "  [skip] cannot read |$G1|"; continue; }
  CONTIG="${R1_LEN},${INNER_SPACER},${MSEG},${INNER_SPACER},${R2_FREE_LEN}"
  # ensure both adherence groups (all seeds) are local BEFORE launching this fold's lanes; pull once from GCS.
  for grp in motif nomotif; do for s in $SEEDLIST; do
    c="${G1}_${grp}_s${s}"
    ls "$OUT/adherence/$c"/*/*.pdb >/dev/null 2>&1 && continue
    mkdir -p "$OUT/adherence/$c"
    gcloud storage cp -r "$RESULTS_URI/adherence/cells/$c/*" "$OUT/adherence/$c/" 2>/dev/null \
      || log "  [des] WARN: GCS pull failed for $c"
  done; done
  for armspec in "${ARMS[@]}"; do
    IFS=':' read -r aname grp cellarm hasmotif <<< "$armspec"
    TOTAL=$((TOTAL+1))
    des_arm "$G1" "$CONTIG" "$aname" "$grp" "$cellarm" "$hasmotif" &
    while [ "$(jobs -rp | wc -l)" -ge "$DES_LANES" ]; do wait -n; done
  done
done
wait
OK=$(find "$OUT/designability" -name designability.json 2>/dev/null | wc -l)
fi

log "===== RUNG5 ($STAGE) DONE: $OK/$TOTAL cell(s) staged -> $RESULTS_URI ====="
[ "$OK" -gt 0 ] || { log "FATAL: 0/$TOTAL staged (every cell failed)."; exit 1; }

# contract-v3 assertion (designability): verify the banner FIRED in every refold log (the effect, not the request).
if [ "$STAGE" = "designability" ]; then
  LOGS=$(find "$OUT/designability" -name of3_subprocess.log 2>/dev/null | wc -l)
  V3=$(grep -rl 'contract v3' "$OUT/designability" --include=of3_subprocess.log 2>/dev/null | wc -l)
  log "contract-v3 check: of3_subprocess.log=$LOGS carry 'contract v3'=$V3"
  { [ "$LOGS" -gt 0 ] && [ "$V3" -eq "$LOGS" ]; } || { log "⛔ contract-v3 banner MISSING in $((LOGS-V3)) of $LOGS refold logs: STOCK/v2 risk"; exit 1; }
  log "✅ contract v3 confirmed in all $LOGS refold logs."
fi
