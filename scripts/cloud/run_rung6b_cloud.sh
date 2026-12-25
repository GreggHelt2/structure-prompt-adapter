#!/usr/bin/env bash
# In-container rung6b LONG-arm per-class composition on the H100 (dev plan/177): 2 soft regions
# (R1->G1, R2->G2) + 1 hard pinned motif, one design, per fold class. Ports the A5000 short driver
# (dev scripts/analysis/run_rung6b_perclass_short.sh) to cloud, modeled VERBATIM on run_m1breadth_cloud.sh
# (same boot / CUDA check / hydration / SPA_PROMPT_CACHE, which passed the 2026-12-24 H100 probe), with
# three changes: (1) checkpoint = spa-Nx1536-UNCOND (not multigran), (2) iterate cross-class PAIRS
# (G1:G2, each its own partner) instead of a single held G2, (3) emit all 4 arms via TWO probe_two_steer
# invocations per (pair,seed): motif-present {free:free=motif-only, g1:g2=2soft⊕motif} and --no-motif
# {free:free=free, g1:g2=soft-only}, both at --cells free:free,g1:g2.
#
# Geometry: [R1 | spacer16 | Fixed Motif (A2-20, 19 aa) | spacer16 | R2], L=|G1|+|G2|+51. Steered λ held
# at LAMBDAS/R2_LAMBDAS (core long pairs = λ1/λ1). Sampler ARM=rfd3 (200/γ₀0.6/step1.5), --deterministic
# (contract-v3 gen), K=1.
#   STAGE=adherence     : gen-only (probe_two_steer, NO OF3) -> design PDBs + per-cell provenance + manifest.
#   STAGE=designability : score_threeway_designability.py (ProteinMPNN -> OF3 scRMSD) on the g1_g2 PDBs.
# PERSISTENCE: every artifact (design PDBs, provenance, manifest) pushed to RESULTS_URI (dev plan/177).
# NOT set -e: one cell failing must not abort the sweep. DRAFT -> DRY_RUN then a 1-pair smoke first.
set -uo pipefail

PROJECT="${PROJECT:-spa-dev-499900}"
BUCKET="${BUCKET:-gs://genomancer-spa-cache}"
PREP_URI="${PREP_URI:-$BUCKET/eval/rung6b/prep}"                 # AF-<id>-...pdb for every G1, G2, and the motif source
RESULTS_URI="${RESULTS_URI:-$BUCKET/eval/rung6b/results}"
RFD3_CKPT_URI="${RFD3_CKPT_URI:-$BUCKET/weights/rfd3_latest.ckpt}"
OF3_CKPT_URI="${OF3_CKPT_URI:-$BUCKET/weights/of3-p2-155k.pt}"
SPA_CKPT_URI="${SPA_CKPT_URI:-$BUCKET/checkpoints/spa-Nx1536-uncond/spa_C_final.pt}"   # ⭐ UNCOND (not multigran)
SPA_REPO="${SPA_REPO:-/opt/spa}"
MPNN_REPO="${MPNN_REPO:-/opt/ProteinMPNN}"

STAGE="${STAGE:-adherence}"                                      # adherence | designability
# ⭐ PAIRS = comma list of G1:G2 cross-class pairs (each design = one pair). Replaces m1breadth's single G2.
PAIRS="${PAIRS:-}"
MOTIF="${MOTIF:-A0A2X2KHU0:A2-20}"                               # the fixed pinned motif <uniprot>:<seg> (19 aa, poster)
LAMBDAS="${LAMBDAS:-1}"                                          # steered R1 lambda (core long = 1)
R2_LAMBDAS="${R2_LAMBDAS:-1}"                                    # steered R2 lambda (core long = 1)
INNER_SPACER="${INNER_SPACER:-16}"; TERM_SPACER="${TERM_SPACER:-0}"
K="${K:-1}"; NSEQ="${NSEQ:-8}"; SEEDS="${SEEDS:-0,1,2,3,4,5,6,7}"
OF3_BATCH_SIZE="${OF3_BATCH_SIZE:-8}"
ARM="${ARM:-rfd3}"                                              # sampler arm: rfd3 = 200/0.6/1.5
PREP=/workspace/prep; OUT=/workspace/rung6b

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
# ⭐ SHARED ESM3 prompt cache: embed each fold ONCE across all cells/seeds (dev plan/161).
export SPA_PROMPT_CACHE=/workspace/prompt_cache; mkdir -p "$SPA_PROMPT_CACHE"
# ⭐ ESM3 CACHE REUSE (dev plan/177, Gregg 2026-12-25): hydrate the PUBLISHED perclass_chosen_v1 cache and
# bridge the naming, so prompts are NOT re-encoded in-container. The cache files are <id>.pt; probe_two_steer
# keys SPA_PROMPT_CACHE by the AF-<id> PDB stem, so symlink <id>.pt -> AF-<id>-...pt. A fresh encode is
# byte-identical to these tensors (dev 174 §10.1), and folds absent from the cache (e.g. control folds) fall
# back to a fresh in-container encode. Set CACHE_TAR= (empty) to disable and encode fresh.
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
log "motif=$MID:$MSEG (19aa) ; sampler arm=$ARM (200/0.6/1.5) ; ckpt=UNCOND ; K=$K N=$NSEQ ; stage=$STAGE"

IFS=',' read -ra PR <<< "$PAIRS"
OK=0; TOTAL=0
for pair in "${PR[@]}"; do
  G1="${pair%%:*}"; G2="${pair##*:}"
  [ -n "$G1" ] && [ -n "$G2" ] || { log "  [skip] bad pair '$pair'"; continue; }
  R1_LEN=$(glen "$G1") || { log "  [skip] cannot read |$G1|"; continue; }
  R2_LEN=$(glen "$G2") || { log "  [skip] cannot read |$G2|"; continue; }
  CONTIG="${R1_LEN},${INNER_SPACER},${MSEG},${INNER_SPACER},${R2_LEN}"
  for s in $(tr ',' ' ' <<< "$SEEDS"); do
    for grp in motif nomotif; do
      TOTAL=$((TOTAL+1))
      NOMOTIF=(); [ "$grp" = "nomotif" ] && NOMOTIF=(--no-motif)
      key="${G1}__${G2}_${grp}_s${s}"
      po="$OUT/$STAGE/$key"; mkdir -p "$po"
      if [ "$STAGE" = "adherence" ]; then
        if python "$SPA_REPO/scripts/eval/probe_two_steer.py" \
             --ckpt "$SPA_CKPT" --rfd3-ckpt "$RFD3_CKPT" --motif-source "$MID" --motif-seg "$MSEG" \
             --g1 "$G1" --r1-len "$R1_LEN" --g2 "$G2" --r2-len "$R2_LEN" \
             --r1-lambda "$LAMBDAS" --r2-lambda "$R2_LAMBDAS" --inner-spacer "$INNER_SPACER" --term-spacer "$TERM_SPACER" \
             "${NOMOTIF[@]}" --cells "free:free,g1:g2" --num-designs "$K" --seed "$s" \
             --deterministic --sampler-arm "$ARM" --pdb-dir "$PREP" --out-dir "$po" </dev/null; then
          manifest "$po/manifest.json" stage=adherence g1_soft_prompt="$G1" r1_len="$R1_LEN" \
            g2_soft_prompt="$G2" r2_len="$R2_LEN" motif_source="$MID" motif_segment="$MSEG" arm_group="$grp" \
            r1_lambda="$LAMBDAS" r2_lambda="$R2_LAMBDAS" seed="$s" inner_spacer="$INNER_SPACER" \
            term_spacer="$TERM_SPACER" contig="$CONTIG" sampler_arm="$ARM" num_designs="$K" ckpt=UNCOND \
            spa_ckpt="$SPA_CKPT_URI" rfd3_ckpt="$RFD3_CKPT_URI" gcs_cell_prefix="$RESULTS_URI/adherence/cells/$key"
          gcloud storage cp -r "$po" "$RESULTS_URI/adherence/cells/" 2>/dev/null || log "  [warn] push failed $key"
          OK=$((OK+1)); log "  [adh] $key OK"
        else log "  [adh] $key FAILED (continuing)"; fi
      else
        # designability: refold the 2soft⊕motif (g1_g2) PDBs of the motif-present arm
        [ "$grp" = "nomotif" ] && { TOTAL=$((TOTAL-1)); continue; }
        pdbs=$(ls "$OUT/adherence/${G1}__${G2}_motif_s${s}"/*/g1_g2_*.pdb 2>/dev/null)
        [ -n "$pdbs" ] || { ADH="$OUT/adherence/${G1}__${G2}_motif_s${s}"; gcloud storage cp -r "$RESULTS_URI/adherence/cells/${G1}__${G2}_motif_s${s}" "$ADH" 2>/dev/null && pdbs=$(ls "$ADH"/*/g1_g2_*.pdb 2>/dev/null); }
        [ -n "$pdbs" ] || { log "  [des] $key: no g1_g2 PDBs (run adherence first)"; continue; }
        if python "$SPA_REPO/scripts/eval/score_threeway_designability.py" \
             --pdbs $pdbs --contig "$CONTIG" --motif-source "$PREP/AF-${MID}-F1-model_v4_esmfold_v1.pdb" \
             --num-seqs "$NSEQ" --of3-batch-size "$OF3_BATCH_SIZE" --deterministic --out-dir "$po/desig" </dev/null; then
          gcloud storage cp -r "$po" "$RESULTS_URI/designability/cells/" 2>/dev/null || log "  [warn] push failed $key"
          OK=$((OK+1)); log "  [des] $key OK"
        else log "  [des] $key SCORE FAILED (continuing)"; fi
      fi
    done
  done
done

log "===== RUNG6B ($STAGE) DONE: $OK/$TOTAL cell(s) staged -> $RESULTS_URI ====="
[ "$OK" -gt 0 ] || { log "FATAL: 0/$TOTAL staged (every cell failed)."; exit 1; }
