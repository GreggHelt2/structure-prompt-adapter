#!/usr/bin/env bash
# In-container OF3 bs x P THROUGHPUT probe on the H100 (dev plan/170 §4a.1/§4b). Measures OpenFold3 refold
# throughput as a function of BATCH SIZE (bs) and LANE COUNT / concurrency (P) TOGETHER, so we learn the
# reasonable P on the H100 AND whether bs and P compete (as on the A5000, 0.84x combined; plan/86) or stack
# where VRAM/power has headroom. Pure timing: NOT a results run, so no determinism/epoch concern.
#
# Mirrors run_of3_batch_bench.sh's cloud bootstrap; swaps bench_of3_batch.py (bs only) -> bench_of3_parallel.py
# (bs x P: --of3-batch-size x --parallels). Launch via the generic submitter:
#   RUN_SCRIPT=run_of3_concurrency_cloud.sh DRY_RUN=1 ./submit_threeway_job.sh   # preview, create nothing
#   RUN_SCRIPT=run_of3_concurrency_cloud.sh REGION=us-west1 ./submit_threeway_job.sh   # real H100 job
set -uo pipefail
BUCKET="${BUCKET:-gs://genomancer-spa-cache}"
PREP_URI="${PREP_URI:-$BUCKET/eval/threeway/prep}"
OF3_CKPT_URI="${OF3_CKPT_URI:-$BUCKET/weights/of3-p2-155k.pt}"
SPA_REPO="${SPA_REPO:-/opt/spa}"; MPNN_REPO="${MPNN_REPO:-/opt/ProteinMPNN}"
# One representative length for the first probe (206 aa, already in the threeway prep). Length-resolution
# (the P(L) curve for dynamic laning, §4b Step 2) extends this by staging short + long designs into PREP.
DESIGN_ID="${DESIGN_ID:-A0A7C9GW19}"
N_SEQS="${N_SEQS:-24}"                 # folds >> the ~45s model-load; enough to shard across P
BATCH_SIZES="${BATCH_SIZES:-1,8,16}"   # the bs axis
PARALLELS="${PARALLELS:-1,3,6}"        # the P (lane) axis; no A5000 workstation cap on the H100
PREP=/workspace/prep; OUT=/workspace/of3_concurrency_bench
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }

export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/nvidia/bin:${PATH}"; ldconfig 2>/dev/null || true
python -c "import torch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"
conda run -n spa-verify-of3 python -c "import triton; print('OF3 env: triton', triton.__version__)"

REPO_REF="${REPO_REF:-main}"; REPO_URL="${REPO_URL:-https://github.com/GreggHelt2/structure-prompt-adapter}"
if [ -d "$SPA_REPO/.git" ]; then
  git -C "$SPA_REPO" fetch --depth 1 origin "$REPO_REF" && git -C "$SPA_REPO" reset --hard FETCH_HEAD
else
  git clone --depth 1 --branch "$REPO_REF" "$REPO_URL" "$SPA_REPO"
fi
pip install -e "$SPA_REPO" --no-deps -q
log "SPA repo: $REPO_URL @ $REPO_REF  ->  SHA $(git -C "$SPA_REPO" rev-parse HEAD)"
[ -d "$MPNN_REPO" ] || git clone --depth 1 https://github.com/dauparas/ProteinMPNN "$MPNN_REPO"

mkdir -p /workspace/weights "$PREP" "$OUT"
gcloud storage cp "$OF3_CKPT_URI" /workspace/weights/of3-p2-155k.pt
gcloud storage cp "$PREP_URI/*" "$PREP/" 2>/dev/null || gcloud storage cp -r "$PREP_URI/." "$PREP/"

export OF3_CKPT=/workspace/weights/of3-p2-155k.pt
KERNEL="${KERNEL:-triton}"
export OF3_RUNNER_YAML="${OF3_RUNNER_YAML:-$SPA_REPO/configs/of3/of3_${KERNEL}.yml}"
export PROTEINMPNN_REPO="$MPNN_REPO"
export OF3_BATCH_SHIM="$SPA_REPO/scripts/eval/of3_batch_patch.py"
DESIGN="$PREP/AF-${DESIGN_ID}-F1-model_v4_esmfold_v1.pdb"
log "OF3 concurrency probe: design=$DESIGN_ID N=$N_SEQS batch_sizes=$BATCH_SIZES parallels=$PARALLELS kernel=$KERNEL"

rc=0
IFS=',' read -r -a BS_ARR <<< "$BATCH_SIZES"
for bs in "${BS_ARR[@]}"; do
  log "=== bs=$bs x P in {$PARALLELS} ==="
  python "$SPA_REPO/scripts/eval/bench_of3_parallel.py" \
    --design "$DESIGN" --n-seqs "$N_SEQS" --parallels "$PARALLELS" \
    --of3-batch-size "$bs" --out-dir "$OUT/bs${bs}" </dev/null 2>&1 | grep -vE "^\s*$"
  [ "${PIPESTATUS[0]}" = "0" ] || rc=1
done

# stage any swallowed OF3 predict_step tracebacks (a bs>1 "no folds" is OF3 exiting 0 after logging; dev 23 §7)
errlogs=$(find "$OUT" -name "predict_err_rank*.log" 2>/dev/null)
if [ -n "$errlogs" ]; then
  log "⚠️  OF3 wrote predict_err logs (a swallowed bs>1 failure) — surfacing + staging:"
  echo "$errlogs" | while read -r f; do echo "===== $f ====="; sed -n "1,60p" "$f"; \
    gcloud storage cp "$f" "$BUCKET/eval/threeway/results/of3_concurrency_bench/logs/" 2>/dev/null || true; done
fi
gcloud storage cp -r "$OUT" "$BUCKET/eval/threeway/results/of3_concurrency_bench/" 2>/dev/null || true
log "OF3 concurrency probe done (exit $rc)"
[ "$rc" = "0" ] || exit 1
