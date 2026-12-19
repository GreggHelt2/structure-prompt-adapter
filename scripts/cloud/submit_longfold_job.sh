#!/usr/bin/env bash
# LAUNCH the plan/153 LONG-PROMPT STEERING sweep as a Vertex AI Custom Job: 1x H100 (a3-highgpu-1g),
# on-demand, runs as spa-worker, boots run_longfold_steer.sh on the spa-combined image, then
# auto-terminates. Mirrors submit_threeway_job.sh. On-demand H100 = 1/region (Spot/Flex quota=0), so
# split the 28 folds across the two regions with SUBSET_IDS (us-west1 + us-central1).
#
# PREREQUISITES:
#   - spa-combined:${TAG} pushed to Artifact Registry
#   - PUBLIC repo pushed to GitHub @ $REPO_REF (the job git-clones it for run_longfold_steer.sh)
#   - PINNED GCS artifacts: weights/{rfd3_latest.ckpt,of3-p2-155k.pt}, checkpoints/spa-Nx1536-uncond/spa_C_final.pt
#   - eval/longfold_steer/prep/ staged: the 28 .pt (from esm3_cache.tar) + .pdb + longfold_steer_resolved.json
#     (scripts/eval/prep_longfold_steer.py; GPU-free, run on a GCS-connected box)
#
# Usage:
#   DRY_RUN=1 ./submit_longfold_job.sh                                             # print the CustomJobSpec; create NOTHING
#   STAGE=adherence REGION=us-west1    SUBSET_IDS=<14 ids> ./submit_longfold_job.sh  # Stage-1 half A
#   STAGE=adherence REGION=us-central1 SUBSET_IDS=<14 ids> ./submit_longfold_job.sh  # Stage-1 half B
#   STAGE=designability REGION=us-west1 SUBSET_IDS=<ids> ./submit_longfold_job.sh    # Stage-2 (gated)
#   SUBSET_IDS=<1 per class> STAGE=adherence ./submit_longfold_job.sh                # smoke
#   LAMBDAS=1.5,2 STAGE=adherence REGION=us-west1 SUBSET_IDS=<strong-steering ids> ./submit_longfold_job.sh  # G0 λ-extend sweep (SPA-only, reuses the {0,1} baseline; plan/153 §9 #4)
set -euo pipefail

PROJECT="${PROJECT:-spa-dev-499900}"
REGION="${REGION:-us-west1}"
TAG="${TAG:-0.1.0}"
IMAGE="${IMAGE:-us-central1-docker.pkg.dev/spa-dev-499900/spa/spa-combined:${TAG}}"
SA="${SA:-spa-worker@spa-dev-499900.iam.gserviceaccount.com}"
REPO_URL="${REPO_URL:-https://github.com/GreggHelt2/structure-prompt-adapter}"
REPO_REF="${REPO_REF:-main}"
BUCKET="${BUCKET:-gs://genomancer-spa-cache}"
DISK_GB="${DISK_GB:-150}"
STRATEGY="${STRATEGY:-ONDEMAND}"
STAGE="${STAGE:-adherence}"
NAME="${NAME:-spa-longfold-${STAGE}-$(date -u +%Y%m%d-%H%M%S)}"
GCLOUD="${GCLOUD:-gcloud}"

RUN_SCRIPT="${RUN_SCRIPT:-run_longfold_steer.sh}"
. "$(dirname "${BASH_SOURCE[0]}")/_pin_run_env.sh"

BOOT="set -e; ${BOOT_CHECKOUT} && bash /opt/spa/scripts/cloud/${RUN_SCRIPT}"

CFG="$(mktemp)"
cat > "${CFG}" <<YAML
workerPoolSpecs:
  - machineSpec:
      machineType: a3-highgpu-1g
      acceleratorType: NVIDIA_H100_80GB
      acceleratorCount: 1
    replicaCount: 1
    diskSpec:
      bootDiskType: pd-ssd
      bootDiskSizeGb: ${DISK_GB}
    containerSpec:
      imageUri: ${IMAGE}
      command: ["bash", "-c"]
      args: ["${BOOT}"]
      env:
YAML

add_env(){ [ -z "${2:-}" ] && return 0; printf '        - name: %s\n          value: "%s"\n' "$1" "$2" >> "${CFG}"; }
add_env PROJECT "${PROJECT}"
add_env BUCKET "${BUCKET}"
add_env REPO_REF "${REPO_REF}"
# long-fold steering knobs (omitted-when-empty -> run_longfold_steer.sh defaults apply):
add_env MANIFEST_REL "${MANIFEST_REL:-}"  # repo-relative manifest JSON; empty = runner default (manifest_longfold_steer.json)
add_env STAGE "${STAGE:-}"
add_env SUBSET_IDS "${SUBSET_IDS:-}"   # comma list of fold ids -> run only these (region split / smoke); empty = all 28
add_env ARM "${ARM:-}"                 # default rfd3 (200/0.6) in the runner
add_env SEEDS "${SEEDS:-}"             # default [0,1] adherence / [0] designability in the runner
add_env LAMBDAS "${LAMBDAS:-}"         # comma list -> eval.lambda_scale sweep, e.g. "1.5,2" (empty = manifest default 1); plan/153 §9 #4 (G0)
add_env CONDITIONS "${CONDITIONS:-}"   # empty: a LAMBDAS sweep runs SPA-only [spa] (reuse the {0,1} baseline), else [baseline,spa]
add_env SCALAR_LAMBDA "${SCALAR_LAMBDA:-}"   # set=1 -> per-(fold,lambda) SCALAR eval.lambda_scale + per-lambda out dir (plan/167)
add_env FOLD_LANES "${FOLD_LANES:-}"         # >1 -> fold-lane this many (fold,lambda) cells concurrently on the one H100 (plan/167)
add_env REFOLD_DETERMINISTIC "${REFOLD_DETERMINISTIC:-}"   # set=1 -> OF3 contract v3 (deterministic bs=1, NO batch shim); default bs=8 non-deterministic (plan/170 §8b)
add_env K_OVERRIDE "${K_OVERRIDE:-}"         # override the manifest num_designs (K); K=1 convention (plan/100)
add_env GEN_ONLY "${GEN_ONLY:-}"             # set=1 -> generate+upload structures ONLY: no CDDB pull, no inline adherence (scored locally); plan/167 §11 design B
add_env CACHE_TAR "${CACHE_TAR:-}"           # override the 234 GiB esm3_cache.tar with a subset bundle, e.g. .../prompt_caches/perclass_chosen_v1.tar (plan/167 §11)
# HARD⊕SOFT per-class knobs (plan/168; empty = soft-only behaviour, unchanged):
add_env MOTIF_MANIFEST "${MOTIF_MANIFEST:-}"   # repo-relative manifest with count1/count2 contigs -> pin a hard self-motif in both arms (plan/168)
add_env MOTIF_COUNTS "${MOTIF_COUNTS:-}"       # which motif counts to run, e.g. "1 2" (default in runner)
add_env PDB_BUNDLE_TAR "${PDB_BUNDLE_TAR:-}"   # the <id>.pdb bundle for the motif source coords (GEN_ONLY skips the CDDB pull)
add_env NSEQ "${NSEQ:-}"                       # override ProteinMPNN num_seqs (N); motif designability runs N=4 (plan/172); empty = manifest default
add_env MOTIF_LAMBDA "${MOTIF_LAMBDA:-}"       # motif spa-arm λ (plan/172 §4a Pass-2 = 2); empty = runner default 1
add_env MOTIF_LAMBDAS "${MOTIF_LAMBDAS:-}"     # comma list -> sweep ALL these λ in ONE motif job (per-λ out dirs); empty = single MOTIF_LAMBDA
add_env MOTIF_CONDITIONS "${MOTIF_CONDITIONS:-}"  # motif arms: empty = [baseline,spa] (Pass-1); [spa] for the λ2 Pass-2 (reuse the Pass-1 λ0 baseline)
add_env MOTIF_SELF_PROMPT "${MOTIF_SELF_PROMPT:-}"  # false = UNMASKED whole-chain soft (plan/169); empty = runner default true (masked)
add_env DYNAMIC_LANES "${DYNAMIC_LANES:-}"          # 1 = VRAM-budgeted dynamic fold-laning (plan/100 §6a.2a); overrides FOLD_LANES
add_env VRAM_BUDGET_MIB "${VRAM_BUDGET_MIB:-}"      # dynamic-lane budget MiB (runner default 78000)
add_env PREP_URI "${PREP_URI:-}"
add_env RESULTS_URI "${RESULTS_URI:-}"
# tensor-extract job knobs (run_extract_prompt_tensors.sh):
add_env GENERATE_ONLY "${GENERATE_ONLY:-}"   # 1 = skip hydrate + CDDB extract + b4 pull, re-run only the 17-fold ESM3 generate
add_env GEN_IDS "${GEN_IDS:-}"               # comma list of recognizable PDB ids to ESM3-encode (default = the 17)
add_env B4_IDS "${B4_IDS:-}"
add_env EXTRA_IDS "${EXTRA_IDS:-}"
# G4-A driver knobs (run_g4a_recognizable.sh):
add_env G4A_GEN_IDS "${G4A_GEN_IDS:-}"
add_env G4A_B4_IDS "${G4A_B4_IDS:-}"
add_env LAM "${LAM:-}"
# regional localization knobs (run_regional_localization.sh, plan/174 §10; empty elsewhere):
add_env FOREIGN "${FOREIGN:-}"       # comma long-fold ids (dev regional_long_10x3.json all_ids)
add_env GEN_LANES "${GEN_LANES:-}"   # per-fold seed-lane count (H100 VRAM uncertain; set from the 1-fold probe)
add_env MAX_LEN "${MAX_LEN:-}"       # drop folds with L=2S above this (default 640 in the runner)
add_env RESTAG "${RESTAG:-}"
add_env OUT_GCS "${OUT_GCS:-}"

case "${STRATEGY}" in
  ONDEMAND|STANDARD|on-demand|"") : ;;
  *) printf 'scheduling:\n  strategy: %s\n' "${STRATEGY}" >> "${CFG}" ;;
esac

echo ">>> CustomJobSpec (${CFG}):"; sed 's/^/    /' "${CFG}"
echo ">>> name=${NAME} region=${REGION} sa=${SA} image=${IMAGE} stage=${STAGE}"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo ">>> DRY_RUN=1 — not submitting. Real command would be:"
  echo "    ${GCLOUD} ai custom-jobs create --project=${PROJECT} --region=${REGION} --display-name=${NAME} --service-account=${SA} --config=${CFG}"
  exit 0
fi

echo ">>> Submitting Vertex Custom Job (provisions the H100) ..."
exec "${GCLOUD}" ai custom-jobs create \
  --project="${PROJECT}" --region="${REGION}" \
  --display-name="${NAME}" --service-account="${SA}" --config="${CFG}"
