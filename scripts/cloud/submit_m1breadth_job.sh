#!/usr/bin/env bash
# LAUNCH the M1-BREADTH regional two-steer sweep as a Vertex AI Custom Job (dev docs/plan/161): 1x H100
# (a3-highgpu-1g), on-demand, runs as spa-worker, boots run_m1breadth_cloud.sh on the spa-combined image,
# then auto-terminates. Adapted from submit_threeway_job.sh. On-demand H100 = 1/region (Spot/Flex quota=0).
#
# PREREQUISITES: spa-combined:${TAG} in Artifact Registry; PUBLIC repo pushed @ $REPO_REF (job git-clones
#   it); PINNED GCS weights {rfd3_latest.ckpt, of3-p2-155k.pt}, checkpoints/spa-Nx1536-multigran/spa_C_final.pt;
#   eval/m1breadth/prep/ staged with the 32 G1 fold PDBs + G2 + the 3 motif-source PDBs.
# Usage:
#   DRY_RUN=1 ./submit_m1breadth_job.sh
#   STAGE=adherence REGION=us-west1 FOLDS=... MOTIFS=... LAMBDAS=1,2.5 SEEDS=0,1,... ./submit_m1breadth_job.sh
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
NAME="${NAME:-spa-m1breadth-${STAGE:-adherence}-${REGION}-$(date -u +%Y%m%d-%H%M%S)}"
GCLOUD="${GCLOUD:-gcloud}"
RUN_SCRIPT="${RUN_SCRIPT:-run_m1breadth_cloud.sh}"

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
add_env STAGE "${STAGE:-}"
add_env FOLDS "${FOLDS:-}"
add_env MOTIFS "${MOTIFS:-}"
add_env G2 "${G2:-}"
add_env LAMBDAS "${LAMBDAS:-}"
add_env R2_LAMBDAS "${R2_LAMBDAS:-}"
add_env INNER_SPACER "${INNER_SPACER:-}"
add_env TERM_SPACER "${TERM_SPACER:-}"
add_env K "${K:-}"
add_env NSEQ "${NSEQ:-}"
add_env SEEDS "${SEEDS:-}"
add_env OF3_BATCH_SIZE "${OF3_BATCH_SIZE:-}"
add_env ARM "${ARM:-}"
# Generic passthrough for RUN_SCRIPT overrides (e.g. run_rung6b_cloud.sh, dev plan/177). Empty-guarded, so
# a plain m1breadth submit is unaffected.
add_env PAIRS "${PAIRS:-}"
add_env MOTIF "${MOTIF:-}"
add_env SPA_CKPT_URI "${SPA_CKPT_URI:-}"
add_env PREP_URI "${PREP_URI:-}"
add_env RESULTS_URI "${RESULTS_URI:-}"

case "${STRATEGY}" in
  ONDEMAND|STANDARD|on-demand|"") : ;;
  *) printf 'scheduling:\n  strategy: %s\n' "${STRATEGY}" >> "${CFG}" ;;
esac

echo ">>> CustomJobSpec (${CFG}):"; sed 's/^/    /' "${CFG}"
echo ">>> name=${NAME} region=${REGION} sa=${SA} image=${IMAGE} stage=${STAGE:-adherence}"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo ">>> DRY_RUN=1 — not submitting. Real command would be:"
  echo "    ${GCLOUD} ai custom-jobs create --project=${PROJECT} --region=${REGION} --display-name=${NAME} --service-account=${SA} --config=${CFG}"
  exit 0
fi

echo ">>> Submitting Vertex Custom Job (provisions the H100) ..."
exec "${GCLOUD}" ai custom-jobs create \
  --project="${PROJECT}" --region="${REGION}" \
  --display-name="${NAME}" \
  --service-account="${SA}" \
  --config="${CFG}"
