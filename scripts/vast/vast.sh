#!/usr/bin/env bash
# Local machine: the Vast.ai steps of a stage (vastai CLI in ROOT/.venv_vast; API key in ~/.config/vastai/vast_api_key)
#   bash scripts/vast/vast.sh key                    once: add ~/.ssh/id_ed25519.pub to the account (new instances get it)
#   bash scripts/vast/vast.sh balance                credit left, in USD
#   bash scripts/vast/vast.sh offers [N_GPUS]        rentable offers that fit, cheapest first (no cost; 1, 2 or 4 GPUs)
#   bash scripts/vast/vast.sh create OFFER_ID STAGE  rent the offer for a stage: billing starts. Refused if the offer
#                                                      is not in the fitting list, the budget (30 USD) would be passed
#                                                      or the Vast credit is below the estimate (budget.py check).
#                                                      GPUS=2 ... create OFFER STAGE: rent N GPUs instead of the stage's
#                                                      jobs.STAGE_GPUS (the jobs queue on the GPUs the instance has);
#                                                      PER_GPU=2 also prints the time with 2 tasks per GPU
#   bash scripts/vast/vast.sh list                   your instances and their state
#   bash scripts/vast/vast.sh ssh INSTANCE_ID        prints "HOST PORT" for launch.sh / status.sh / pull.sh
#   bash scripts/vast/vast.sh destroy INSTANCE_ID    delete the instance and its disk: billing stops (pull first)
#   bash scripts/vast/vast.sh budget                 every rental, total spent, what is left of the budget
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$(dirname "$0")/../.." && pwd)            # the repository
ROOT=${ROOT:-$(dirname "$REPO")}                      # folder that holds the repository, the bundle and the pulled runs
VAST=${VAST:-$ROOT/.venv_vast/bin/vastai}
IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
DISK=${DISK:-40}            # GB: image ~7, packages ~2, data 1.5, checkpoints ~1 per job
search() {                  # fitting offers for N GPUs, cheapest first, as JSON
  local n=$1
  "$VAST" search offers "num_gpus=$n gpu_name=RTX_3090 rentable=true verified=true reliability>0.98 \
cuda_vers>=12.4 disk_space>=$DISK inet_down>=200 inet_up>=100 cpu_cores_effective>=$((n * 6)) cpu_ram>=$((n * 16))" \
    -o dph_total --limit 500 --storage "$DISK" --raw          # full list; price with our disk size
}
credit() { "$VAST" show user --raw 2>/dev/null | python3 -c 'import json, sys; print(json.load(sys.stdin).get("credit", ""))' 2>/dev/null || true; }
case "${1:-}" in
  key)     "$VAST" create ssh-key "$(cat "$HOME/.ssh/id_ed25519.pub")" -y ;;
  balance) echo "credit: $(credit) USD" ;;
  offers)  search "${2:-4}" | python3 "$HERE/offers_table.py" ;;
  create)
    OFFER=${2:?OFFER_ID}; STAGE=${3:?STAGE (python -m ga_ecbm.pipeline.jobs lists them)}
    # GPUs of the stage from jobs.STAGE_GPUS (default 4); unknown stage -> error
    N=$(cd "$REPO" && python3 -c "import sys; from ga_ecbm.pipeline import jobs; s = sys.argv[1]; assert s in jobs.STAGES or s in jobs.SCORE_STAGES, s; print(jobs.STAGE_GPUS.get(s, 4))" "$STAGE") \
      || { echo "unknown stage $STAGE"; exit 1; }
    if [ -n "${GPUS:-}" ]; then              # override: e.g. 4 jobs of stage 3b queued on 2 cheaper GPUs
      case "$GPUS" in 1|2|4) N=$GPUS ;; *) echo "GPUS must be 1, 2 or 4"; exit 1 ;; esac
    fi
    PRICE=""
    for attempt in 1 2 3; do                  # Vast returns a varying subset of the offers: look a few times
      PRICE=$(search "$N" | python3 -c "import json, sys
offers = {str(o['id']): o['dph_total'] for o in json.load(sys.stdin)}
print(offers.get('$OFFER', ''))")
      [ -n "$PRICE" ] && break
    done
    [ -n "$PRICE" ] || { echo "offer $OFFER is not in the fitting list for $N GPU(s) (taken, or below the filters)"; exit 1; }
    BEFORE=$(credit)
    python3 "$HERE/budget.py" check "$STAGE" "$PRICE" "$N" "$BEFORE"
    OUT=$("$VAST" create instance "$OFFER" --image "$IMAGE" --disk "$DISK" --ssh --direct --raw)
    ID=$(echo "$OUT" | python3 -c 'import re, sys; m = re.search(r"new_contract\W+(\d+)", sys.stdin.read()); print(m.group(1) if m else "")')
    [ -n "$ID" ] || { echo "create failed: $OUT"; exit 1; }
    python3 "$HERE/budget.py" open "$STAGE" "$OFFER" "$PRICE" "$N" "$ID" "$BEFORE"
    echo "instance $ID created for stage $STAGE at $PRICE USD/h (billing started); HOST PORT: bash $0 ssh $ID" ;;
  list)    "$VAST" show instances ;;
  ssh)     url=$("$VAST" ssh-url "${2:?INSTANCE_ID}"); hostport=${url#ssh://root@}; echo "${hostport%:*} ${hostport##*:}" ;;
  destroy)
    "$VAST" destroy instance "${2:?INSTANCE_ID}" -y < /dev/null      # -y: no confirmation prompt (it waits for input)
    python3 "$HERE/budget.py" close "$2" "$(credit)" ;;
  budget)  python3 "$HERE/budget.py" show ;;
  *)       sed -n 2,15p "$0"; exit 1 ;;
esac
