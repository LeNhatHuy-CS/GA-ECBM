#!/usr/bin/env bash
# Mac: the Vast.ai steps of a stage (vastai CLI in ~/Desktop/GA-ECBM/.venv_vast; API key in ~/.config/vastai/vast_api_key)
#   bash xmed_repro/mac/vast.sh key                    once: add ~/.ssh/id_ed25519.pub to the account (new instances get it)
#   bash xmed_repro/mac/vast.sh balance                credit left, in USD
#   bash xmed_repro/mac/vast.sh offers [N_GPUS]        rentable offers that fit, cheapest first (no cost; 1 or 4 GPUs)
#   bash xmed_repro/mac/vast.sh create OFFER_ID        rent the offer: billing starts
#   bash xmed_repro/mac/vast.sh list                   your instances and their state
#   bash xmed_repro/mac/vast.sh ssh INSTANCE_ID        prints "HOST PORT" for launch.sh / status.sh / pull.sh
#   bash xmed_repro/mac/vast.sh destroy INSTANCE_ID    delete the instance and its disk: billing stops (pull first)
set -euo pipefail
VAST=${VAST:-$HOME/Desktop/GA-ECBM/.venv_vast/bin/vastai}
IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
DISK=${DISK:-40}            # GB: image ~7, packages ~2, data 1.5, checkpoints ~1 per job
case "${1:-}" in
  key)     "$VAST" create ssh-key "$(cat "$HOME/.ssh/id_ed25519.pub")" -y ;;
  balance) "$VAST" show user --raw | python3 -c 'import json, sys; print(f"credit: {json.load(sys.stdin)[\"credit\"]:.2f} USD")' ;;
  offers)
    N=${2:-4}
    "$VAST" search offers "num_gpus=$N gpu_name=RTX_3090 rentable=true verified=true reliability>0.98 \
cuda_vers>=12.4 disk_space>=$DISK inet_down>=200 inet_up>=100 cpu_cores_effective>=$((N * 6)) cpu_ram>=$((N * 16))" \
      -o dph_total --raw | python3 "$(dirname "$0")/offers_table.py" ;;
  create)  "$VAST" create instance "${2:?OFFER_ID}" --image "$IMAGE" --disk "$DISK" --ssh --direct ;;
  list)    "$VAST" show instances ;;
  ssh)     url=$("$VAST" ssh-url "${2:?INSTANCE_ID}"); hostport=${url#ssh://root@}; echo "${hostport%:*} ${hostport##*:}" ;;
  destroy) "$VAST" destroy instance "${2:?INSTANCE_ID}" ;;
  *)       sed -n 2,9p "$0"; exit 1 ;;
esac
