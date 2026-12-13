"""Compact table of `vastai search offers --raw` (stdin), cheapest first: used by mac/vast.sh offers.

Hosts in China are left out (SSH dropped during the push on 08/12/2026). The CPU clock and the GPU power limit are
shown because a 3090 capped near 250 W with a slow CPU trained about 50% slower than the stage-2 machine (08/12/2026):
prefer about 350 W and a CPU clock of 2.8 GHz or more.
"""
import json
import sys


def in_china(offer):
    where = offer.get("geolocation") or ""
    return "China" in where or where.endswith(", CN")


offers = [o for o in json.load(sys.stdin) if not in_china(o)]
print(f"{'offer':>10} {'USD/h':>6} {'vCPU':>5} {'CPU GHz':>7} {'GPU W':>5} {'RAM GB':>6} {'disk':>5} {'up':>5} "
      f"{'down':>5} {'reliab':>6}  where")
for o in offers[:10]:
    print(f"{o['id']:>10} {o['dph_total']:>6.3f} {o['cpu_cores_effective']:>5.0f} {o.get('cpu_ghz') or 0:>7.1f} "
          f"{o.get('gpu_max_power') or 0:>5.0f} {o['cpu_ram'] / 1024:>6.0f} {o['disk_space']:>5.0f} "
          f"{o['inet_up']:>5.0f} {o['inet_down']:>5.0f} {o['reliability']:>6.3f}  {o.get('geolocation') or ''}")
if not offers:
    print("no offer fits now; try again later")
