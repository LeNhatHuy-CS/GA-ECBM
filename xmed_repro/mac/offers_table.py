"""Compact table of `vastai search offers --raw` (stdin), cheapest first: used by mac/vast.sh offers."""
import json
import sys

offers = json.load(sys.stdin)
print(f"{'offer':>10} {'USD/h':>6} {'vCPU':>5} {'RAM GB':>6} {'disk':>5} {'up':>5} {'down':>5} {'reliab':>6}  where")
for o in offers[:10]:
    print(f"{o['id']:>10} {o['dph_total']:>6.3f} {o['cpu_cores_effective']:>5.0f} {o['cpu_ram'] / 1024:>6.0f} "
          f"{o['disk_space']:>5.0f} {o['inet_up']:>5.0f} {o['inet_down']:>5.0f} {o['reliability']:>6.3f}  "
          f"{o.get('geolocation') or ''}")
if not offers:
    print("no offer fits now; try again later")
