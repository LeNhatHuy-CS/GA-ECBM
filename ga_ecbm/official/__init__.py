"""The official ECBM code (xmed-lab/ECBM), which this package patches and imports but does not copy."""
import sys
from pathlib import Path

OFFICIAL_URL = "https://github.com/xmed-lab/ECBM.git"
OFFICIAL_COMMIT = "d38c43aeb22a44465aa5344af5a3b7bad72211ae"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]      # folder that contains ga_ecbm/


def use_official(repo):
    """Put a patched clone first on sys.path and apply the runtime shims (ga_ecbm.official.compat)."""
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from ga_ecbm.official.compat import apply_shims
    apply_shims()
