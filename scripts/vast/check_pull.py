"""Local machine, after scripts/vast/pull.sh: are all the outputs of a scoring stage (jobs.SCORE_STAGES, e.g. "test") locally?

  python3 scripts/vast/check_pull.py STAGE [DIR]          DIR: the pulled runs (default ROOT/vast_runs)

For every task of the stage (jobs.score_outputs): score_<split>_<variant>.json (full scoring: no case limit, the
variant inside), cases_<split>_<variant>.npz and, for GA-ECBM, energies_<split>.npz (both readable zip files), and
bench_speed.json for the timed jobs. Prints one "MISSING <job>/<file>: <reason>" line per problem (scripts/vast/autopull.sh
looks for that word and then does not Destroy the instance) and the failed tasks of score_<STAGE>_summary.json.
Training stages are checked by pull.sh itself: nothing to do here. Exit code 1 if something is missing.
"""
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ga_ecbm.pipeline import jobs  # noqa: E402


def problem(path, split):
    """None if the file is a complete output, else the reason."""
    if not path.exists():
        return "not there"
    if path.suffix == ".npz":
        return None if zipfile.is_zipfile(path) else "not a readable npz"
    try:
        report = json.loads(path.read_text())
    except ValueError:
        return "not valid JSON"
    if path.name.startswith("score_"):
        variants = report.get("variants", {})
        if report.get("limit") is not None:
            return f"scored on the first {report['limit']} cases only"
        if not any(path.stem.endswith(f"_{variant}") for variant in variants):    # score_<split>[_noiseNN]_<variant>
            return f"variant {path.stem[len(f'score_{split}_'):]} not in the file"
    return None


def main(stage, runs):
    if stage not in jobs.SCORE_STAGES:
        return 0
    split = jobs.SCORE_STAGES[stage]["split"]
    expected = jobs.score_outputs(stage)
    missing = 0
    for job, files in expected.items():
        for name in files:
            reason = problem(runs / job / name, split)
            if reason:
                missing += 1
                print(f"MISSING {job}/{name}: {reason}")
    summary = runs / f"score_{stage}_summary.json"
    if summary.exists():
        failed = [name for name, r in json.loads(summary.read_text()).items() if r.get("status") != "done"]
        if failed:
            print(f"failed tasks in {summary.name}: {', '.join(failed)}")
    else:
        print(f"no {summary.name}: the stage did not reach its end")
    total = sum(len(files) for files in expected.values())
    print(f"scoring stage {stage}: {total - missing}/{total} output files complete in {runs}")
    return 1 if missing else 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], Path(sys.argv[2] if len(sys.argv) == 3 else REPO.parent / "vast_runs")
                  .expanduser()))
