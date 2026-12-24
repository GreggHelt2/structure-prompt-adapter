"""Regression guard: the motif-designability per-fold push in run_longfold_steer.sh must encode lambda.

THE BUG (fixed 2026-12-24; dev plan/172 §4b, results/128 §4). In STAGE=designability the motif cell
(`run_motif_cell`) uploads its per-cell metrics JSON to `$RESULTS_URI/$STAGE/<name>.json`. The old dest was
`${id}_c${cnt}.json`, which carries the fold id and motif count but NOT lambda. Under a MOTIF_LAMBDAS SWEEP
(the per-lambda loop runs one cell per lambda for each fold), every lambda of a fold wrote the SAME filename,
so each overwrote the previous and only the LAST lambda (e.g. lambda=2) survived in `$STAGE/`. The complete
per-lambda data still lived under `cells/<id>_c<cnt>_l<lambda>/`, so no data was lost, but anything reading
the `$STAGE/*.json` summary saw only one lambda. Row-7 (dev results/128) hit this and was aggregated from
`cells/` instead.

THE FIX. The dest is now `$(basename "$po").json`, which MATCHES the cells/ dir name
(`$OUT/<id>_c<cnt>[_l<lambda>]`, set by the sweep loop). It is:
  - lambda-correct for a sweep (po carries `_l<lambda>`),
  - byte-identical to the old name for a single-lambda run (po has no `_l` suffix), so prior aggregators
    that read `<id>_c<cnt>.json` are unaffected,
  - RACE-FREE under FOLD_LANES>1, because it derives from `$po` (a function argument, frozen at call time)
    rather than the shared global `$MOTIF_LAMBDA` (which the loop mutates between lambda iterations while
    background lanes may still be running).

This test fails if the collapsing dest is reintroduced.
"""
import re
import subprocess
from pathlib import Path

DRIVER = Path(__file__).resolve().parents[1] / "scripts" / "cloud" / "run_longfold_steer.sh"


def _src() -> str:
    return DRIVER.read_text()


def test_driver_exists():
    assert DRIVER.is_file(), f"missing {DRIVER}"


def test_motif_designability_push_is_lambda_preserving():
    src = _src()
    # the fixed dest: derive the filename from $po, which encodes lambda for a sweep
    assert '"$RESULTS_URI/$STAGE/$(basename "$po").json"' in src, (
        "the motif-designability per-fold push must upload to $(basename \"$po\").json "
        "(lambda-preserving, matches the cells/ dir name)"
    )


def test_old_collapsing_dest_is_gone():
    src = _src()
    # the old dest dropped lambda and collapsed a MOTIF_LAMBDAS sweep to one file per fold
    assert '$RESULTS_URI/$STAGE/${id}_c${cnt}.json' not in src, (
        "the lambda-dropping dest ${id}_c${cnt}.json reappeared; a MOTIF_LAMBDAS sweep would collapse "
        "to the last lambda per fold again (dev results/128 §4)"
    )


def test_syntax_ok():
    assert subprocess.run(["bash", "-n", str(DRIVER)]).returncode == 0


def test_basename_naming_single_vs_sweep():
    """Behavioral: single-lambda name == the old convention; a 3-lambda sweep gives 3 distinct names."""
    out, idf, cnt = "/x/out", "A0A090X6H5", "1"
    def dest(po):  # mirror the fix: $(basename "$po").json
        return subprocess.run(["bash", "-c", f'echo "$(basename "{po}").json"'],
                              capture_output=True, text=True).stdout.strip()

    # single-lambda: the loop sets po=$OUT/<id>_c<cnt> (no _l suffix)
    single = dest(f"{out}/{idf}_c{cnt}")
    assert single == f"{idf}_c{cnt}.json", single                    # == old convention (backward compat)

    # sweep: the loop sets po=$OUT/<id>_c<cnt>_l<mlam>
    names = {dest(f"{out}/{idf}_c{cnt}_l{mlam}") for mlam in ("1", "1.5", "2")}
    assert names == {f"{idf}_c{cnt}_l1.json", f"{idf}_c{cnt}_l1.5.json", f"{idf}_c{cnt}_l2.json"}, names
    assert len(names) == 3, "a 3-lambda sweep must produce 3 distinct filenames (no collapse)"
