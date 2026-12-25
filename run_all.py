"""Command-line entry point:  python run_all.py --stage {calphad,dataset,models,figures,animations,tables,all}"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.lpbfcm import runner, style  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=["calphad", "dataset", "models", "figures", "animations", "tables", "all"])
    ap.add_argument("--max-seconds", type=float, default=None, help="time budget for the resumable CALPHAD grid")
    a = ap.parse_args()
    grid, curves = runner.stage_calphad(a.max_seconds)
    if a.stage == "calphad":
        return
    df, adf = runner.stage_dataset()
    if a.stage == "dataset":
        return
    comp, finals, shaps = runner.stage_models(df)
    if a.stage == "models":
        return
    extra = None
    if a.stage in ("figures", "tables", "all"):
        runner.stage_figures_calphad(curves, grid)
        extra = runner.stage_figures_ml(df, adf, curves, comp, finals, shaps)
    if a.stage in ("animations", "all"):
        runner.stage_animations(curves, finals)
    if a.stage in ("tables", "all"):
        runner.stage_tables(df, curves, grid, comp, finals, extra)
    style.flush_qa()


if __name__ == "__main__":
    main()
