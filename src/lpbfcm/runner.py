"""Stage runner shared by run_all.py and the notebook. Every stage is cached and safe to re-run."""
import time
import warnings
import pandas as pd
from . import dataset, pipeline, figs_calphad as fc, figs_ml as fm, figs_misc, anims, report, style
from .config import TARGETS

warnings.filterwarnings("ignore")
N_SAMPLES = 3000


def stage_calphad(max_seconds=None):
    """Scheil grid (resumable) + named-alloy curves."""
    grid, _ = dataset.build_calphad_grid(max_seconds=max_seconds)
    curves = dataset.build_named_curves()
    return grid, curves


def stage_dataset():
    return dataset.build_process_dataset(n=N_SAMPLES), dataset.build_alloy_process_sets()


def stage_models(df):
    comp = {t: pipeline.comparison(df, t) for t in TARGETS}
    comp = {t: pipeline.ensure_pi_row(df, t) for t in TARGETS}
    finals = {t: pipeline.final_model(df, t) for t in TARGETS}
    shaps = {t: pipeline.shap_cached(df, t, finals[t]["model"], fset=finals[t]["fset"]) for t in TARGETS}
    return comp, finals, shaps


def stage_figures_calphad(curves, grid):
    fc.fig_phase_diagrams(curves); fc.fig_gibbs(curves); fc.fig_scheil(curves); fc.fig_cracking(curves, grid); fc.fig_alloy_panels(curves)
    fc.table_scheil_summary(curves)
    figs_misc.fig_workflow(); style.flush_qa()


def stage_figures_ml(df, adf, curves, comp, finals, shaps):
    tr = fm.fig_thermal_maps(curves)
    fm.fig_eda_main(df); fm.fig_eda_supp(df, adf)
    fm.fig_model_comparison(comp); fm.fig_parity(finals, df)
    sh = fm.fig_shap_main(shaps, finals, curves)
    for t in TARGETS:
        fm.fig_shap_target(shaps, finals, t)
    fm.fig_shap_interactions(shaps); fm.fig_residuals(finals); fm.fig_learning_curves(df, finals)
    fm.fig_surfaces_3d(finals)
    win = fm.fig_process_windows(finals, curves)
    lit, base, cases = fm.fig_validation(curves, finals, df)
    style.flush_qa()
    extra = dict(thermal=tr, shap=sh, window=win, lit=lit, base=base, cases=cases)
    import pickle
    from .config import RES
    pickle.dump(extra, open(RES / "_extra.pkl", "wb"))
    return extra


def stage_animations(curves, finals):
    anims.anim_gibbs(); anims.anim_scheil(curves); anims.anim_ternary(); anims.anim_melt_pool(curves); anims.anim_rotate(finals)
    style.flush_qa()


def stage_tables(df, curves, grid, comp, finals, extra=None):
    if extra is None:
        import pickle
        from .config import RES
        extra = pickle.load(open(RES / "_extra.pkl", "rb"))
    report.dataset_table(df); report.model_tables(comp); report.final_table(finals)
    report.per_alloy_table(finals, curves); report.window_table(extra["window"], curves); report.sensitivity_table(extra["base"], extra["cases"])
    report.shap_groups()
    return report.collect_results(df, curves, grid, finals, comp, extra["shap"], extra["lit"], extra["base"], extra["cases"], extra["window"], extra["thermal"])
