"""Assemble notebooks/LPBF_AlSi10Mg_CALPHAD_ML_Pipeline.ipynb from narrative + code cells."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# CALPHAD-linked thermal and machine-learning surrogates for laser powder bed fusion of Al–Si–Mg alloys

This notebook runs the complete workflow behind the manuscript: a CALPHAD layer (pycalphad + Scheil–Gulliver), a reduced-order thermal layer (Rosenthal point source), a physics-based dataset of 3000 process/composition points, eight regression algorithms plus a physics-informed XGBoost variant, SHAP explanations, 2-D/3-D prediction maps, per-alloy process windows and five simulation animations.

**How to use it**

* Default behaviour: every expensive stage is cached in `data/` and `results/`, so the notebook re-uses the stored Scheil grid, dataset and trained models and finishes in about a minute. Figures already stored in `figures/` are displayed.
* Set `REGENERATE_FIGURES = True` in the configuration cell to redraw every figure, table and animation (≈ 6–8 min on one CPU).
* Delete `data/calphad_composition_grid.csv` or the files in `results/` to force a full recomputation (≈ 20 min on one CPU).

**What this work does *not* claim.** The thermodynamic description is a simplified Al–Si–Mg database, the thermal model is a conduction-only Rosenthal solution and all machine-learning targets are produced by these two models, not measured. The ML layer is therefore a fast surrogate of the physics, not a replacement for experiments. Section 10 lists the limitations in detail.
""")

md("## 0. Environment and configuration")
code("""
import sys, os, json, platform, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# --- locate the repository root (works locally and in Colab after `git clone`) ---
ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
if not (ROOT / "src").exists():
    # Colab: uncomment and edit the URL after you have pushed the repository
    # !git clone https://github.com/<your-username>/lpbf-alsi10mg-calphad-ml.git
    # ROOT = Path("lpbf-alsi10mg-calphad-ml").resolve()
    raise SystemExit("Run this notebook from the repository (folder containing src/).")
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
# %pip install -r requirements.txt     # uncomment on a fresh environment

import numpy as np, pandas as pd, matplotlib, sklearn, xgboost, shap, pycalphad, scheil
from src.lpbfcm import runner, display, config, thermo, thermal, dataset, mlkit, pipeline
from src.lpbfcm.display import show, table

REGENERATE_FIGURES = False      # True: redraw all figures/tables/animations from the cached data
print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
      "| scikit-learn", sklearn.__version__, "| xgboost", xgboost.__version__, "| shap", shap.__version__,
      "| pycalphad", pycalphad.__version__, "| matplotlib", matplotlib.__version__)
""")

md("""
## 1. Material set and thermodynamic database

Eight alloys are studied: a Si series at constant 0.4 wt.% Mg (0.5, 1, 2, 4, 6, 7, 10 and 12 wt.% Si), in which AlSi10Mg is the reference alloy and Al–7Si–0.4Mg is an A356-type composition. For the data-driven part the composition is varied continuously (0.5–14 wt.% Si, 0.1–1.0 wt.% Mg).

The `.tdb` file in `data/` was compiled for this project from SGTE unary data and Al–Si, Al–Mg and Mg–Si interaction terms; the Mg₂Si Gibbs energy was adjusted so that the ternary eutectic falls near 828 K. It is **not** a replacement for a full COST 507 / commercial assessment. The notebook therefore separates *calibration anchors* from *independent checks* in the validation table (Section 4).
""")
code("""
pd.DataFrame(config.ALLOYS, columns=["key", "alloy", "Si (wt.%)", "Mg (wt.%)"])
""")
code("""print(open(config.TDB_PATH).read()[:1500], "...")""")

md("""
## 2. CALPHAD layer: Scheil–Gulliver grid and named-alloy curves

`stage_calphad` runs a Scheil–Gulliver simulation (0.5 K steps) for 18 Si × 8 Mg = 144 compositions and stores liquidus, Scheil solidus, freezing range, the Kou cracking index, the Clyne–Davies coefficient and the final phase amounts. Full curves, equilibrium solidus and latent heat are kept for the eight named alloys.
""")
code("""
grid, curves = runner.stage_calphad()
print(grid.shape)
grid.head()
""")
code("""table("Table_scheil_summary")""")

md("""
### 2.1 Equilibrium phase diagrams, Gibbs energy and Scheil solidification
""")
code("""
if REGENERATE_FIGURES:
    runner.stage_figures_calphad(curves, grid)
for n in ["Fig01_research_workflow", "Fig02_equilibrium_phase_diagrams", "Fig03_gibbs_chemical_potentials", "Fig04_scheil_vs_equilibrium"]:
    show(n)
""")
md("""
### 2.2 Hot-cracking indices

The Kou index is the largest value of |dT/d√f_S| for √f_S between 0.87 and 0.94; the Clyne–Davies coefficient is t_V/t_R evaluated at constant cooling rate. With a eutectic plateau between f_S = 0.4 and 0.9, the Clyne–Davies denominator becomes very small and the coefficient is poorly conditioned, so the Kou index is used for the machine-learning targets.
""")
code("""show("Fig05_hot_cracking_indices")""")
md("### 2.3 Single-alloy panels for all eight materials (supplementary)")
code("""
for k, *_ in config.ALLOYS:
    show(f"FigS_alloy_{k}", width=900)
""")

md("""
## 3. Thermal layer

Rosenthal's moving point-source solution on a semi-infinite body gives (i) the mean cooling rate across the mushy zone,
$\\dot T = 2\\pi k\\, v\\,(T_L-T_0)(T_S-T_0)/(\\eta P)$, (ii) the melt-pool width and depth from the $T_L$ isotherm, and (iii) a geometric lack-of-fusion estimate from the overlap of semi-elliptical tracks with hatch spacing *h* and layer thickness *t*. The cell spacing follows $\\lambda = A\\dot T^{-n}$ with $A = 43$ µm (K/s)$^n$ and $n = 0.32$.
""")
code("""
s = curves["A10"]["smy"]; P, v, T0 = 200.0, 1000.0, 308.15
W, D, L = [float(a[0]) for a in thermal.melt_pool(P, v, T0, s["TL"])]
Td = float(thermal.cooling_rate_mushy(P, v, T0, s["TL"], s["TS"]))
print(f"AlSi10Mg, P={P:.0f} W, v={v:.0f} mm/s: cooling rate {Td:.2e} K/s | lambda {float(thermal.spacing(Td)):.3f} um | "
      f"W {W:.0f} um, D {D:.0f} um, L {L:.0f} um | VED {float(thermal.ved(P, v, 100, 40)):.1f} J/mm3")
""")
code("""show("Fig06_thermal_model_maps")""")

md("""
## 4. Validation of the thermodynamic layer against literature

*Anchors* are quantities the database was built to reproduce (pure-Al melting point and latent heat, Al–Si eutectic); they are **not** independent tests. *Checks* are AlSi10Mg liquidus, equilibrium solidus and latent heat. The latent-heat deviation is reported as found.
""")
code("""table("Table_literature_comparison")""")

md("""
## 5. Process dataset and exploratory data analysis

3000 Latin-hypercube samples over Si, Mg, P, v, h, t and T₀ (ranges in `config.PROCESS_RANGES`) are passed through the CALPHAD grid (bilinear interpolation of T_L, T_S and Kou) and the thermal layer. Five targets are kept: λ, W, LOF, the Kou index and log₁₀ of the cooling rate.
""")
code("""
df, adf = runner.stage_dataset()
print(df.shape, "| named-alloy sets:", adf.shape)
table("Table_dataset_summary")
""")
code("""
for n in ["Fig07_exploratory_data_analysis", "FigS_correlation_matrices", "FigS_input_distributions", "FigS_alloywise_distributions", "FigS_3D_eda_scatter"]:
    show(n)
show("FigS_pairplot", width=1100)
""")

md("""
## 6. Machine learning

**Protocol.** 80/20 random split (seed 42). On the training part: 5-fold CV for every algorithm. A second, harder test removes every sample with v > 1500 mm/s or P > 330 W from training (47 % of the data) and scores the model on exactly those samples (*range extrapolation*). Targets spanning decades are modelled as log₁₀ (W) or log(1+x) (LOF).

**Physics-informed inputs.** XGBoost is also trained with three added descriptors (VED, line energy P/v, h/t). The decision between raw and augmented inputs for each target is taken **inside the training split** by a blocked CV over bands of scan speed (outer bands extrapolate), never on the test data.
""")
code("""
comp, finals, shaps = runner.stage_models(df)
table("Table_final_model_metrics")
""")
code("""
allr = pd.concat(comp.values())
allr.pivot(index="model", columns="target", values="test_R2").round(3)
""")
code("""allr.pivot(index="model", columns="target", values="ood_R2").round(3)""")
code("""table("Table_xgboost_hyperparameters")""")
code("""
if REGENERATE_FIGURES:
    extra = runner.stage_figures_ml(df, adf, curves, comp, finals, shaps)
for n in ["Fig08_model_comparison", "Fig09_parity_plots", "FigS_residual_diagnostics", "FigS_learning_curves"]:
    show(n)
""")

md("""
## 7. Explainability with SHAP

Exact TreeSHAP values were computed on all 600 hold-out samples (interaction values on the first 300). Because P, v and the energy descriptors are algebraically related, their attributions are shared; the grouped reading in the manuscript (energy input versus platform temperature versus composition) is therefore more reliable than the ranking of single correlated features.
""")
code("""
for n in ["Fig10_shap_analysis", "FigS_shap_interactions"]:
    show(n)
""")
code("""
for t in config.TARGETS:
    show(f"FigS_shap_{t}", width=1000)
""")

md("""
## 8. Predicted surfaces and process windows for every alloy
""")
code("""
for n in ["Fig11_3D_ml_predictions", "Fig12_process_windows_per_alloy"]:
    show(n)
table("Table_per_alloy_reference_predictions")
""")
code("""table("Table_process_window_fractions")""")

md("""
## 9. Sensitivity and validation summary
""")
code("""
show("Fig13_validation_and_sensitivity")
table("Table_sensitivity_lambda")
""")

md("""
## 10. Simulation animations

Five GIFs are stored in `animations/`:

| File | Content |
|---|---|
| `Anim1_gibbs_tangent_cooling.gif` | Al–Si Gibbs-energy curves and equilibrium tangent while cooling from 930 K to 820 K |
| `Anim2_scheil_solidification.gif` | Scheil path, cumulative phase amounts and liquid enrichment of AlSi10Mg |
| `Anim3_ternary_liquid_fraction.gif` | Equilibrium liquid fraction over the Si–Mg plane from 945 K to 825 K |
| `Anim4_moving_melt_pool.gif` | Rosenthal temperature field of a scanning laser with the T_L and T_S isotherms and a thermal-cycle monitor |
| `Anim5_rotating_ml_surface.gif` | Rotating ML surface of the cell spacing λ(P, v) |

![gibbs](animations/Anim1_gibbs_tangent_cooling.gif)
![scheil](animations/Anim2_scheil_solidification.gif)
![ternary](animations/Anim3_ternary_liquid_fraction.gif)
![melt pool](animations/Anim4_moving_melt_pool.gif)
![rotating](animations/Anim5_rotating_ml_surface.gif)

Key frames (first, middle, last) of each animation:
""")
code("""
if REGENERATE_FIGURES:
    runner.stage_animations(curves, finals)
for n in ["Anim1_gibbs_tangent_cooling", "Anim2_scheil_solidification", "Anim3_ternary_liquid_fraction", "Anim4_moving_melt_pool", "Anim5_rotating_ml_surface"]:
    show(f"FigS_{n}_keyframes", width=800)
""")

md("""
## 11. Figure quality log, results file and limitations
""")
code("""
qa = pd.read_csv("results/figure_qa.csv")
print(qa.status.value_counts().to_dict())
qa
""")
code("""
if REGENERATE_FIGURES:
    res = runner.stage_tables(df, curves, grid, comp, finals, extra)
res = json.load(open("results/results.json"))
print({k: res[k] for k in ["n_samples", "n_grid", "n_train", "n_test", "n_ood_test"]})
print("AlSi10Mg:", {k: round(res["ref"][k], 2) for k in ["TL", "TS", "dT", "kou", "csc", "Lf"]})
""")
md("""
**Limitations (read before reusing the numbers)**

1. The database is simplified; Fe-bearing phases and the full Mg–Si–Al ternary assessment are absent. Scheil solidus is fixed at 828 K by the ternary Mg₂Si eutectic for every alloy.
2. Scheil–Gulliver assumes no back-diffusion in the solid. The Brody–Flemings parameter estimated here is below 0.002 for an assumed D_S = 10⁻¹² m² s⁻¹, but published work shows that diffusion kinetics can still shift cracking indices; this is not modelled.
3. Rosenthal's solution neglects melt-pool convection, the powder bed, temperature-dependent properties and keyhole physics. Melt-pool widths are therefore upper estimates. The absorptivity (0.40) and conductivity (113 W m⁻¹ K⁻¹) are literature-range assumptions; Fig. 13c shows their effect.
4. The cell-spacing law was fitted by others on AlSi10Mg and is extrapolated to the cooling rates used here; two other published laws change λ by −23 % and +18 %.
5. No experimental measurements are used for training. Predictions must be confirmed experimentally before being used to select process parameters.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "LPBF_AlSi10Mg_CALPHAD_ML_Pipeline.ipynb"
nbf.write(nb, out)
print("written", out)
