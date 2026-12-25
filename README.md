# CALPHAD-linked thermal and machine-learning surrogates for LPBF of Al–Si–Mg alloys

Code, data and figures for the manuscript *"A CALPHAD-linked thermal and machine-learning surrogate framework for solidification behaviour, cracking susceptibility and microstructure scale in laser powder bed fusion of Al–Si–Mg alloys"*.

The project couples three layers:

1. **CALPHAD** – equilibrium and Scheil–Gulliver solidification of Al–Si–Mg alloys with [pycalphad](https://pycalphad.org) and the `scheil` package (liquidus, solidus, freezing range, Kou index, Clyne–Davies coefficient, phase amounts).
2. **Thermal model** – Rosenthal moving point source: mushy-zone cooling rate, melt-pool width, a geometric lack-of-fusion estimate and the cell spacing λ = A·Ṫ^(-n).
3. **Machine learning** – eight regression algorithms (plus a physics-informed XGBoost variant) trained on 3000 Latin-hypercube samples of composition and process parameters, with SHAP explanations, 2-D/3-D prediction maps, per-alloy process windows and five animations.

> **Scope.** All targets are produced by the CALPHAD and thermal layers, not by experiments. The thermodynamic database is a simplified Al–Si–Mg description built for this project; the conduction-only thermal model ignores melt-pool convection. Treat the results as a screening tool and confirm them experimentally.

## Quick start

```bash
git clone https://github.com/<your-username>/lpbf-alsi10mg-calphad-ml.git
cd lpbf-alsi10mg-calphad-ml
python -m venv .venv && source .venv/bin/activate       # optional
pip install -r requirements.txt
jupyter lab notebooks/LPBF_AlSi10Mg_CALPHAD_ML_Pipeline.ipynb
```

Stored intermediate results are re-used, so the notebook finishes in about a minute. To rebuild everything from the command line:

```bash
python run_all.py --stage all          # complete run, resumes from the caches
python run_all.py --stage calphad      # only the Scheil grid (~7 min on one CPU, resumable with --max-seconds)
python run_all.py --stage models       # model comparison, tuning, learning curves, SHAP
python -m pytest -q tests              # fast unit tests
```

Delete `data/calphad_composition_grid.csv` and the files in `results/` to force a from-scratch recomputation (≈ 20 min on one CPU, 3 GB RAM).

## Repository layout

| Path | Content |
|---|---|
| `notebooks/` | Executed notebook that walks through every stage and displays all figures and tables |
| `src/lpbfcm/config.py` | Alloy set, process ranges, material constants and literature anchors; every assumption lives here |
| `src/lpbfcm/thermo.py` | pycalphad/Scheil wrappers, Kou and Clyne–Davies indices, enthalpy-based latent heat |
| `src/lpbfcm/thermal.py` | Rosenthal cooling rate, melt-pool geometry, lack-of-fusion area, cell spacing, VED |
| `src/lpbfcm/dataset.py` | Composition grid, Latin-hypercube process dataset, per-alloy datasets |
| `src/lpbfcm/mlkit.py` | Model zoo, hold-out / range-extrapolation protocols, blocked-CV feature-set choice, tuning, bootstrap CIs, SHAP |
| `src/lpbfcm/pipeline.py` | Cached training stages (comparison, final models, learning curves, SHAP) |
| `src/lpbfcm/figs_calphad.py`, `figs_ml.py`, `figs_misc.py` | Figure and table generators |
| `src/lpbfcm/anims.py` | The five GIF animations |
| `src/lpbfcm/style.py` | Plot style and the automatic text-overlap checker |
| `src/lpbfcm/report.py` | Tables and `results/results.json` |
| `data/` | `Al_Si_Mg_simplified.tdb`, Scheil grid, process datasets |
| `results/` | Model comparison tables, trained models (pickle), SHAP values, `figure_qa.csv`, `results.json` |
| `figures/` | 300-dpi PNG and vector PDF of every figure (main `Fig01–Fig13`, supplementary `FigS_*`) |
| `animations/` | `Anim1–Anim5` GIFs |
| `tables/` | CSV version of every table |
| `docs/` | Main manuscript, supplementary material and figure briefs (Word), plus the scripts that build them from `results/` and `tables/` |
| `tests/` | Unit tests for the physics helpers |

## Design decisions worth knowing

* **Anchors versus checks.** The Mg₂Si Gibbs energy and the pure-element data were set to reproduce known values; comparing against those values is not a validation. `Table_literature_comparison.csv` labels each entry as *anchor* or *check*. The AlSi10Mg latent heat is a check and deviates by 12.1 % from the literature value used.
* **Two validation protocols.** Random 80/20 hold-out, and a range-extrapolation test that trains without any sample with v > 1500 mm/s or P > 330 W and tests on exactly those samples.
* **Physics-informed inputs are chosen without the test data.** For each target a blocked CV over scan-speed bands inside the training split decides between raw inputs and inputs augmented with VED, P/v and h/t.
* **Figure quality control.** `style.save()` renders each figure, measures the pixel boxes of all text objects and logs overlaps, legends covering data and text on bars to `results/figure_qa.csv` (38 of 38 logged figures pass; the remaining tick-label clashes are resolved automatically by hiding the colliding tick).
* **Seeds.** `SEED = 42` everywhere; the Latin-hypercube sample, splits and model initialisation are deterministic.

## Results at a glance (AlSi10Mg unless stated)

| Quantity | Value |
|---|---|
| Liquidus / Scheil solidus | 867.0 K / 828.0 K |
| Kou index (AlSi10Mg) | 154 K, against a maximum of 1380 K at 2 wt.% Si |
| Cooling rate in the dataset | 3.36e+05 – 9.77e+06 K/s |
| Cell spacing λ in the dataset | 0.25 – 0.73 µm |
| Hold-out R² (λ, W, LOF, Kou, log Ṫ) | 0.999, 0.998, 0.953, 0.999, 0.999 |
| Range-extrapolation R² (same order) | 0.993, 0.985, 0.881, 0.999, 0.991 |

## Citing

Please cite the article (details in `CITATION.cff`) and the underlying tools: pycalphad (Otis and Liu, 2017), scheil (Bocklund et al., 2020), scikit-learn, XGBoost and SHAP.

## Licence

MIT, see `LICENSE`. Replace the placeholder copyright holder before publishing.
