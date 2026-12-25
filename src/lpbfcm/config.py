"""Central configuration: paths, alloy set, material constants and literature anchors.

Every number that is an assumption (not computed) lives here so that it can be
audited, changed and reported in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, FIG, TAB, ANI, RES = (ROOT / d for d in ("data", "figures", "tables", "animations", "results"))
for _p in (DATA, FIG, TAB, ANI, RES):
    _p.mkdir(parents=True, exist_ok=True)

TDB_PATH = DATA / "Al_Si_Mg_simplified.tdb"
COMPS = ["AL", "SI", "MG", "VA"]
PHASES = ["LIQUID", "FCC_A1", "DIAMOND_A4", "MG2SI"]
P_ATM = 101325.0
MOLAR_MASS = {"AL": 26.982, "SI": 28.085, "MG": 24.305}  # g/mol

# ---- material set (Mg fixed at 0.4 wt.% for the Si series) -------------------
ALLOYS = [  # key, label, wt.% Si, wt.% Mg
    ("A0.5", "Al-0.5Si-0.4Mg", 0.5, 0.4),
    ("A1", "Al-1Si-0.4Mg", 1.0, 0.4),
    ("A2", "Al-2Si-0.4Mg", 2.0, 0.4),
    ("A4", "Al-4Si-0.4Mg", 4.0, 0.4),
    ("A6", "Al-6Si-0.4Mg", 6.0, 0.4),
    ("A7", "AlSi7Mg (A356-type)", 7.0, 0.4),
    ("A10", "AlSi10Mg", 10.0, 0.4),
    ("A12", "Al-12Si-0.4Mg", 12.0, 0.4),
]
ALLOY_COLORS = ["#7F0000", "#C0392B", "#E67E22", "#D4AC0D", "#27AE60",
                "#16A085", "#1F618D", "#6C3483"]
REF_KEY = "A10"

# ---- composition grid for the CALPHAD dataset ---------------------------------
SI_GRID = [0.5, 1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
MG_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]

# ---- thermophysical constants for the Rosenthal model -------------------------
MAT = dict(
    rho=2670.0,      # kg/m3   [Mukherjee 2018, Table 1]
    k=113.0,         # W/m/K   [Mukherjee 2018, Table 1, mid-range value]
    cp=1150.0,       # J/kg/K  Al near 800 K (assumed constant)
    eta=0.40,        # effective absorptivity (assumption; sensitivity in SI)
    T0=308.15,       # K, default platform temperature (35 C)
)
MAT["alpha"] = MAT["k"] / (MAT["rho"] * MAT["cp"])  # m2/s

# cell / secondary-arm spacing  lambda = A * Tdot^-n   (lambda in um, Tdot in K/s)
SPACING = dict(A=43.0, n=0.32)          # AlSi10Mg, Tang et al. as adopted by Mukherjee 2018
SPACING_ALT = dict(A=38.4, n=0.33)      # Takata et al. 2022 (fast-scanning calorimetry)
SPACING_ALT2 = dict(A=165.0, n=0.40)    # constants used for AlSi10Mg by Leis et al. 2022
D_SOLID_SI = 1.0e-12                    # m2/s, assumed order-of-magnitude (see SI)

# ---- process-parameter box used for the synthetic LPBF dataset ----------------
PROCESS_RANGES = dict(
    Si=(0.5, 14.0), Mg=(0.1, 1.0),
    P=(100.0, 400.0),        # W
    v=(400.0, 2000.0),       # mm/s
    h=(50.0, 180.0),         # um
    t=(20.0, 80.0),          # um
    T0=(308.15, 473.15),     # K
)
FEATURES = ["Si", "Mg", "P", "v", "h", "t", "T0"]
FEATURE_LABELS = {"Si": "Si (wt.%)", "Mg": "Mg (wt.%)", "P": "P (W)", "v": "v (mm/s)",
                  "h": "h (\u00b5m)", "t": "t (\u00b5m)", "T0": "T$_0$ (K)"}
TARGETS = {
    "lam": dict(label="Cell spacing \u03bb (\u00b5m)", short="\u03bb"),
    "W": dict(label="Melt-pool width W (\u00b5m)", short="W"),
    "LOF": dict(label="Lack-of-fusion area (%)", short="LOF"),
    "kou": dict(label="Kou index (K)", short="Kou"),
    "logTdot": dict(label="log$_{10}$ cooling rate (K/s)", short="log Tdot"),
}
HYER_VED_WINDOW = (32.0, 54.0)  # J/mm3, dense AlSi10Mg window reported by Hyer et al. 2020
SEED = 42

# ---- literature anchors / checks ---------------------------------------------
# kind: 'anchor' = quantity the database was built to reproduce (not an independent test)
#       'check'  = quantity not used in building the database
LITERATURE = [
    # key, label, unit, reference value, source, kind
    ("Tm_Al", "Pure Al melting point", "K", 933.47, "SGTE unary data [Dinsdale 1991]", "anchor"),
    ("Lf_Al", "Pure Al latent heat", "kJ/kg", 396.97, "SGTE unary data [Dinsdale 1991]", "anchor"),
    ("TE_AlSi", "Al-Si eutectic temperature", "K", 850.15, "Murray and McAlister 1984", "anchor"),
    ("TL_10", "AlSi10Mg liquidus", "K", 867.0, "Mukherjee et al. 2018", "check"),
    ("TS_10", "AlSi10Mg solidus (equilibrium)", "K", 831.0, "Mukherjee et al. 2018", "check"),
    ("Lf_10", "AlSi10Mg latent heat", "kJ/kg", 423.0, "Mukherjee et al. 2018", "check"),
]

# reference process condition used for single-case plots (VED = 50 J/mm3, inside the Hyer window)
REF_PROC = dict(P=200.0, v=1000.0, h=100.0, t=40.0, T0=308.15)
