import random
from datetime import datetime
from pathlib import Path
from matplotlib import pyplot as plt

import numpy as np

# ---------------------------- SWITCHES ------------------------------- #
DEBUG_SWITCH = 1  # DEBUG SWITCH

# ---------------------------- PATHS ------------------------------- #

ROOT = Path(__file__).resolve().parents[1]

# --- DATA ---
DATA_DIR = ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DOWNLOADS = Path.home() / "Downloads"

# --- RESULTS ---
RESULTS_DIR = ROOT / "results"

# --- PLOTS ---
PLOTS_DIR = RESULTS_DIR / "plots"

# --- MODELS ---
MODELS_DIR = RESULTS_DIR / "models"

# ---------------------------- PARAMS ------------------------------- #

# --- EXPERIMENT CONSTANTS ---
SEED = 42  # one seed for every random operation
LABELS = ["World", "Sports", "Business", "Sci/Tech"]  # index = AG News label id
VAL_FRACTION = 0.10  # 10% of official train becomes validation


def set_seed(seed: int = SEED) -> None:
    """Fix Python and NumPy randomness (PyTorch is seeded inside the notebook)."""
    random.seed(seed)
    np.random.seed(seed)


# --- LOGS ---
LOGS_DIR = ROOT / "logs"

LOG_PATH = LOGS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

REMOVE_OLD_DIRS = [DATA_PROCESSED_DIR, RESULTS_DIR]
CREATE_DIRS = [DATA_PROCESSED_DIR, RESULTS_DIR, PLOTS_DIR, MODELS_DIR]

# ---------------------------- STYLE ------------------------------- #
PALETTE = {
    'navy': '#1E3A5F',
    'blue': '#2563EB',
    'teal': '#0891B2',
    'sky': '#7DD3FC',
    'green': '#059669',
    'red': '#DC2626',
    'amber': '#D97706',
    'gray': '#64748B',
    'lgray': '#CBD5E1',
    'offwhite': '#F8FAFC',
}

LINE_COLOURS = ['#0891B2', '#DC2626', '#059669', '#D97706', '#7C3AED']

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.color': '#E2E8F0',
    'grid.linewidth': 0.6,
    'figure.dpi': 150,
})
