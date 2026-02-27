"""
Hyperparameters and experiment configuration.
Based on Table 3 and Section 4.1 of Sellami et al. (2024).
"""

# --- GNN Hyperparameters ---
LEARNING_RATE = 0.0001
BATCH_SIZE = 10000
NUM_EPOCHS = 100
HIDDEN_DIM = 32
NUM_HEADS = 4  # GAT multi-head attention

# --- Random Forest Hyperparameters ---
RF_N_ESTIMATORS = 100
RF_CRITERION = "poisson"
RF_MAX_DEPTH = 40

# --- Feature Sets ---
# Set A: CmdCode + Year + Distance + GDP
FEATURE_SET_A = ["cmdCode", "refYear", "dist", "gdp_o", "gdp_d"]
# Set B: CmdCode + Year + Distance + GDPcap + Population
FEATURE_SET_B = ["cmdCode", "refYear", "dist", "gdpcap_o", "gdpcap_d", "pop_o", "pop_d"]

# --- Node features (country-level attributes) ---
NODE_FEATURES = ["gdp", "gdpcap", "pop"]

# --- Data ---
YEARS = list(range(2017, 2023))  # 2017-2022
NUM_REPORTERS = 162
NUM_PARTNERS = 203
NUM_COMMODITIES = 5385
DEFAULT_SAMPLE_SIZE = 500_000

# --- Paths ---
DATA_DIR = "data"
OUTPUT_DIR = "outputs"
