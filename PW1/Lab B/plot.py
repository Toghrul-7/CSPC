import os

import matplotlib
matplotlib.use("Agg")  # no display needed, avoids GUI errors
import matplotlib.pyplot as plt
import numpy as np

# Always work relative to this script's folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "decay_observed.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "figure.png")

LAMBDA = 0.3

# 1. Read data (comma delimiter, skip header row)
data = np.loadtxt(DATA_FILE, delimiter=",", skiprows=1)
t = data[:, 0]
observed = data[:, 1]

# 2. N0 = first observed value, analytical decay law
N0 = observed[0]
analytical = N0 * np.exp(-LAMBDA * t)

# 3. 1x2 subplot with shared axes
fig, (ax1, ax2) = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4))

ax1.scatter(t, observed, color="tab:blue", s=20)
ax1.set_title("Observed data")
ax1.set_xlabel("Time")
ax1.set_ylabel("Count")

ax2.plot(t, analytical, color="tab:red")
ax2.set_title("Analytical: N0 * exp(-lambda * t)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Count")

fig.tight_layout()

# 4. Save figure
fig.savefig(OUTPUT_FILE, dpi=150)
print("Saved", OUTPUT_FILE)

