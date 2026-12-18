"""
Plot the RM vs MLP for cases converged as output by the
`analyze_static_wavefront_convergence` script.
Plot for the LLOWFS NN paper.
"""

import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# CONFIG VALUES
# ==============================================================================

ITERATIONS = 20
WAVEFRONTS_PER_BAR = 5000
THRESHOLD = 1e-9
GAIN_VALUES = (-0.6, -0.2, 0)
BAR_WIDTH = 0.3

# MLP: [V12m] `mlp_llowfs_12_1`
# RM: `fixed_40nm_pm`
# SCALING   Z2-3  Z4-8  Z9-24 | Capture CNN      RM
#  4        2000    80     40 |         285       1
#  3.5      1750    70     35 |         710       5
#  3        1500    60     30 |        1393      18
#  2.5      1250    50     25 |        2313      33
#  2        1000    40     20 |        3684      56
#  1.5       750    30     15 |        4886     100
#  1.25      625    25   12.5 |        5000     178
#  1         500    20     10 |        5000     285
#  0.5       250    10      5 |        5000    1183
#  0.25      125     5    2.5 |        5000    4337
#  0.125    62.5   2.5   1.25 |        5000    5000
#  0.0625  31.25  1.25  0.625 |        5000    5000
SCALE_FACTORS = [0.125, 0.25, 0.5, 1, 2, 3, 4]
Y_MLP = [5000, 5000, 5000, 5000, 3684, 1393, 285]
Y_RM = [5000, 4337, 1183, 285, 56, 18, 1]

# ==============================================================================

# Load in the style file
plt.style.use('plot_styling.mplstyle')

# Create the subplot
fig, ax = plt.subplots(figsize=(16, 8))


def _display_bars(y_values, offset, color, label):
    ax.bar(
        np.arange(len(y_values)) + offset,
        y_values,
        width=BAR_WIDTH,
        align='center',
        label=label,
        color=color,
        edgecolor='black',
    )


# Display the bars for both the NN and RM
_display_bars(Y_RM, -BAR_WIDTH / 2, 'tab:red', 'RM')
_display_bars(Y_MLP, BAR_WIDTH / 2, 'tab:blue', 'MLP')

# Set the limits on the y axis along with the correct ticks
ax.set_ylim([0, WAVEFRONTS_PER_BAR * 1.015])
ax.set_yticks(np.linspace(0, WAVEFRONTS_PER_BAR, 6))

# The margin inside the actual plotting area needs to be smaller
ax.margins(0.005)

# The scale factor values should be the tick labels
ax.set_xticklabels([None, *SCALE_FACTORS])

# Set the titles and axis labels
plt.title('Static Wavefront Capture: RM vs. MLP', pad=45)
ax.set_xlabel('Aberration Scaling Factor, $k$\n')
ax.set_ylabel(f'Wavefronts Captured (out of {WAVEFRONTS_PER_BAR:,})')

# https://stackoverflow.com/a/43439132
plt.legend(
    bbox_to_anchor=(0, 1.02, 1, 0.2),
    loc='lower center',
    borderaxespad=0,
    ncol=3,
)

plt.grid(axis='y', color='black', linestyle='--', linewidth=1)

plt.tight_layout()
plt.savefig('convergence_plot.png')
