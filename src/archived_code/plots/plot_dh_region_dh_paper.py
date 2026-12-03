"""
Plot the DH region side-by-side for Iterations 0 and 4.
For the SPIE DH NN paper.
"""

from astropy.io import fits
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np


plt.style.use('plot_styling.mplstyle')
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, layout='constrained')
fig.suptitle(r'DH Contrast Evolution (2.4–10.4 $\lambda$/D Control Region)')

labels = np.array([1, 20, 40, 60, 80, 100])
ticks = labels - 1

for ax, iter_idx in zip(axes, [0, 4]):
    data = np.log10(
        fits.getdata(
            '~/Downloads/dh_contrast_data_dh_paper/'
            f'sim_system_rx_picture_d_efcnn_pol0_scif_contrast_loop_00000{iter_idx}_sense_0000_lohi_0000_wave_avg.fits'
        )
    )
    ny, nx = data.shape

    image = ax.imshow(data, vmin=-10, vmax=-2, cmap='magma', origin='lower')
    ax.set_title(f'Iteration {iter_idx}')
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Science X [pixels]')

    center = ((nx - 1) / 2, (ny - 1) / 2)
    for radius in (6, 30):
        circle = plt.Circle(
            center,
            radius,
            color='white',
            fill=False,
            linestyle='--',
            linewidth=1.2,
            path_effects=[pe.withStroke(linewidth=2.2, foreground='black')],
        )
        ax.add_patch(circle)

axes[0].set_ylabel('Science Y [pixels]')

cax = axes[1].inset_axes([1.03, 0, 0.05, 1])
cbar = fig.colorbar(image, cax=cax)
cbar.set_label(r'$\log_{10}$(Contrast)')

plt.savefig('dh_region.png')
