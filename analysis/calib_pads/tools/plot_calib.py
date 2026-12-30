"""Figure de controle de calib_pads.   usage : python3 plot_calib.py ../calib_test   (= cle 'sortie' du .cfg)"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = sys.argv[1]
t = np.loadtxt(base + "_k.txt")
p = np.loadtxt(base + "_profils.txt")
ok = t[:, 5] > 0
r, err, ecart = t[ok, 3], t[ok, 7], t[ok, 9]
haut = t[ok, 2] > 0

fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
for sel, m, nom in ((haut, "o", "y > 0"), (~haut, "s", "y < 0")):
    ax[0].plot(r[sel], ecart[sel], m, ms=3.5, mfc="none", label=nom)
o = np.argsort(r)
lisse = np.convolve(np.pad(err[o], 15, mode="edge"), np.ones(31) / 31, mode="valid")
ax[0].fill_between(r[o], -lisse, lisse, color="0.8", zorder=0, label="erreur statistique prévue")
ax[0].axhline(0, color="k", lw=0.8)
ax[0].set(xlabel="distance au centre (cm)", ylabel="k × gain faux − 1 (%)", ylim=(-3, 3), title="Écart de calibration par pad")
ax[0].legend(fontsize=8)

ax[1].scatter(t[~ok, 1], t[~ok, 2], c="0.85", s=16, marker="s", label="non calibré")
sc = ax[1].scatter(t[ok, 1], t[ok, 2], c=ecart, s=16, marker="s", cmap="RdBu_r", vmin=-1, vmax=1)
ax[1].set(xlabel="x (cm)", ylabel="y (cm)", aspect="equal", title="Écart sur le plan de pads")
ax[1].legend(fontsize=8, loc="upper right")
fig.colorbar(sc, ax=ax[1], label="écart (%)", extend="both")

ax[2].plot(p[:, 0], p[:, 1] / 1e3, "o-", ms=3, label="plus grande charge")
ax[2].plot(p[:, 0], p[:, 2] / 1e3, "s--", ms=3, label="plus petite charge")
ax[2].set(xlabel="distance au vertex (cm)", ylabel="charge moyenne (10³ e⁻/cm)", title="Profils moyens ajustés", ylim=(0, None))
ax[2].legend(fontsize=8)
fig.savefig(base + ".png", dpi=130)
print("figure :", base + ".png")
