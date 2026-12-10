#!/usr/bin/env python3
# etude_trace10.py : graphes de l'etape 10 (pentes du residu de fin et du vertex) de etude_residu
# (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_trace10.py etude_residu.cfg
#
# lit output_dir, exclure_rallonges, incl_bornes dans le .cfg et output_dir/etape10/regressions.txt ;
# ecrit output_dir/etape10/etude_etape10.pdf
# pages : 1. pente en KE/A (effet de 0.1 MeV/u) et en position de fin (effet de 1 mm) en fonction du noeud, un trait
#            par Z (toutes tranches) ; 2. memes pentes en fonction de Z pour fin-0..3 et vertex+0..2 ;
#            3. pente en KE/A par tranche d'inclinaison (mediane sur les Z)

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def lire_cfg(path):
    cfg = {}
    with open(path) as f:
        for ligne in f:
            s = ligne.split("#", 1)[0].strip()
            if not s or "=" not in s:
                continue
            k, v = s.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def main():
    cfg = lire_cfg(sys.argv[1])
    sans_ral = int(cfg.get("exclure_rallonges", "0").split()[0]) == 1
    base = os.path.join(cfg["output_dir"], "etape10_sans_rallonges" if sans_ral else "etape10")
    bornes = [float(v) for v in cfg["incl_bornes"].split(",") if v.strip()]
    R = np.loadtxt(os.path.join(base, "regressions.txt"))
    Z, T, zone, k = R[:, 0].astype(int), R[:, 1].astype(int), R[:, 2].astype(int), R[:, 3].astype(int)
    b, sb, c = R[:, 6], R[:, 7], R[:, 8]
    Zs = sorted(set(Z))
    cm = plt.get_cmap("viridis")
    with PdfPages(os.path.join(base, "etude_etape10.pdf")) as pdf:
        fig, axs = plt.subplots(2, 2, figsize=(13, 8))
        for i, z in enumerate(Zs):
            col = cm(i / max(1, len(Zs) - 1))
            for zo in (0, 1):
                s = (Z == z) & (T == -1) & (zone == zo)
                o = np.argsort(k[s])
                axs[0, zo].plot(k[s][o], 0.1 * b[s][o], "-", color=col, lw=0.8)
                axs[1, zo].plot(k[s][o], c[s][o], "-", color=col, lw=0.8)
        axs[0, 0].set_title("noeuds de fin (k depuis le dernier)")
        axs[0, 1].set_title("noeuds du vertex (m depuis le vertex)")
        axs[0, 0].set_ylabel("pente KE/A : effet de 0.1 MeV/u (unites de z')")
        axs[1, 0].set_ylabel("pente position de fin : effet de 1 mm")
        for ax in axs.ravel():
            ax.axhline(0, color="k", lw=0.6)
            ax.grid(alpha=0.3)
        fig.suptitle("pentes du residu normalise, un trait par Z (couleur : Z croissant), toutes inclinaisons")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
        for zo, kk, st in ((0, 0, "o-"), (0, 1, "s-"), (0, 2, "^-"), (0, 3, "v-"), (1, 0, "o--"), (1, 1, "s--"), (1, 2, "^--")):
            s = (T == -1) & (zone == zo) & (k == kk)
            o = np.argsort(Z[s])
            lab = ("fin-%d" if zo == 0 else "vertex+%d") % kk
            axs[0].errorbar(Z[s][o], 0.1 * b[s][o], yerr=0.1 * sb[s][o], fmt=st, ms=3, label=lab)
            axs[1].plot(Z[s][o], c[s][o], st, ms=3, label=lab)
        axs[0].set_ylabel("pente KE/A : effet de 0.1 MeV/u")
        axs[1].set_ylabel("pente position de fin : effet de 1 mm")
        for ax in axs:
            ax.set_xlabel("Z")
            ax.axhline(0, color="k", lw=0.6)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
        for t in range(len(bornes) - 1):
            for zo in (0, 1):
                kk = sorted(set(k[zone == zo]))
                med = [np.nanmedian(0.1 * b[(T == t) & (zone == zo) & (k == x)]) for x in kk]
                axs[zo].plot(kk, med, "o-", ms=3, label="incl %.0f-%.0f" % (bornes[t], bornes[t + 1]))
        axs[0].set_title("fin : mediane sur les Z de la pente KE/A (0.1 MeV/u)")
        axs[1].set_title("vertex : mediane sur les Z de la pente KE/A (0.1 MeV/u)")
        for ax in axs:
            ax.axhline(0, color="k", lw=0.6)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("graphes : %s" % os.path.join(base, "etude_etape10.pdf"))


if __name__ == "__main__":
    main()
