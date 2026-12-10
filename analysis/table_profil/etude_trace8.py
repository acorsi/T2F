#!/usr/bin/env python3
# etude_trace8.py : graphes de l'etape 8 (test du tirage de n) de etude_residu
# (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_trace8.py etude_residu.cfg
#
# lit output_dir, exclure_rallonges, incl_bornes dans le .cfg et output_dir/etape8/{fin_test_k.txt,
# fin_test_phase.txt, fin_test_classes.txt} ; ecrit output_dir/etape8/etude_etape8.pdf
#
# pages :
#   1. distribution de k = n - arrondi(L / pas) : reel, tire avec phase, tire sans phase ; toutes inclinaisons et
#      par tranche (echelle log)
#   2. dend (moyenne, ecart-type) en fonction de la phase de la cible
#   3. par classe : chi2/ndf (avec / sans phase) ; ecart-type de k et fraction de rallonges, tire contre reel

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
    if len(sys.argv) != 2:
        print("usage : python3 etude_trace8.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    sans_ral = int(cfg.get("exclure_rallonges", "0").split()[0]) == 1
    base = os.path.join(cfg["output_dir"], "etape8_sans_rallonges" if sans_ral else "etape8")
    bornes = [float(v) for v in cfg["incl_bornes"].split(",") if v.strip()]
    tn = ["toutes"] + ["%.0f-%.0f" % (a, b) for a, b in zip(bornes[:-1], bornes[1:])]
    K = np.loadtxt(os.path.join(base, "fin_test_k.txt"))
    P = np.loadtxt(os.path.join(base, "fin_test_phase.txt"))
    C = np.loadtxt(os.path.join(base, "fin_test_classes.txt"))
    sortie = os.path.join(base, "etude_etape8.pdf")
    with PdfPages(sortie) as pdf:
        fig, axs = plt.subplots(1, len(tn), figsize=(4 * len(tn), 4.5), squeeze=False)
        k = K[:, 0]
        for j, t in enumerate(tn):
            ax = axs[0, j]
            r, p, s = K[:, 1 + 3 * j], K[:, 2 + 3 * j], K[:, 3 + 3 * j]
            ax.bar(k, r, width=0.8, color="0.8", label="reel")
            ax.plot(k, p, "o-", color="C0", ms=4, label="tire avec phase")
            ax.plot(k, s, "s--", color="C3", ms=3, label="tire sans phase")
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 1)
            ax.set_xlabel("k = n - arrondi(L / pas)")
            ax.set_title("incl " + t)
            ax.grid(alpha=0.3)
        axs[0, 0].set_ylabel("fraction")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle("nombre de noeuds par rapport a la longueur attendue (cibles paires, donneurs impairs)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
        ph = P[:, 0]
        for col, lab, st in ((2, "reel", "ko-"), (4, "avec phase", "o-"), (6, "sans phase", "s--")):
            axs[0].plot(ph, P[:, col], st, ms=4, label=lab)
            axs[1].plot(ph, P[:, col + 1], st, ms=4, label=lab)
        axs[0].set_ylabel("moyenne de dend (mm)")
        axs[1].set_ylabel("ecart-type de dend (mm)")
        for ax in axs:
            ax.set_xlabel("phase de la cible (fraction de pas)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("position de fin en fonction de la phase de la grille")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
        b = np.linspace(0, 8, 41)
        axs[0].hist(C[np.isfinite(C[:, 11]), 11], bins=b, histtype="step", color="C0", label="avec phase")
        axs[0].hist(C[np.isfinite(C[:, 13]), 13], bins=b, histtype="step", color="C3", label="sans phase")
        axs[0].axvline(1, color="k", lw=0.6)
        axs[0].set_xlabel("chi2 / ndf par classe")
        axs[0].set_ylabel("classes")
        axs[0].legend(fontsize=7)
        lim = [np.nanmin(C[:, 6]) * 0.9, np.nanmax(C[:, 6]) * 1.1]
        axs[1].plot(C[:, 6], C[:, 8], "o", ms=3, color="C0", label="avec phase")
        axs[1].plot(C[:, 6], C[:, 10], "s", ms=3, color="C3", label="sans phase")
        axs[1].plot(lim, lim, "k:", lw=0.8)
        axs[1].set_xlabel("ecart-type de k, reel")
        axs[1].set_ylabel("ecart-type de k, tire")
        axs[1].legend(fontsize=7)
        lim = [0, np.nanmax(C[:, 15:17]) * 1.1]
        axs[2].plot(C[:, 15], C[:, 16], "o", ms=3, color="C0")
        axs[2].plot(lim, lim, "k:", lw=0.8)
        axs[2].set_xlabel("fraction de rallonges, reel")
        axs[2].set_ylabel("fraction de rallonges, tire avec phase")
        for ax in axs:
            ax.grid(alpha=0.3)
        fig.suptitle("par classe (groupe de Z, region de KE/A, tranche)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("graphes : %s" % sortie)


if __name__ == "__main__":
    main()
