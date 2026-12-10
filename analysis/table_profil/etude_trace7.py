#!/usr/bin/env python3
# etude_trace7.py : graphes de l'etape 7 (position de fin par classe) de etude_residu
# (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_trace7.py etude_residu.cfg
#
# lit output_dir, exclure_rallonges, incl_bornes, trace_Z dans le .cfg et output_dir/etape7/{fin_classes.txt,
# fin_reduite.txt} ; ecrit output_dir/etape7/etude_etape7.pdf
#
# pages :
#   1. pour chaque Z de trace_Z : moyenne et sigma de dend par region de KE/A (centre de la region), par tranche
#      d'inclinaison ; non rallonges (traits pleins), rallonges (tirets)
#   2. sigma (mm) et sigma en x (cm/u) en fonction de Z, par region (non rallonges) ; ligne : delta / racine(12)
#   3. fraction de rallonges en fonction de Z, par region et tranche
#   4. distribution reduite : quantiles contre quantiles gaussiens, et ecart a la gaussienne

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
        print("usage : python3 etude_trace7.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    sans_ral = int(cfg.get("exclure_rallonges", "0").split()[0]) == 1
    base = os.path.join(cfg["output_dir"], "etape7_sans_rallonges" if sans_ral else "etape7")
    bornes = [float(v) for v in cfg["incl_bornes"].split(",") if v.strip()]
    tn = ["%.0f-%.0f" % (a, b) for a, b in zip(bornes[:-1], bornes[1:])]
    trace_Z = [int(v) for v in cfg.get("trace_Z", "").split(",") if v.strip()]
    delta_mm = 2.0
    # colonnes : Z dz ok region keA_min keA_max tranche rallonge N frac moy sigma asym aplat pente sigma_res sigma_x
    C = np.loadtxt(os.path.join(base, "fin_classes.txt"))
    R = np.loadtxt(os.path.join(base, "fin_reduite.txt"))
    Z, reg, tr, ral = C[:, 0].astype(int), C[:, 3].astype(int), C[:, 6].astype(int), C[:, 7].astype(int)
    kc = 0.5 * (C[:, 4] + C[:, 5])
    NR = reg.max() + 1
    NI = tr.max() + 1
    Zs = np.unique(Z)
    if not trace_Z:
        trace_Z = list(Zs[::max(1, len(Zs) // 6)])

    sortie = os.path.join(base, "etude_etape7.pdf")
    with PdfPages(sortie) as pdf:
        # page 1
        nz = len(trace_Z)
        fig, axs = plt.subplots(2, nz, figsize=(3.2 * nz, 7), squeeze=False)
        for j, z in enumerate(trace_Z):
            for t in range(NI):
                for s, ls in ((0, "-"), (1, "--")):
                    sel = (Z == z) & (tr == t) & (ral == s)
                    o = np.argsort(kc[sel])
                    axs[0, j].plot(kc[sel][o], C[sel, 10][o], "o" + ls, color="C%d" % t, ms=3,
                                   label=("incl " + tn[t]) if s == 0 else None)
                    axs[1, j].plot(kc[sel][o], C[sel, 11][o], "o" + ls, color="C%d" % t, ms=3)
            dz = C[Z == z, 1][0] if np.any(Z == z) else -1
            axs[0, j].set_title("Z = %d (+-%d)" % (z, dz))
            axs[1, j].set_xlabel("KE/A apparent (MeV/u)")
            axs[1, j].axhline(delta_mm / np.sqrt(12), color="k", lw=0.6, ls=":")
            for ax in axs[:, j]:
                ax.grid(alpha=0.3)
        axs[0, 0].set_ylabel("moyenne de dend (mm)")
        axs[1, 0].set_ylabel("sigma de dend (mm)")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle("position de fin par region de KE/A : non rallonges (plein), rallonges (tirets)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # page 2
        fig, axs = plt.subplots(1, 2, figsize=(13, 5))
        for r in range(NR):
            for t in range(NI):
                sel = (reg == r) & (tr == t) & (ral == 0)
                o = np.argsort(Z[sel])
                lab = "region %d, incl %s" % (r, tn[t])
                axs[0].plot(Z[sel][o], C[sel, 11][o], "o-", color="C%d" % r, alpha=0.4 + 0.2 * t, ms=3, label=lab)
                axs[1].plot(Z[sel][o], C[sel, 16][o], "o-", color="C%d" % r, alpha=0.4 + 0.2 * t, ms=3)
        axs[0].axhline(delta_mm / np.sqrt(12), color="k", lw=0.8, ls=":", label="delta / racine(12)")
        axs[0].set_ylabel("sigma de dend (mm)")
        axs[1].set_ylabel("sigma en x (cm/u)")
        for ax in axs:
            ax.set_xlabel("Z")
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=6, ncol=2)
        fig.suptitle("uniformite de sigma entre les Z : mm le long de la trace, ou x = r/A (non rallonges)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # page 3
        fig, ax = plt.subplots(figsize=(9, 5))
        for r in range(NR):
            for t in range(NI):
                sel = (reg == r) & (tr == t) & (ral == 0)
                o = np.argsort(Z[sel])
                ax.plot(Z[sel][o], C[sel, 9][o], "o-", color="C%d" % t, alpha=0.4 + 0.25 * r, ms=3,
                        label=("incl %s" % tn[t]) if r == 0 else None)
        ax.set_xlabel("Z")
        ax.set_ylabel("fraction de rallonges")
        ax.set_title("fraction de profils rallonges par la reco (couleur : tranche ; teinte : region de KE/A)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # page 4
        noms = ["non rallonges"] + ["incl " + t for t in tn] + ["rallonges"]
        fig, axs = plt.subplots(1, 2, figsize=(13, 5))
        g = R[:, 1]
        for k, nm in enumerate(noms):
            axs[0].plot(g, R[:, 2 + k], "-", label=nm)
            axs[1].plot(g, R[:, 2 + k] - g, "-", label=nm)
        axs[0].plot(g, g, "k:", lw=0.8)
        axs[0].set_xlabel("quantile gaussien")
        axs[0].set_ylabel("quantile de z")
        axs[1].set_xlabel("quantile gaussien")
        axs[1].set_ylabel("quantile de z - quantile gaussien")
        axs[1].axhline(0, color="k", lw=0.6)
        for ax in axs:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("distribution reduite z = (dend - moyenne) / sigma de la classe")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("graphes : %s" % sortie)


if __name__ == "__main__":
    main()
