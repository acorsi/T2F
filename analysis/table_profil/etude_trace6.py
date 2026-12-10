#!/usr/bin/env python3
# etude_trace6.py : graphes de l'etape 6 (fin des profils reconstruits) de etude_residu
# (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_trace6.py etude_residu.cfg
#
# lit output_dir, incl_bornes, pad_pitch_cm dans le .cfg et output_dir/etape6/fin_profils.txt ;
# ecrit output_dir/etape6/etude_etape6.pdf
#
# pages :
#   1. noeuds retires par la troncature (n_cut) : distribution par tranche ; moyenne et ecart-type en fonction de
#      l'inclinaison (non rallonges / rallonges) ; fraction de fragments avec n_pos_cut > 0
#   2. d10 = dernier noeud sauve - passage sous 10 % du max (mm) : distribution par tranche ; moyenne et ecart-type
#      en fonction de l'inclinaison, avec le guide racine(s0^2 + (pas / (racine(12) u_xy))^2), s0 ajuste
#   3. effet de l'arrondi de la grille : n_cut et d10 moyens en fonction de arrondi = (n_grid-1) delta - (L_base + dL)
#   4. rallonges : fraction en fonction de l'inclinaison ; d10 rallonges / non rallonges ; n_cut moyen en fonction de Z
#   5. dernier noeud sauve : q_der / q_max par tranche et rallonges ; moyenne en fonction de l'inclinaison et de Z ;
#      phase sous-nodale de end_pos10 (end10 / delta modulo 1 : plate si la chute n'est pas accrochee aux noeuds)

import os
import re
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


def moy_et(x, y, bords):
    """moyenne, ecart-type et effectif de y par intervalle de x (NaN ignores)"""
    m, s, n = [], [], []
    for a, b in zip(bords[:-1], bords[1:]):
        sel = (x >= a) & (x < b) & np.isfinite(y)
        n.append(int(sel.sum()))
        if sel.sum() >= 20:
            m.append(np.mean(y[sel]))
            s.append(np.std(y[sel]))
        else:
            m.append(np.nan)
            s.append(np.nan)
    return np.array(m), np.array(s), np.array(n)


def main():
    if len(sys.argv) != 2:
        print("usage : python3 etude_trace6.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    sans_ral = int(cfg.get("exclure_rallonges", "0").split()[0]) == 1
    base = os.path.join(cfg["output_dir"], "etape6_sans_rallonges" if sans_ral else "etape6")
    pas_mm = 10.0 * float(cfg["pad_pitch_cm"])
    B = [float(v) for v in cfg["incl_bornes"].split(",") if v.strip()]
    D = np.loadtxt(os.path.join(base, "fin_profils.txt"), comments="#", ndmin=2)
    Z, n, ncut, npc = D[:, 2], D[:, 4], D[:, 6], D[:, 7]
    incl, uxy, dL, arr = D[:, 8], D[:, 9], D[:, 11], D[:, 13]
    end10, d10, d25, qder = D[:, 16], D[:, 17], D[:, 18], D[:, 19]
    with open(os.path.join(base, "fin_profils.txt")) as fh:
        tete = fh.readline()
    delta = float(re.search(r"delta = ([0-9.eE+-]+) cm", tete).group(1))
    nzf = ncut                      # les graphes "zeros de fin" portent maintenant sur les noeuds tronques
    ral = dL > 0.0
    nr = ~ral
    tr = [(B[k], B[k + 1]) for k in range(len(B) - 1)]
    insel = lambda a, b: (incl >= a) & ((incl < b) | ((b == B[-1]) & (incl == b)))
    bi = np.arange(0.0, B[-1] + 3.0, 3.0)
    ci = 0.5 * (bi[:-1] + bi[1:])
    out = os.path.join(base, "etude_etape6.pdf")

    with PdfPages(out) as pdf:
        # --- page 1 : noeuds tronques
        fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
        hb = np.arange(-0.5, max(12, nzf.max() + 1.5), 1.0)
        for a, b in tr:
            sel = insel(a, b) & nr
            if sel.any():
                ax[0].hist(nzf[sel], bins=hb, density=True, histtype="step", lw=1.5,
                           label="incl %.0f-%.0f (N = %d)" % (a, b, sel.sum()))
        ax[0].set_xlabel("noeuds retires par la troncature (n_cut)")
        ax[0].set_ylabel("fraction")
        ax[0].set_title("n_cut, fragments non rallonges")
        ax[0].legend(fontsize=8)
        for sel, col, lab in ((nr, "C0", "non rallonges"), (ral, "C3", "rallonges")):
            m, s, _ = moy_et(incl[sel], nzf[sel], bi)
            ax[1].plot(ci, m, "o-", color=col, label=lab + " : moyenne")
            ax[1].plot(ci, s, "s--", color=col, mfc="none", label=lab + " : ecart-type")
        ax[1].set_xlabel("inclinaison (deg)")
        ax[1].set_ylabel("noeuds")
        ax[1].set_title("n_cut en fonction de l'inclinaison")
        ax[1].grid(alpha=0.3)
        ax[1].legend(fontsize=8)
        for sel, col, lab in ((nr, "C0", "non rallonges"), (ral, "C3", "rallonges")):
            m, _, _ = moy_et(incl[sel], 100.0 * (npc[sel] > 0), bi)
            ax[2].plot(ci, m, "o-", color=col, label=lab)
        ax[2].set_xlabel("inclinaison (deg)")
        ax[2].set_ylabel("fragments avec n_pos_cut > 0 (%)")
        ax[2].set_title("charge isolee apres un zero (coupee)")
        ax[2].grid(alpha=0.3)
        ax[2].legend(fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # --- page 2 : distance dernier noeud - chute a 10 %
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        fin = np.isfinite(d10)
        hb = np.linspace(np.nanpercentile(d10, 0.5), np.nanpercentile(d10, 99.5), 60)
        for a, b in tr:
            sel = insel(a, b) & nr & fin
            if sel.any():
                ax[0].hist(d10[sel], bins=hb, density=True, histtype="step", lw=1.5,
                           label="incl %.0f-%.0f : moy %.2f, et %.2f mm" % (a, b, d10[sel].mean(), d10[sel].std()))
        ax[0].set_xlabel("d10 = dernier noeud sauve - passage sous 10 % du max (mm)")
        ax[0].set_ylabel("densite")
        ax[0].set_title("non rallonges")
        ax[0].legend(fontsize=8)
        m10, s10, _ = moy_et(incl[nr], d10[nr], bi)
        m25, s25, _ = moy_et(incl[nr], d25[nr], bi)
        g = pas_mm / np.sqrt(12.0) / np.cos(np.radians(ci))
        ok = np.isfinite(s10)
        s0 = np.sqrt(max(np.mean(s10[ok] ** 2 - g[ok] ** 2), 0.0)) if ok.any() else 0.0
        ax[1].plot(ci, m10, "o-", color="C0", label="d10 : moyenne")
        ax[1].plot(ci, s10, "s--", color="C0", mfc="none", label="d10 : ecart-type")
        ax[1].plot(ci, m25, "o-", color="C2", label="d25 : moyenne")
        ax[1].plot(ci, s25, "s--", color="C2", mfc="none", label="d25 : ecart-type")
        ax[1].plot(ci, np.sqrt(s0 ** 2 + g ** 2), "k:", lw=1.5,
                   label="guide : racine(s0^2 + (pas/(rac12 u_xy))^2), s0 = %.2f mm" % s0)
        ax[1].plot(ci, g, color="0.6", lw=1.0, label="pas/(rac12 u_xy) seul")
        ax[1].set_xlabel("inclinaison (deg)")
        ax[1].set_ylabel("mm")
        ax[1].set_title("non rallonges, en fonction de l'inclinaison")
        ax[1].grid(alpha=0.3)
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # --- page 3 : arrondi de M
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        ba = np.linspace(0.0, 2.0, 11)
        ca = 0.5 * (ba[:-1] + ba[1:])
        for a, b in tr:
            sel = insel(a, b) & nr
            m, _, _ = moy_et(arr[sel], nzf[sel], ba)
            ax[0].plot(ca, m, "o-", label="incl %.0f-%.0f" % (a, b))
            m, _, _ = moy_et(arr[sel], d10[sel], ba)
            ax[1].plot(ca, m, "o-", label="incl %.0f-%.0f" % (a, b))
        ax[0].set_xlabel("arrondi = (n_grid-1) delta - (L_base + dL) (mm)")
        ax[0].set_ylabel("n_cut (moyenne)")
        ax[0].set_title("non rallonges : n_cut contre arrondi de la grille")
        ax[1].set_xlabel("arrondi (mm)")
        ax[1].set_ylabel("d10 moyen (mm)")
        ax[1].plot(ca, ca - ca[0] + np.nanmean(d10[nr & (arr < ba[1])]), "k:", label="pente 1 (guide)")
        ax[1].set_title("non rallonges : d10 contre arrondi")
        for x in ax:
            x.grid(alpha=0.3)
            x.legend(fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # --- page 4 : rallonges et Z
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
        fr = []
        for a, b in zip(bi[:-1], bi[1:]):
            sel = (incl >= a) & (incl < b)
            fr.append(100.0 * ral[sel].mean() if sel.sum() >= 20 else np.nan)
        ax[0].plot(ci, fr, "o-")
        ax[0].set_xlabel("inclinaison (deg)")
        ax[0].set_ylabel("fragments rallonges (%)")
        ax[0].set_title("rallonges")
        ax[0].grid(alpha=0.3)
        hb = np.linspace(np.nanpercentile(d10, 0.5), np.nanpercentile(d10, 99.5), 60)
        for sel, lab in ((nr & fin, "non rallonges"), (ral & fin, "rallonges")):
            if sel.any():
                ax[1].hist(d10[sel], bins=hb, density=True, histtype="step", lw=1.5,
                           label="%s (N = %d)" % (lab, sel.sum()))
        ax[1].set_xlabel("d10 (mm)")
        ax[1].set_ylabel("densite")
        ax[1].set_title("d10 : rallonges / non rallonges")
        ax[1].legend(fontsize=8)
        bz = np.arange(np.floor(Z.min()) - 0.5, Z.max() + 1.5, 1.0)
        cz = 0.5 * (bz[:-1] + bz[1:])
        for a, b in tr:
            sel = insel(a, b) & nr
            m, _, _ = moy_et(Z[sel], nzf[sel], bz)
            ax[2].plot(cz, m, "o-", ms=3, label="incl %.0f-%.0f" % (a, b))
        ax[2].set_xlabel("Z")
        ax[2].set_ylabel("n_cut (moyenne)")
        ax[2].set_title("non rallonges : en fonction de Z")
        ax[2].grid(alpha=0.3)
        ax[2].legend(fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # --- page 5 : dernier noeud sauve, phase de la chute
        fig, ax = plt.subplots(2, 2, figsize=(13, 9))
        hb = np.linspace(0.0, 1.0, 51)
        for a, b in tr:
            sel = insel(a, b) & nr & np.isfinite(qder)
            if sel.any():
                ax[0, 0].hist(qder[sel], bins=hb, density=True, histtype="step", lw=1.5,
                              label="incl %.0f-%.0f, non rallonges" % (a, b))
        sel = ral & np.isfinite(qder)
        if sel.any():
            ax[0, 0].hist(qder[sel], bins=hb, density=True, histtype="step", lw=2.0, color="k",
                          label="rallonges, toutes tranches")
        ax[0, 0].set_xlabel("dernier noeud sauve / maximum")
        ax[0, 0].set_ylabel("densite")
        ax[0, 0].set_yscale("log")
        ax[0, 0].set_title("valeur du dernier noeud")
        ax[0, 0].legend(fontsize=8)
        for sel, col, lab in ((nr, "C0", "non rallonges"), (ral, "C3", "rallonges")):
            m, s_, _ = moy_et(incl[sel], qder[sel], bi)
            ax[0, 1].plot(ci, m, "o-", color=col, label=lab + " : moyenne")
            ax[0, 1].plot(ci, s_, "s--", color=col, mfc="none", label=lab + " : ecart-type")
        ax[0, 1].set_xlabel("inclinaison (deg)")
        ax[0, 1].set_ylabel("dernier noeud / maximum")
        ax[0, 1].set_title("dernier noeud en fonction de l'inclinaison")
        ax[0, 1].grid(alpha=0.3)
        ax[0, 1].legend(fontsize=8)
        for a, b in tr:
            sel = insel(a, b) & nr
            m, _, _ = moy_et(Z[sel], qder[sel], bz)
            ax[1, 0].plot(cz, m, "o-", ms=3, label="incl %.0f-%.0f" % (a, b))
        ax[1, 0].set_xlabel("Z")
        ax[1, 0].set_ylabel("dernier noeud / maximum (moyenne)")
        ax[1, 0].set_title("non rallonges : dernier noeud en fonction de Z")
        ax[1, 0].grid(alpha=0.3)
        ax[1, 0].legend(fontsize=8)
        ph = np.mod(end10 / delta, 1.0)
        hp = np.linspace(0.0, 1.0, 41)
        for a, b in tr:
            sel = insel(a, b) & nr & np.isfinite(ph)
            if sel.any():
                ax[1, 1].hist(ph[sel], bins=hp, density=True, histtype="step", lw=1.5, label="incl %.0f-%.0f" % (a, b))
        sel = ral & np.isfinite(ph)
        if sel.any():
            ax[1, 1].hist(ph[sel], bins=hp, density=True, histtype="step", lw=2.0, color="k", label="rallonges")
        ax[1, 1].axhline(1.0, color="0.5", lw=0.8)
        ax[1, 1].set_xlabel("phase de end_pos10 entre deux noeuds (end10 / delta modulo 1)")
        ax[1, 1].set_ylabel("densite")
        ax[1, 1].set_title("accrochage de la chute aux noeuds (plat = aucun)")
        ax[1, 1].legend(fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("ecrit : " + out)


if __name__ == "__main__":
    main()
