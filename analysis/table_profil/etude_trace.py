#!/usr/bin/env python3
# etude_trace.py : graphes de l'etape 1 de etude_residu (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_trace.py etude_residu.cfg
#
# lit output_dir et trace_Z (liste de Z separes par des virgules) dans le .cfg ;
# ecrit output_dir/etude_etape1.pdf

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


def entete(path):
    """valeurs '# cle = nombre' de l'en-tete d'un fichier"""
    h = {}
    with open(path) as f:
        for ligne in f:
            if not ligne.startswith("#"):
                break
            s = ligne[1:].strip()
            if " = " in s:
                k, v = s.split(" = ", 1)
                try:
                    h[k.strip()] = float(v.split()[0])
                except ValueError:
                    pass
    return h


def charger(path):
    d = np.loadtxt(path, comments="#", ndmin=2)
    return d


def rho_moyen(rho, xs, lags):
    """rho(lag) moyenne sur les positions xs, ponderee par le nombre de paires"""
    out = []
    for L in lags:
        s = rho[(rho[:, 1] == L) & np.isin(rho[:, 0], xs)]
        s = s[np.isfinite(s[:, 3])]
        out.append(np.average(s[:, 3], weights=s[:, 2]) if len(s) else np.nan)
    return np.array(out)


def main():
    if len(sys.argv) != 2:
        print("usage : python3 etude_trace.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    od = cfg["output_dir"]
    zs = [int(z) for z in cfg.get("trace_Z", "").replace(" ", "").split(",") if z]
    pdf = PdfPages(os.path.join(od, "etude_etape1.pdf"))

    # --- page 1 : distribution globale du nombre de noeuds
    g = charger(os.path.join(od, "longueurs_global.txt"))
    delta = entete(os.path.join(od, "longueurs_global.txt")).get("delta", np.nan)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(g[:, 0], g[:, 1], width=0.9, color="C0")
    ax.set_xlabel("noeuds par profil")
    ax.set_ylabel("profils")
    ax.set_title("Nombre de noeuds par profil, tous Z (delta = %g cm)" % delta)
    pdf.savefig(fig)
    plt.close(fig)

    # --- page 2 : par Z
    z = charger(os.path.join(od, "longueurs_Z.txt"))
    fig, axs = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    Zc = z[:, 0]
    for ax, c0, nom in ((axs[0], 5, "noeuds par profil"), (axs[1], 8, "x_fin (cm/u)"), (axs[2], 11, "x_vertex (cm/u)")):
        ax.fill_between(Zc, z[:, c0], z[:, c0 + 2], color="C0", alpha=0.3, label="5 - 95 %")
        ax.plot(Zc, z[:, c0 + 1], "o-", color="C0", ms=3, label="mediane")
        ax.set_ylabel(nom)
        ax.grid(alpha=0.3)
    axs[0].legend()
    ax2 = axs[0].twinx()
    ax2.plot(Zc, z[:, 1], "s", color="C3", ms=3)
    ax2.set_ylabel("profils (carres rouges)", color="C3")
    axs[2].set_xlabel("Z")
    axs[0].set_title("Longueur et etendue en x = r/A des profils, par Z")
    pdf.savefig(fig)
    plt.close(fig)

    # --- page 3 : par tranche d'inclinaison
    t = charger(os.path.join(od, "longueurs_incl.txt"))
    xc = 0.5 * (t[:, 1] + t[:, 2])
    fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    axs[0].fill_between(xc, t[:, 6], t[:, 8], color="C0", alpha=0.3, label="5 - 95 %")
    axs[0].plot(xc, t[:, 7], "o-", color="C0", label="mediane")
    axs[0].set_ylabel("noeuds par profil")
    axs[0].legend()
    axs[1].plot(xc, t[:, 4], "o-", color="C1")
    axs[1].set_ylabel("p = pads par noeud (moyenne)")
    axs[1].set_xlabel("inclinaison (degres)")
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[0].set_title("Par tranche d'inclinaison (quantiles), tous Z")
    pdf.savefig(fig)
    plt.close(fig)

    # --- pages par Z demande
    resume = []
    for Z in zs:
        fm = os.path.join(od, "Z%d_moyenne.txt" % Z)
        fr = os.path.join(od, "Z%d_rho.txt" % Z)
        if not (os.path.exists(fm) and os.path.exists(fr)):
            print("Z = %d : fichiers absents (Z non analyse ?)" % Z)
            continue
        h = entete(fm)
        m = charger(fm)
        r = charger(fr)
        x, mu, nres, sres, rel = m[:, 0], m[:, 2], m[:, 3], m[:, 5], m[:, 6]
        mumax = np.nanmax(mu)
        # corps : mu >= 0.5 max ; chute : cote fin (x < position du max) avec 0.1 max <= mu < 0.5 max
        xmax_mu = x[np.nanargmax(mu)]
        corps = x[(mu >= 0.5 * mumax) & np.isfinite(sres)]
        chute = x[(mu >= 0.1 * mumax) & (mu < 0.5 * mumax) & (x < xmax_mu) & np.isfinite(sres)]
        lags = np.arange(1, int(np.max(r[:, 1])) + 1)
        rc = rho_moyen(r, corps, lags)
        rf = rho_moyen(r, chute, lags)
        resume.append((Z, h.get("A_moy", np.nan), h.get("delta", np.nan), lags, rc))

        fig, axs = plt.subplots(2, 2, figsize=(11, 8))
        ax = axs[0, 0]
        ax.plot(x, mu, color="C0", label="mu")
        ax.set_xlabel("x = r/A (cm/u), 0 = ancrage")
        ax.set_ylabel("mu (e-/cm)", color="C0")
        ax.axvspan(corps.min() if len(corps) else 0, corps.max() if len(corps) else 0, color="C2", alpha=0.1)
        ax.axvspan(chute.min() if len(chute) else 0, chute.max() if len(chute) else 0, color="C3", alpha=0.1)
        ax2 = ax.twinx()
        ax2.plot(x, sres, color="C1")
        ax2.set_ylabel("sigma du residu (e-/cm)", color="C1")
        ax.set_title("Z = %d : moyenne et sigma (vert : corps, rouge : chute)" % Z)
        ax = axs[0, 1]
        ax.plot(x, rel, "o-", ms=2)
        ax.set_xlabel("x = r/A (cm/u)")
        ax.set_ylabel("sigma / mu")
        ax.set_ylim(0, min(1.0, 3 * np.nanmedian(rel[np.isin(x, corps)])) if len(corps) else None)
        ax.grid(alpha=0.3)
        ax = axs[1, 0]
        for L in (1, 2, 3, 5, 8, 12):
            s = r[r[:, 1] == L]
            if len(s):
                ax.plot(s[:, 0], s[:, 3], "-", label="ecart %d" % L)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("x du noeud cote fin (cm/u)")
        ax.set_ylabel("rho")
        ax.legend(fontsize=8)
        ax.set_title("correlation selon la position")
        ax.grid(alpha=0.3)
        ax = axs[1, 1]
        ax.plot(lags, rc, "o-", color="C2", label="corps")
        ax.plot(lags, rf, "s-", color="C3", label="chute")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("ecart (noeuds)")
        ax.set_ylabel("rho")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_title("rho(ecart), N = %d, A_moy = %.1f" % (h.get("N", 0), h.get("A_moy", 0)))
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- derniere page : rho(ecart) dans le corps, Z superposes, en noeuds et en r/A
    if resume:
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        for Z, A, dl, lags, rc in resume:
            axs[0].plot(lags, rc, "o-", ms=3, label="Z = %d (A = %.0f)" % (Z, A))
            axs[1].plot(lags * dl / A, rc, "o-", ms=3, label="Z = %d" % Z)
        axs[0].set_xlabel("ecart (noeuds)")
        axs[1].set_xlabel("ecart en r/A (cm/u) = noeuds x delta / A_moy")
        for ax in axs:
            ax.set_ylabel("rho (corps)")
            ax.axhline(0, color="k", lw=0.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axs[0].set_title("Superposition en noeuds (en l)")
        axs[1].set_title("Superposition en r/A")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    pdf.close()
    print("graphes : %s" % os.path.join(od, "etude_etape1.pdf"))


if __name__ == "__main__":
    main()
