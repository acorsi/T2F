#!/usr/bin/env python3
# etude_trace2.py : graphes de l'etape 2 de etude_residu (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_trace2.py etude_residu.cfg
#
# lit output_dir, ancrages, eps_liste (ou eps_ref) et trace_Z dans le .cfg ; pour chaque analyse (dossiers
# output_dir/fin_eps_<eps> et output_dir/total) ecrit etude_etape2.pdf dans son dossier ; si plusieurs analyses :
# output_dir/etude_etape2_ancrages.pdf (comparaison)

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


def nombres(s):
    return [float(v) for v in s.replace(" ", "").split(",") if v]


def charger(path):
    return np.loadtxt(path, comments="#", ndmin=2)


def courbe(d, cond, col_x, col_y):
    s = d[cond]
    o = np.argsort(s[:, col_x])
    return s[o, col_x], s[o, col_y]


def page_interieur_incl(pdf, ri, tr):
    """tous Z, rho(lag) par tranche d'inclinaison : en noeuds et en pads (lag x p)"""
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for j in range(tr.shape[0]):
        L, r = courbe(ri, (ri[:, 0] == 0) & (ri[:, 1] == j), 2, 4)
        lab = "incl %.0f-%.0f (p = %.3f)" % (tr[j, 1], tr[j, 2], tr[j, 4])
        axs[0].plot(L, r, "o-", ms=3, label=lab)
        axs[1].plot(L * tr[j, 4], r, "o-", ms=3, label=lab)
    axs[0].set_xlabel("ecart (noeuds)")
    axs[1].set_xlabel("ecart en pads = noeuds x p")
    for ax in axs:
        ax.set_ylabel("rho (interieur)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axs[0].set_title("Tous Z, par inclinaison : en noeuds")
    axs[1].set_title("Tous Z, par inclinaison : en pads")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_interieur_Z(pdf, ri, tr, zs):
    """rho(lag) interieur par Z : toutes inclinaisons, puis tranche du milieu ; bande = |pair - impair|"""
    jm = tr.shape[0] // 2
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, isel, titre in ((axs[0], -1, "toutes inclinaisons"),
                            (axs[1], jm, "inclinaison %.0f-%.0f" % (tr[jm, 1], tr[jm, 2]))):
        for Z in zs:
            s = ri[(ri[:, 0] == Z) & (ri[:, 1] == isel)]
            if not len(s):
                continue
            s = s[np.argsort(s[:, 2])]
            l = ax.plot(s[:, 2], s[:, 4], "o-", ms=3, label="Z = %d" % Z)[0]
            dif = np.abs(s[:, 5] - s[:, 6])
            ax.fill_between(s[:, 2], s[:, 4] - dif, s[:, 4] + dif, color=l.get_color(), alpha=0.15)
        ax.set_xlabel("ecart (noeuds)")
        ax.set_ylabel("rho (interieur)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("Par Z, %s (bande : |pair - impair|)" % titre)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_longueur(pdf, rl, zs):
    """rho(lag) interieur a longueur egale : nombres de noeuds partages par au moins deux Z de trace_Z"""
    s1 = rl[rl[:, 2] == 1]
    cand = []
    for n in np.unique(s1[:, 1]):
        zz = [Z for Z in zs if np.any((s1[:, 0] == Z) & (s1[:, 1] == n) & (s1[:, 3] >= 300))]
        if len(zz) >= 2:
            cand.append((len(zz), n, zz))
    cand.sort(key=lambda c: (-c[0], c[1]))
    cand = cand[:3]
    if not cand:
        return
    fig, axs = plt.subplots(1, len(cand), figsize=(6 * len(cand), 5), squeeze=False)
    for ax, (k, n, zz) in zip(axs[0], cand):
        for Z in zz:
            L, r = courbe(rl, (rl[:, 0] == Z) & (rl[:, 1] == n), 2, 4)
            ax.plot(L, r, "o-", ms=3, label="Z = %d" % Z)
        ax.set_title("Longueur egale : %d noeuds" % n)
        ax.set_xlabel("ecart (noeuds)")
        ax.set_ylabel("rho (interieur)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_bords(pdf, rf, rv, tr, zs):
    """rho selon la position comptee depuis la fin et depuis le vertex"""
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for row, (d, nom) in enumerate(((rf, "fin"), (rv, "vertex"))):
        for col, L in enumerate((1, 3)):
            ax = axs[row, col]
            for Z in zs:
                k, r = courbe(d, (d[:, 0] == Z) & (d[:, 1] == -1) & (d[:, 3] == L), 2, 5)
                ax.plot(k, r, "o-", ms=3, label="Z = %d" % Z)
            k, r = courbe(d, (d[:, 0] == 0) & (d[:, 1] == -1) & (d[:, 3] == L), 2, 5)
            ax.plot(k, r, "k--", lw=1.5, label="tous Z")
            ax.set_xlabel("position depuis %s (noeuds)" % ("la fin" if nom == "fin" else "le vertex"))
            ax.set_ylabel("rho, ecart %d" % L)
            ax.axhline(0, color="k", lw=0.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            ax.set_title("ecart %d, depuis %s, par Z" % (L, "la fin" if nom == "fin" else "le vertex"))
        ax = axs[row, 2]
        for j in range(tr.shape[0]):
            k, r = courbe(d, (d[:, 0] == 0) & (d[:, 1] == j) & (d[:, 3] == 1), 2, 5)
            ax.plot(k, r, "o-", ms=3, label="incl %.0f-%.0f" % (tr[j, 1], tr[j, 2]))
        ax.set_xlabel("position depuis %s (noeuds)" % ("la fin" if nom == "fin" else "le vertex"))
        ax.set_ylabel("rho, ecart 1")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title("ecart 1, depuis %s, tous Z, par inclinaison" % ("la fin" if nom == "fin" else "le vertex"))
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_psi(pdf, rp, tr):
    jm = tr.shape[0] // 2
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, isel, titre in ((axs[0], -1, "toutes inclinaisons"),
                            (axs[1], jm, "inclinaison %.0f-%.0f" % (tr[jm, 1], tr[jm, 2]))):
        for ip in np.unique(rp[:, 1]).astype(int):
            s = rp[(rp[:, 0] == isel) & (rp[:, 1] == ip)]
            if not len(s):
                continue
            s = s[np.argsort(s[:, 4])]
            ax.plot(s[:, 4], s[:, 6], "o-", ms=3, label="psi %.0f-%.0f" % (s[0, 2], s[0, 3]))
        ax.set_xlabel("ecart (noeuds)")
        ax.set_ylabel("rho (interieur)")
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("Tous Z, par psi, %s" % titre)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_sigma(pdf, sm, tr, zs):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    ax = axs[0]
    for Z in zs:
        s = sm[(sm[:, 0] == Z) & (sm[:, 1] == -1)]
        ax.plot(s[:, 4], s[:, 5], ".", ms=4, label="Z = %d" % Z)
    ax.set_xlabel("mu (e-/cm)")
    ax.set_ylabel("sigma du residu (e-/cm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("sigma en fonction de mu (toutes inclinaisons)")
    ax = axs[1]
    Z = zs[len(zs) // 2] if zs else int(sm[0, 0])
    for j in range(tr.shape[0]):
        s = sm[(sm[:, 0] == Z) & (sm[:, 1] == j)]
        ax.plot(s[:, 2], s[:, 5], "-", label="incl %.0f-%.0f" % (tr[j, 1], tr[j, 2]))
    ax.set_xlabel("x = r/A (cm/u)")
    ax.set_ylabel("sigma du residu (e-/cm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("Z = %d : sigma selon x, par inclinaison" % Z)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_sigma_corps(pdf, sc, tr):
    """sigma du corps (noeuds interieurs) : sigma/Z selon Z, par tranche d'inclinaison"""
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    s = sc[sc[:, 1] == -1]
    axs[0].plot(s[:, 0], s[:, 3], "o-", ms=3, color="k", label="toutes inclinaisons")
    axs[0].set_ylabel("sigma du corps (e-/cm)")
    axs[0].set_xlabel("Z")
    axs[0].set_title("sigma du corps selon Z")
    for j in range(tr.shape[0]):
        s = sc[sc[:, 1] == j]
        axs[1].plot(s[:, 0], s[:, 5], "o-", ms=3, label="incl %.0f-%.0f" % (tr[j, 1], tr[j, 2]))
    s = sc[sc[:, 1] == -1]
    axs[1].plot(s[:, 0], s[:, 5], "k--", lw=2, label="toutes")
    axs[1].set_ylabel("sigma / Z (e-/cm)")
    axs[1].set_xlabel("Z")
    axs[1].set_title("sigma / Z, par inclinaison")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_atypique(pdf, la, rd, tr):
    """profils selon dn = n - mediane du Z : inclinaison, rallonge, et rho"""
    s = la[la[:, 0] == 0]
    s = s[np.argsort(s[:, 1])]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    ax = axs[0, 0]
    ax.bar(s[:, 1], s[:, 2], color="C0")
    ax.set_xlabel("dn = n - mediane du Z (bornes : +- 6)")
    ax.set_ylabel("profils")
    ax.set_title("Effectifs (tous Z)")
    ax = axs[0, 1]
    tot = s[:, 8:].sum(axis=1)
    bas = np.zeros(len(s))
    for j in range(tr.shape[0]):
        fr = s[:, 8 + j] / np.where(tot > 0, tot, 1)
        ax.bar(s[:, 1], fr, bottom=bas, label="incl %.0f-%.0f" % (tr[j, 1], tr[j, 2]))
        bas += fr
    ax.set_xlabel("dn")
    ax.set_ylabel("fraction")
    ax.set_title("Composition en inclinaison")
    ax.legend(fontsize=7)
    ax = axs[1, 0]
    ax.plot(s[:, 1], s[:, 4], "o-", label="dL moyen (cm)")
    ax.plot(s[:, 1], s[:, 5], "s-", label="tail_ratio moyen")
    ax.plot(s[:, 1], s[:, 6], "^-", label="tail_sigma moyen")
    ax.set_xlabel("dn")
    ax.set_title("Rallonge et queue de la reco")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax = axs[1, 1]
    for dn in (-4, -2, 0, 2, 4, 6):
        L, r = courbe(rd, rd[:, 0] == dn, 1, 3)
        if len(L):
            ax.plot(L, r, "o-", ms=3, label="dn = %d" % dn)
    ax.set_xlabel("ecart (noeuds)")
    ax.set_ylabel("rho (interieur)")
    ax.axhline(0, color="k", lw=0.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("rho selon dn (tous Z)")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    if len(sys.argv) != 2:
        print("usage : python3 etude_trace2.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    od = cfg["output_dir"]
    zs = [int(z) for z in nombres(cfg.get("trace_Z", ""))]
    eps = nombres(cfg.get("eps_liste", "")) or [float(cfg.get("eps_ref", "0.2"))]
    ancrages = [a.strip() for a in cfg.get("ancrages", "fin").split(",") if a.strip()]
    dossiers = []
    for a in ancrages:
        if a == "total":
            dossiers.append(("total", "ancrage total"))
        else:
            for e in eps:
                dossiers.append(("fin_eps_%g" % e, "fin, eps_ref = %g" % e))
    par_eps = []
    for nom, lab in dossiers:
        d = os.path.join(od, nom)
        if not os.path.isdir(d):
            print("%s absent" % d)
            continue
        tr = charger(os.path.join(d, "tranches.txt"))
        ri = charger(os.path.join(d, "rho_interieur.txt"))
        rp = charger(os.path.join(d, "rho_psi.txt"))
        rf = charger(os.path.join(d, "rho_fin.txt"))
        rv = charger(os.path.join(d, "rho_vertex.txt"))
        rl = charger(os.path.join(d, "rho_longueur.txt"))
        sm = charger(os.path.join(d, "sigma_mu.txt"))
        sc = charger(os.path.join(d, "sigma_corps.txt"))
        la = charger(os.path.join(d, "longueur_atypique.txt"))
        rd = charger(os.path.join(d, "rho_dn.txt"))
        pdf = PdfPages(os.path.join(d, "etude_etape2.pdf"))
        page_interieur_incl(pdf, ri, tr)
        page_interieur_Z(pdf, ri, tr, zs)
        page_longueur(pdf, rl, zs)
        page_bords(pdf, rf, rv, tr, zs)
        page_psi(pdf, rp, tr)
        page_sigma(pdf, sm, tr, zs)
        page_sigma_corps(pdf, sc, tr)
        page_atypique(pdf, la, rd, tr)
        pdf.close()
        print("graphes : %s" % os.path.join(d, "etude_etape2.pdf"))
        par_eps.append((lab, ri, rf))

    # comparaison des ancrages : rho(lag) interieur (toutes inclinaisons) par Z, et rho(k_fin) ecarts 1 et 3
    if len(par_eps) > 1:
        zz = [0] + zs
        nc = min(3, len(zz))
        nr = (len(zz) + nc - 1) // nc
        pdf = PdfPages(os.path.join(od, "etude_etape2_ancrages.pdf"))
        fig, axs = plt.subplots(nr, nc, figsize=(5 * nc, 4 * nr), squeeze=False)
        for k, Z in enumerate(zz):
            ax = axs[k // nc, k % nc]
            for lab, ri, rf in par_eps:
                L, r = courbe(ri, (ri[:, 0] == Z) & (ri[:, 1] == -1), 2, 4)
                ax.plot(L, r, "o-", ms=3, label=lab)
            ax.set_title("interieur, " + ("tous Z" if Z == 0 else "Z = %d" % Z))
            ax.set_xlabel("ecart (noeuds)")
            ax.set_ylabel("rho (interieur)")
            ax.axhline(0, color="k", lw=0.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        for k in range(len(zz), nr * nc):
            axs[k // nc, k % nc].axis("off")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(nr, nc, figsize=(5 * nc, 4 * nr), squeeze=False)
        for k, Z in enumerate(zz):
            ax = axs[k // nc, k % nc]
            for i, (lab, ri, rf) in enumerate(par_eps):
                for L, st in ((1, "-"), (3, "--")):
                    kk, r = courbe(rf, (rf[:, 0] == Z) & (rf[:, 1] == -1) & (rf[:, 3] == L), 2, 5)
                    ax.plot(kk, r, st, color="C%d" % i, label="%s, ecart %d" % (lab, L))
            ax.set_title("depuis la fin, " + ("tous Z" if Z == 0 else "Z = %d" % Z))
            ax.set_xlabel("position depuis la fin (noeuds)")
            ax.set_ylabel("rho")
            ax.axhline(0, color="k", lw=0.5)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6)
        for k in range(len(zz), nr * nc):
            axs[k // nc, k % nc].axis("off")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        pdf.close()
        print("graphes : %s" % os.path.join(od, "etude_etape2_ancrages.pdf"))


if __name__ == "__main__":
    main()
