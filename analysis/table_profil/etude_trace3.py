#!/usr/bin/env python3
# etude_trace3.py : graphes des etapes 3 et 4 de etude_residu (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_trace3.py etude_residu.cfg
#
# lit output_dir et etape dans le .cfg ; etape = 3 : fichiers de output_dir/etape3, ecrit etude_etape3.pdf dans ce
# dossier ; etape = 4 : fichiers de output_dir/etape4, ecrit etude_etape4.pdf, avec en plus les decalages et, si
# output_dir/etape3 existe, la comparaison sans / avec decalage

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


def charger(path):
    return np.loadtxt(path, comments="#", ndmin=2)


def entete_valeur(path, cle):
    with open(path) as f:
        for ligne in f:
            if ligne.startswith("# " + cle + " = "):
                return float(ligne.split("=", 1)[1].split()[0])
    return np.nan


def main():
    if len(sys.argv) != 2:
        print("usage : python3 etude_trace3.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    etape = int(cfg.get("etape", "3"))
    d = os.path.join(cfg["output_dir"], "etape4" if etape == 4 else "etape3")
    d3 = os.path.join(cfg["output_dir"], "etape3")
    ce = charger(os.path.join(d, "cellules.txt"))
    md = charger(os.path.join(d, "modele.txt"))
    sp = charger(os.path.join(d, "spectre.txt"))
    mo = charger(os.path.join(d, "moments.txt"))
    co = charger(os.path.join(d, "coef.txt"))
    tranches = sorted(set(ce[:, 0].astype(int)))
    bornes = {int(r[0]): (r[1], r[2]) for r in ce}
    nom = lambda t: "incl %.0f-%.0f" % bornes[t]
    # longueur la plus peuplee (analysee) par tranche
    best = {}
    for t in tranches:
        s = ce[(ce[:, 0] == t) & (ce[:, 5] == 1)]
        if len(s):
            best[t] = int(s[np.argmax(s[:, 4]), 3])
    pdf = PdfPages(os.path.join(d, "etude_etape4.pdf" if etape == 4 else "etude_etape3.pdf"))

    # --- etape 4 : decalages et comparaison avec l'etape 3
    if etape == 4 and os.path.exists(os.path.join(d, "decalage.txt")):
        dc = charger(os.path.join(d, "decalage.txt"))
        hs = charger(os.path.join(d, "decalage_hist.txt"))
        fig, axs = plt.subplots(2, 2, figsize=(12, 9))
        ax = axs[0, 0]
        ax.step(hs[:, 0], hs[:, 1], where="mid")
        ax.set_yscale("log")
        ax.set_xlabel("decalage s (mm le long de la trace ; > 0 : fin plus proche du vertex)")
        ax.set_ylabel("profils")
        t0 = dc[dc[:, 0] == 0][0]
        ax.set_title("tous Z : mediane %.2f mm, sigma robuste %.2f mm, ecart-type %.2f mm" % (t0[3], t0[4], t0[6]))
        ax = axs[0, 1]
        z = dc[dc[:, 0] == 1]
        ax.plot(z[:, 1], z[:, 4], "o-", ms=3, label="sigma robuste")
        ax.plot(z[:, 1], z[:, 6], "s-", ms=3, label="ecart-type")
        ax.plot(z[:, 1], z[:, 3], "^-", ms=3, label="mediane")
        ax.set_xlabel("Z")
        ax.set_ylabel("s (mm)")
        ax.set_title("decalage selon Z")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax = axs[1, 0]
        t = dc[dc[:, 0] == 2]
        xc = [0.5 * (bornes[int(k)][0] + bornes[int(k)][1]) for k in t[:, 1]]
        ax.plot(xc, t[:, 4], "o-", label="sigma robuste")
        ax.plot(xc, t[:, 6], "s-", label="ecart-type")
        ax.set_xlabel("inclinaison (degres, centre de tranche)")
        ax.set_ylabel("s (mm)")
        ax.set_title("decalage selon l'inclinaison")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax = axs[1, 1]
        ax.plot(z[:, 1], z[:, 9], "o-", ms=3, label="corr(s, KE/A)")
        ax.plot(z[:, 1], z[:, 10], "s-", ms=3, label="corr(s, c)")
        ax.plot(z[:, 1], z[:, 8] * 10, "^-", ms=3, label="ecart-type de c x 10")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("Z")
        ax.set_title("correlations du decalage")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        if os.path.exists(os.path.join(d3, "modele.txt")):
            md3 = charger(os.path.join(d3, "modele.txt"))
            mo3 = charger(os.path.join(d3, "moments.txt"))
            fig, axs = plt.subplots(1, 3, figsize=(16, 5))
            for i, t in enumerate(tranches):
                a3 = md3[md3[:, 0] == t]
                a4 = md[md[:, 0] == t]
                axs[0].plot(a3[:, 1], a3[:, 5], "--", color="C%d" % i, label="%s, sans decalage" % nom(t))
                axs[0].plot(a4[:, 1], a4[:, 5], "o-", ms=3, color="C%d" % i, label="avec decalage")
                if t in best:
                    for ax, col, tt in ((axs[1], 6, "asymetrie"), (axs[2], 7, "aplatissement en exces")):
                        s3 = mo3[(mo3[:, 0] == t) & (mo3[:, 1] == best[t])]
                        s4 = mo[(mo[:, 0] == t) & (mo[:, 1] == best[t])]
                        ax.plot(best[t] - 1 - s3[:, 3], s3[:, col], "--", color="C%d" % i, label="%s sans" % nom(t))
                        ax.plot(best[t] - 1 - s4[:, 3], s4[:, col], "o-", ms=2, color="C%d" % i, label="avec")
                        ax.set_title(tt + " par noeud (n = %d)" % best[t])
            axs[0].axhline(1, color="k", lw=0.5)
            axs[0].set_xlabel("nombre de noeuds n")
            axs[0].set_ylabel("rms(C - M) / bruit statistique")
            axs[0].set_title("Modele simple : sans / avec decalage")
            for ax in axs[1:]:
                ax.set_xlabel("position depuis la fin (noeuds)")
                ax.set_xlim(-0.5, 12)
                ax.set_yscale("symlog", linthresh=1)
            for ax in axs:
                ax.grid(alpha=0.3)
                ax.legend(fontsize=6)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    # --- page 1 : garde-fou
    fg = os.path.join(d, "gardefou_chi2.txt")
    if os.path.exists(fg):
        g = charger(fg)
        seuil = entete_valeur(fg, "seuil_chi2")
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        axs[0].step(g[:, 0], np.maximum(g[:, 1], 0.5), where="mid")
        axs[0].set_yscale("log")
        axs[0].axvline(np.log10(seuil), color="r", label="seuil chi2 = %.3g" % seuil)
        axs[0].set_xlabel("log10(chi2), chi2 = moyenne de e^2 sur le profil")
        axs[0].set_ylabel("profils")
        axs[0].legend()
        axs[0].set_title("Garde-fou")
        fa = os.path.join(d, "aberrants.txt")
        ab = charger(fa) if os.path.getsize(fa) > 0 else np.zeros((0, 13))
        if ab.shape[0] > 0 and ab.shape[1] >= 6:
            axs[1].hist(ab[:, 5], bins=np.arange(0, 91, 5), color="C3")
            axs[1].set_xlabel("inclinaison des profils ecartes (degres)")
            axs[1].set_ylabel("profils ecartes")
            axs[1].set_title("%d profils ecartes" % ab.shape[0])
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- page 2 : modele simple, ecart / bruit selon n
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for t in tranches:
        s = md[md[:, 0] == t]
        if not len(s):
            continue
        axs[0].plot(s[:, 1], s[:, 5], "o-", ms=3, label=nom(t))
        axs[1].plot(s[:, 1], s[:, 9], "o-", ms=3, label=nom(t))
    axs[0].axhline(1, color="k", lw=0.5)
    axs[0].set_xlabel("nombre de noeuds n")
    axs[0].set_ylabel("rms(C - M) / bruit statistique")
    axs[0].set_title("Modele simple contre correlation mesuree")
    axs[1].axhline(0, color="k", lw=0.5)
    axs[1].set_xlabel("nombre de noeuds n")
    axs[1].set_ylabel("plus petite valeur propre de M")
    axs[1].set_title("M definie positive si > 0")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # --- page : contrainte de charge et rapport sur le corps
    if md.shape[1] >= 12:
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        for t in tranches:
            s = md[md[:, 0] == t]
            if not len(s):
                continue
            axs[0].plot(s[:, 1], s[:, 11], "o-", ms=3, label=nom(t))
            axs[1].plot(s[:, 1], s[:, 10], "o-", ms=3, label=nom(t))
        axs[0].set_ylabel("a' C a / a' a  (0 : contrainte exacte)")
        axs[0].set_title("Contrainte de charge dans les donnees")
        axs[0].set_ylim(bottom=0)
        axs[1].axhline(1, color="k", lw=0.5)
        axs[1].set_ylabel("rms(C - M) / bruit, corps (derniers noeuds exclus)")
        axs[1].set_title("Modele simple sur le corps")
        for ax in axs:
            ax.set_xlabel("nombre de noeuds n")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- page : forme de sigma le long de la trace, par Z
    fsf = os.path.join(d, "sigma_forme.txt")
    if os.path.exists(fsf):
        sf = charger(fsf)
        zs = [int(float(z)) for z in cfg.get("trace_Z", "").replace(" ", "").split(",") if z]
        if not zs:
            zs = sorted(set(sf[:, 0].astype(int)))[::5]
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        for zone, ax, titre in ((1, axs[0], "depuis la fin"), (2, axs[1], "depuis le vertex")):
            for Z in zs:
                q = sf[(sf[:, 0] == Z) & (sf[:, 1] == zone)]
                if len(q):
                    ax.plot(q[:, 2], q[:, 6], "o-", ms=3, label="Z = %d" % Z)
            ax.axhline(1, color="k", lw=0.5)
            ax.set_xlabel("position %s (noeuds)" % titre)
            ax.set_ylabel("sigma / sigma du corps")
            ax.set_title("Forme de sigma, %s" % titre)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- page : derniers noeuds
    ffn = os.path.join(d, "fin_noeuds.txt")
    if os.path.exists(ffn):
        fn = charger(ffn)
        fig, axs = plt.subplots(1, 3, figsize=(16, 5))
        for t in [-1] + tranches:
            q = fn[fn[:, 0] == t]
            if not len(q):
                continue
            lab = "toutes" if t == -1 else nom(t)
            st = "k--" if t == -1 else "o-"
            axs[0].plot(q[:, 1], q[:, 3], st, ms=3, label=lab)
            axs[1].plot(q[:, 1], q[:, 7] / q[:, 5], st, ms=3, label=lab + " (mediane)")
        q = fn[fn[:, 0] == -1]
        axs[1].fill_between(q[:, 1], q[:, 6] / q[:, 5], q[:, 9] / q[:, 5], color="0.8", label="toutes : 10 - 99 %")
        axs[0].set_ylabel("fraction de noeuds nuls (q <= 0)")
        axs[0].set_title("Derniers noeuds : valeurs nulles")
        axs[1].set_ylabel("q / mu moyen au noeud")
        axs[1].set_title("Derniers noeuds : valeurs")
        noms = ["dL", "tail_ratio", "tail_sigma", "incl", "KE/A", "q voisin"]
        for j, nn in enumerate(noms):
            axs[2].plot(q[:, 1], q[:, 10 + j], "o-", ms=3, label=nn)
        axs[2].axhline(0, color="k", lw=0.5)
        axs[2].set_ylabel("correlation avec q")
        axs[2].set_title("Liens des derniers noeuds (toutes tranches)")
        for ax in axs:
            ax.set_xlabel("position depuis la fin (noeuds, 0 = dernier)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- pages : C, M, C - M pour la longueur la plus peuplee de chaque tranche
    for t in tranches:
        if t not in best:
            continue
        n = best[t]
        C = np.loadtxt(os.path.join(d, "correl_t%d_n%d.txt" % (t, n)))
        Mm = np.loadtxt(os.path.join(d, "modele_t%d_n%d.txt" % (t, n)))
        fig, axs = plt.subplots(1, 3, figsize=(16, 5))
        for ax, A, titre, v in ((axs[0], C, "C mesuree", 1.0), (axs[1], Mm, "M modele", 1.0),
                                (axs[2], C - Mm, "C - M", 0.15)):
            im = ax.imshow(A, cmap="RdBu_r", vmin=-v, vmax=v, origin="upper")
            ax.set_title("%s, %s, n = %d" % (titre, nom(t), n))
            ax.set_xlabel("noeud (0 = vertex)")
            ax.set_ylabel("noeud (0 = vertex)")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- page : spectres (longueur la plus peuplee de chaque tranche), mesure et modele
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for i, t in enumerate(tranches):
        if t not in best:
            continue
        s = sp[(sp[:, 0] == t) & (sp[:, 1] == best[t])]
        axs[0].plot(s[:, 3], s[:, 4], "o-", ms=3, color="C%d" % i, label="%s, n = %d, mesure" % (nom(t), best[t]))
        axs[0].plot(s[:, 3], s[:, 5], "--", color="C%d" % i, label="modele")
        axs[1].plot(s[:12, 3], s[:12, 4], "o-", ms=3, color="C%d" % i, label="%s, mesure" % nom(t))
        axs[1].plot(s[:12, 3], s[:12, 5], "--", color="C%d" % i, label="modele")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("rang k")
    axs[0].set_ylabel("valeur propre")
    axs[0].set_title("Spectre complet")
    axs[1].set_xlabel("rang k")
    axs[1].set_ylabel("valeur propre")
    axs[1].set_title("12 premiers modes")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # --- page : vecteurs propres (longueur la plus peuplee de chaque tranche)
    nt = len(best)
    if nt:
        fig, axs = plt.subplots(1, nt, figsize=(5 * nt, 4.5), squeeze=False)
        for ax, t in zip(axs[0], [t for t in tranches if t in best]):
            v = np.loadtxt(os.path.join(d, "vecteurs_t%d_n%d.txt" % (t, best[t])), comments="#", ndmin=2)
            for k in range(1, min(5, v.shape[1])):
                ax.plot(v[:, 0], v[:, k] + 0.0 * k, "-", label="mode %d" % k)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xlabel("noeud (0 = vertex)")
            ax.set_title("%s, n = %d" % (nom(t), best[t]))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- page : moments par noeud
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    for i, t in enumerate(tranches):
        if t not in best:
            continue
        s = mo[(mo[:, 0] == t) & (mo[:, 1] == best[t])]
        kf = best[t] - 1 - s[:, 3]
        lab = "%s, n = %d" % (nom(t), best[t])
        axs[0, 0].plot(kf, s[:, 4], "o-", ms=2, label=lab)
        axs[0, 1].plot(kf, s[:, 5], "o-", ms=2, label=lab)
        axs[1, 0].plot(kf, s[:, 6], "o-", ms=2, label=lab)
        axs[1, 1].plot(kf, s[:, 7], "o-", ms=2, label=lab)
    for ax, titre in ((axs[0, 0], "moyenne de e"), (axs[0, 1], "ecart-type de e"), (axs[1, 0], "asymetrie"),
                      (axs[1, 1], "aplatissement en exces")):
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("position depuis la fin (noeuds)")
        ax.set_title(titre)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # --- page : coefficients des modes
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    for i, t in enumerate(tranches):
        if t not in best:
            continue
        s = co[(co[:, 0] == t) & (co[:, 1] == best[t])]
        lab = "%s, n = %d" % (nom(t), best[t])
        axs[0].plot(s[:, 3], s[:, 7], "o-", ms=3, label=lab)
        axs[1].plot(s[:, 3], s[:, 8], "o-", ms=3, label=lab)
        axs[2].plot(s[:, 3], s[:, 9], "o-", ms=3, label=lab + " (avec mode 1)")
        axs[2].plot(s[:, 3], s[:, 10], "s--", ms=3, color=axs[2].lines[-1].get_color(), label="(avec mode 2)")
    for ax, titre in ((axs[0], "asymetrie des coefficients"), (axs[1], "aplatissement en exces des coefficients"),
                      (axs[2], "correlation des carres avec les modes 1 et 2")):
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("mode k")
        ax.set_title(titre)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    pdf.close()
    print("graphes : %s" % os.path.join(d, "etude_etape4.pdf" if etape == 4 else "etude_etape3.pdf"))


if __name__ == "__main__":
    main()
