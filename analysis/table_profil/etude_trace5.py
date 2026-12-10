#!/usr/bin/env python3
# etude_trace5.py : graphes de l'etape 5 (test de recombinaison) de etude_residu (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_trace5.py etude_residu.cfg
#
# lit output_dir, n_fin_exclus, exclure_rallonges dans le .cfg et les dossiers output_dir/etape5[_sans_rallonges]/{reel_pair, genere_*, reel_impair} ;
# ecrit etude_etape5.pdf, comparaison.txt et fin_resume.txt dans ce dossier
#   (fin_resume.txt : longueur n, dernier noeud / maximum, profils generes raccourcis par la troncature)
#
# comparaison des matrices de correlation C (cellule tranche x longueur) : pour chaque paire de noeuds i < j,
#   ecart normalise = (C_x - C_pair) / racine((1 - C_pair^2)^2 / N_pair + (1 - C_x^2)^2 / N_x)
#   x = genere_<variante> (le test, une variante de poids par dossier) ou reel_impair (reference : deux echantillons reels independants,
#   rms attendu ~ 1)
#   pour genere_<variante>, le denominateur contient en plus (1 - C_impair^2)^2 / N_impair : les profils generes sont
#   faits avec les residus des evenements impairs et heritent de leur bruit d'echantillonnage. Avec ce terme, un
#   generateur parfait donne ~ 1 ; genere_copie (residu entier d'un donneur) sert de controle.
#   corps : deux noeuds a au moins n_fin_exclus noeuds de la fin ; fin : au moins un des deux noeuds plus pres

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


def main():
    if len(sys.argv) != 2:
        print("usage : python3 etude_trace5.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    nfe = int(cfg.get("n_fin_exclus", "3"))
    sans_ral = int(cfg.get("exclure_rallonges", "0").split()[0]) == 1
    base = os.path.join(cfg["output_dir"], "etape5_sans_rallonges" if sans_ral else "etape5")
    gens = sorted(d for d in os.listdir(base) if d.startswith("genere_") and os.path.isdir(os.path.join(base, d))
                  and os.path.exists(os.path.join(base, d, "cellules.txt")))
    if not gens:
        sys.exit("aucun dossier genere_* dans " + base)
    noms = ["reel_pair"] + gens + ["reel_impair"]
    comp = gens + ["reel_impair"]
    D = {k: os.path.join(base, k) for k in noms}
    cel = {k: charger(os.path.join(D[k], "cellules.txt")) for k in noms}
    Nc = {k: {(int(r[0]), int(r[3])): r[4] for r in cel[k] if r[5] == 1} for k in noms}
    bornes = {int(r[0]): (r[1], r[2]) for r in cel["reel_pair"]}
    nom = lambda t: "incl %.0f-%.0f" % bornes[t]
    cles = set(Nc["reel_pair"])
    for k in comp:
        cles &= set(Nc[k])
    cles = sorted(cles)
    tranches = sorted(set(t for t, n in cles))

    # --- ecarts normalises par cellule
    res = {}
    for (t, n) in cles:
        C = {k: np.loadtxt(os.path.join(D[k], "correl_t%d_n%d.txt" % (t, n))) for k in noms}
        Np = Nc["reel_pair"][(t, n)]
        out = {}
        Ni = Nc["reel_impair"][(t, n)]
        v_imp = (1 - C["reel_impair"] ** 2) ** 2 / Ni
        for k in comp:
            Nx = Nc[k][(t, n)]
            S2 = (1 - C["reel_pair"] ** 2) ** 2 / Np + (1 - C[k] ** 2) ** 2 / Nx
            if k != "reel_impair":
                S2 = S2 + v_imp
            S = np.sqrt(S2)
            Zm = (C[k] - C["reel_pair"]) / S
            iu = np.triu_indices(n, 1)
            kf_j = n - 1 - iu[1]
            corps = kf_j >= nfe
            out[k] = (np.sqrt(np.mean(Zm[iu][corps] ** 2)) if corps.any() else np.nan,
                      np.sqrt(np.mean(Zm[iu][~corps] ** 2)) if (~corps).any() else np.nan, Zm)
        res[(t, n)] = (Np, out)
    with open(os.path.join(base, "comparaison.txt"), "w") as f:
        f.write("# etape 5 : rms des ecarts normalises de C par rapport a reel_pair (reference reel_impair ~ 1 attendu ;\n"
                "# genere : bruit des donneurs impairs inclus dans la normalisation, generateur parfait ~ 1, cf. genere_copie)\n")
        f.write("# colonnes : tranche  n  N_pair  puis, pour " + ", ".join(comp) + " : corps  fin\n")
        for (t, n) in cles:
            Np, o = res[(t, n)]
            f.write("%d %d %d" % (t, n, Np) + "".join(" %.3f %.3f" % (o[k][0], o[k][1]) for k in comp) + "\n")

    pdf = PdfPages(os.path.join(base, "etude_etape5.pdf"))
    # --- page 1 : rms des ecarts normalises selon n
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    styles = ["o-", "s-", "^-", "v-", "d-"]
    for i, t in enumerate(tranches):
        ns = [n for (tt, n) in cles if tt == t]
        for ax, j in ((axs[0], 0), (axs[1], 1)):
            for ig, k in enumerate(gens):
                g = [res[(t, n)][1][k][j] for n in ns]
                ax.plot(ns, g, styles[ig % 5], ms=3, color="C%d" % i, label="%s : %s" % (nom(t), k))
            r = [res[(t, n)][1]["reel_impair"][j] for n in ns]
            ax.plot(ns, r, "--", color="C%d" % i, label="reference (reel impair)")
    for ax, titre in ((axs[0], "corps"), (axs[1], "paires touchant les %d derniers noeuds" % nfe)):
        ax.axhline(1, color="k", lw=0.5)
        ax.set_yscale("log")
        ax.set_xlabel("nombre de noeuds n")
        ax.set_ylabel("rms de l'ecart normalise a reel_pair")
        ax.set_title("Correlations, %s" % titre)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # longueur la plus peuplee par tranche
    best = {}
    for t in tranches:
        ns = [(res[(tt, n)][0], n) for (tt, n) in cles if tt == t]
        best[t] = max(ns)[1]

    # --- pages : cartes des ecarts normalises
    for t in tranches:
        n = best[t]
        fig, axs = plt.subplots(1, len(comp), figsize=(6 * len(comp), 5), squeeze=False)
        for ax, k in zip(axs[0], comp):
            im = ax.imshow(res[(t, n)][1][k][2], cmap="RdBu_r", vmin=-4, vmax=4, origin="upper")
            ax.set_title("%s - reel pair, %s, n = %d (ecart / bruit)" % (k, nom(t), n), fontsize=9)
            ax.set_xlabel("noeud (0 = vertex)")
            ax.set_ylabel("noeud (0 = vertex)")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- page : moments par noeud (longueur la plus peuplee de la premiere tranche)
    mo = {k: charger(os.path.join(D[k], "moments.txt")) for k in noms}
    fig, axs = plt.subplots(len(tranches), 3, figsize=(16, 4 * len(tranches)), squeeze=False)
    for row, t in enumerate(tranches):
        n = best[t]
        for k, st in [("reel_pair", "k-")] + [(g, "C%do-" % (3 + ig)) for ig, g in enumerate(gens)] + [("reel_impair", "C0--")]:
            s = mo[k][(mo[k][:, 0] == t) & (mo[k][:, 1] == n)]
            kf = n - 1 - s[:, 3]
            for col, c in ((0, 5), (1, 6), (2, 7)):
                axs[row, col].plot(kf, s[:, c], st, ms=2, label=k)
        for col, titre in ((0, "ecart-type de e"), (1, "asymetrie"), (2, "aplatissement en exces")):
            axs[row, col].set_title("%s, %s, n = %d" % (titre, nom(t), n))
            axs[row, col].set_xlabel("position depuis la fin (noeuds)")
            axs[row, col].grid(alpha=0.3)
            axs[row, col].legend(fontsize=7)
        axs[row, 1].set_yscale("symlog", linthresh=1)
        axs[row, 2].set_yscale("symlog", linthresh=1)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # --- page : derniers noeuds et coefficients des modes
    fn = {k: charger(os.path.join(D[k], "fin_noeuds.txt")) for k in noms}
    co = {k: charger(os.path.join(D[k], "coef.txt")) for k in noms}
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    for k, st in [("reel_pair", "k-")] + [(g, "C%do-" % (3 + ig)) for ig, g in enumerate(gens)] + [("reel_impair", "C0--")]:
        q = fn[k][fn[k][:, 0] == -1]
        axs[0].plot(q[:, 1], q[:, 3], st, ms=3, label=k)
        t = tranches[0]
        s = co[k][(co[k][:, 0] == t) & (co[k][:, 1] == best[t])]
        axs[1].plot(s[:, 3], s[:, 7], st, ms=3, label=k)
        axs[2].plot(s[:, 3], s[:, 8], st, ms=3, label=k)
    axs[0].set_xlabel("position depuis la fin (noeuds, 0 = dernier)")
    axs[0].set_title("fraction de noeuds nuls, toutes tranches")
    axs[1].set_title("asymetrie des coefficients des modes (%s, n = %d)" % (nom(tranches[0]), best[tranches[0]]))
    axs[2].set_title("aplatissement en exces des coefficients")
    for ax in axs[1:]:
        ax.set_xlabel("mode k")
        ax.axhline(0, color="k", lw=0.5)
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    # --- pages : fin des profils (troncature) : longueur n, dernier noeud / maximum
    fp = {}
    for k in noms:
        pth = os.path.join(D[k], "fin_profils.txt")
        if os.path.exists(pth):
            fp[k] = charger(pth)
    if "reel_pair" in fp:
        styles_fin = [("reel_pair", "k", "-", 2.0)] + [(g, "C%d" % (3 + ig), "-", 1.3) for ig, g in enumerate(gens)] \
                     + [("reel_impair", "C0", "--", 1.3)]
        styles_fin = [x for x in styles_fin if x[0] in fp]
        nt = len(tranches)
        nc = 2
        nr = (nt + 1) // 2
        fig, axs = plt.subplots(nr, nc, figsize=(13, 4.2 * nr), squeeze=False)
        for it, t in enumerate(tranches):
            ax = axs[it // nc, it % nc]
            for k, col, ls, lw in styles_fin:
                A = fp[k][fp[k][:, 0] == t]
                if len(A) == 0:
                    continue
                hb = np.arange(A[:, 1].min() - 0.5, A[:, 1].max() + 1.5, 1.0)
                ax.hist(A[:, 1], bins=hb, density=True, histtype="step", color=col, ls=ls, lw=lw, label=k)
            ax.set_xlabel("nombre de noeuds n (apres troncature)")
            ax.set_ylabel("fraction")
            ax.set_title("longueur des profils, %s" % nom(t))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        for it in range(nt, nr * nc):
            axs[it // nc, it % nc].axis("off")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 3, figsize=(17, 5))
        hb = np.linspace(0.0, 0.5, 51)
        for k, col, ls, lw in styles_fin:
            q = fp[k][:, 4]
            q = q[np.isfinite(q)]
            axs[0].hist(q, bins=hb, density=True, histtype="step", color=col, ls=ls, lw=lw, label=k)
            m = [np.nanmean(fp[k][fp[k][:, 0] == t, 4]) for t in tranches]
            axs[1].plot(range(len(tranches)), m, "o" + ls, color=col, label=k)
            if k.startswith("genere"):
                fr = [100.0 * np.mean(fp[k][fp[k][:, 0] == t, 1] < fp[k][fp[k][:, 0] == t, 2]) for t in tranches]
                axs[2].plot(range(len(tranches)), fr, "o-", color=col, label=k)
        axs[0].set_yscale("log")
        axs[0].set_xlabel("dernier noeud / maximum")
        axs[0].set_ylabel("densite")
        axs[0].set_title("valeur du dernier noeud, toutes tranches")
        axs[1].set_ylabel("dernier noeud / maximum (moyenne)")
        axs[1].set_title("dernier noeud par tranche")
        axs[2].set_ylabel("profils generes raccourcis (%)")
        axs[2].set_title("troncature des profils generes")
        for ax in axs[1:]:
            ax.set_xticks(range(len(tranches)))
            ax.set_xticklabels([nom(t) for t in tranches])
        for ax in axs:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        with open(os.path.join(base, "fin_resume.txt"), "w") as f:
            f.write("# fin des profils : population  tranche  N  n moyen  dernier noeud/max moyen  "
                    "fraction dernier noeud/max < 0.02  raccourcis (%)\n")
            for k, col, ls, lw in styles_fin:
                for t in tranches:
                    A = fp[k][fp[k][:, 0] == t]
                    if len(A) == 0:
                        continue
                    f.write("%-13s %d %7d %7.3f %8.4f %8.4f %7.2f\n"
                            % (k, t, len(A), A[:, 1].mean(), np.nanmean(A[:, 4]), np.mean(A[:, 4] < 0.02),
                               100.0 * np.mean(A[:, 1] < A[:, 2])))
        print("fin des profils : %s" % os.path.join(base, "fin_resume.txt"))
    # --- page : test de memorisation (distance au plus proche donneur de la classe), distributions cumulees
    mem = {}
    for g in gens:
        pth = os.path.join(D[g], "memorisation.txt")
        if os.path.exists(pth):
            mem[g] = charger(pth)
    if mem:
        fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
        ref = mem[sorted(mem)[0]]
        q5 = np.percentile(ref[:, 3], 5)

        def cumul(ax, v, **kw):
            v = np.sort(v[np.isfinite(v)])
            v = np.maximum(v, 1e-4)
            ax.plot(v, np.arange(1, len(v) + 1) / float(len(v)), **kw)

        cumul(axs[0], ref[:, 3], color="k", lw=2.2, label="reel - plus proche donneur (mediane %.2f)" % np.median(ref[:, 3]))
        cumul(axs[0], ref[:, 5], color="0.5", ls="--", lw=1.5, label="reel - donneur au hasard (mediane %.2f)" % np.median(ref[:, 5]))
        for ig, g in enumerate(sorted(mem)):
            col = "C%d" % (3 + ig)
            v = mem[g][:, 4]
            cumul(axs[0], v, color=col, lw=1.4,
                  label="%s : mediane %.2f, %.0f %% sous le 5 %% reel" % (g, np.median(v), 100.0 * np.mean(v < q5)))
            r = mem[g][:, 4] / mem[g][:, 3]
            cumul(axs[1], r, color=col, lw=1.4, label="%s (mediane %.2f)" % (g, np.nanmedian(r)))
        axs[0].axvline(q5, color="k", lw=0.8, ls=":")
        axs[0].set_xscale("log")
        axs[0].set_xlim(1e-3, 5.0)
        axs[0].set_xlabel("d2 = moyenne sur les noeuds de (e1 - e2)^2")
        axs[0].set_ylabel("fraction cumulee")
        axs[0].set_title("distance au plus proche donneur de la classe (pointille : 5 % des reels)")
        axs[1].axvline(1.0, color="k", lw=0.8)
        axs[1].axhline(0.5, color="0.6", lw=0.8)
        axs[1].set_xscale("log")
        axs[1].set_xlim(1e-3, 10.0)
        axs[1].set_xlabel("d2(genere, plus proche donneur) / d2(reel, plus proche donneur), meme cible")
        axs[1].set_ylabel("fraction cumulee")
        axs[1].set_title("memorisation : la courbe doit croiser 0.5 vers 1 (ou au-dela)")
        for ax in axs:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    pdf.close()
    print("graphes : %s ; tableau : %s" % (os.path.join(base, "etude_etape5.pdf"), os.path.join(base, "comparaison.txt")))


if __name__ == "__main__":
    main()
