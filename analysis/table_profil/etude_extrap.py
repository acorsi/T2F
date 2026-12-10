#!/usr/bin/env python3
# etude_extrap.py : etape 9 de etude_residu -- lois d'extrapolation du profil moyen a grand KE/A, test de fausse
# extrapolation (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_extrap.py etude_residu.cfg
#
# lit output_dir, exclure_rallonges, n_min_pt, trace_Z dans le .cfg et output_dir/etape9/{couverture.txt, mu_eps.txt}
# ecrit output_dir/etape9/extrap_resultats.txt et etude_extrap.pdf
#
# Jeu 1 : profil moyen recalcule avec les profils de KE/A <= coupure de leur Z ; jeu 0 : tous les profils.
# Points mesures : nmu >= n_min_pt. Plage cachee : points mesures du jeu 0 au-dela du eps maximum mesure du jeu 1.
# Lois, ajustees sur le jeu 1 pour eps >= FRAC_AJ x eps_max du jeu 1 (L = ln eps) :
#   A : ln mu = a + b L + c L^2, par Z ;
#   B : meme forme, b et c lineaires en Z (b = b0 + b1 (Z - 46), c = c0 + c1 (Z - 46)), a par Z, ajustement commun ;
#   C : loi de puissance ln mu = a + b L, par Z ;
#   P : loi de puissance, b lineaire en Z, a par Z, ajustement commun ;
#   D : prolongement lineaire en x (droite sur les DERN_X derniers points mesures du jeu 1).
# Erreur : (mu predit - mu mesure du jeu 0) / mu mesure, en fonction de deps = eps - eps_max du jeu 1.
# Cases : ecart-type de case sres et moyenne mres prolonges constants ou lineairement en eps (5 derniers points),
#   ou constants a partir de la derniere case "solide" du jeu 1 (au moins RN_SOLIDE noeuds, profil moyen mesure au
#   centre de la case et au point suivant cote vertex) ; erreur sur sres relative, sur mres relative a sres.
#   Page 5 : sres, mres, nombre de noeuds par case et nombre de profils pres du bord, jeux 0 et 1.
#   Pages 6 et 7 (si vertex_cases.txt et vertex_g.txt existent) : ecart-type du residu par case, tous les noeuds ou
#   noeuds du corps ; g(m) et moyenne de z en fonction de l'indice m depuis le vertex.

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

FRAC_AJ = 0.5
DERN_X = 5
RN_SOLIDE = 200
BINS = [0.0, 0.05, 0.10, 0.20, 0.40, 10.0]
LOIS = ["A", "B", "C", "P", "D"]
NOMS = {"A": "A quad. log-log par Z", "B": "B quad. log-log lisse en Z", "C": "C puissance par Z",
        "P": "P puissance lisse en Z", "D": "D lineaire en x"}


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
        print("usage : python3 etude_extrap.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    sans_ral = int(cfg.get("exclure_rallonges", "0").split()[0]) == 1
    base = os.path.join(cfg["output_dir"], "etape9_sans_rallonges" if sans_ral else "etape9")
    nmin = int(cfg.get("n_min_pt", "50").split()[0])
    trace_Z = [int(v) for v in cfg.get("trace_Z", "").split(",") if v.strip()]
    D = np.loadtxt(os.path.join(base, "mu_eps.txt"))
    Cv = np.loadtxt(os.path.join(base, "couverture.txt"), ndmin=2)
    Zs = sorted(set(D[:, 0].astype(int)))

    def jeu(z, j):
        s = (D[:, 0] == z) & (D[:, 1] == j) & (D[:, 5] >= nmin) & np.isfinite(D[:, 3]) & np.isfinite(D[:, 4]) \
            & (D[:, 4] > 0) & (D[:, 3] > 0)
        return D[s]

    def complet(z, j):
        """toutes les cases du (Z, jeu), triees en x"""
        s = (D[:, 0] == z) & (D[:, 1] == j)
        a = D[s]
        return a[np.argsort(a[:, 2])]

    def derniere_solide(z):
        """derniere case solide du jeu 1 (ligne), ou None"""
        a = complet(z, 1)
        best = None
        for g in range(len(a) - 1):
            r_ = a[g]
            if r_[8] >= RN_SOLIDE and r_[5] >= nmin and a[g + 1][5] >= nmin and np.isfinite(r_[7]) \
                    and np.isfinite(r_[3]):
                best = r_
        return best

    # --- donnees d'ajustement (jeu 1) et plage cachee (jeu 0)
    aj, cache, emax1 = {}, {}, {}
    for z in Zs:
        j1, j0 = jeu(z, 1), jeu(z, 0)
        if len(j1) < 10 or len(j0) < 10:
            continue
        emax1[z] = j1[:, 3].max()
        aj[z] = j1[j1[:, 3] >= FRAC_AJ * emax1[z]]
        cache[z] = j0[j0[:, 3] > emax1[z]]
    Zs = [z for z in Zs if z in aj and len(aj[z]) >= 5]

    # --- lois par Z (A, C)
    coef = {"A": {}, "C": {}}
    for z in Zs:
        L = np.log(aj[z][:, 3])
        y = np.log(aj[z][:, 4])
        coef["A"][z] = np.polyfit(L, y, 2)
        coef["C"][z] = np.polyfit(L, y, 1)
    # --- lois lissees en Z (B, P) : moindres carres communs
    nz = len(Zs)
    rows_B, rows_P, ys = [], [], []
    for k, z in enumerate(Zs):
        L = np.log(aj[z][:, 3])
        y = np.log(aj[z][:, 4])
        zc = z - 46.0
        for l, v in zip(L, y):
            oh = np.zeros(nz)
            oh[k] = 1.0
            rows_B.append(np.concatenate([oh, [l, zc * l, l * l, zc * l * l]]))
            rows_P.append(np.concatenate([oh, [l, zc * l]]))
            ys.append(v)
    pB = np.linalg.lstsq(np.array(rows_B), np.array(ys), rcond=None)[0]
    pP = np.linalg.lstsq(np.array(rows_P), np.array(ys), rcond=None)[0]

    def predit(loi, z, eps, x):
        L = np.log(eps)
        zc = z - 46.0
        k = Zs.index(z)
        if loi == "A":
            return np.exp(np.polyval(coef["A"][z], L))
        if loi == "C":
            return np.exp(np.polyval(coef["C"][z], L))
        if loi == "B":
            b = pB[nz] + pB[nz + 1] * zc
            c = pB[nz + 2] + pB[nz + 3] * zc
            return np.exp(pB[k] + b * L + c * L * L)
        if loi == "P":
            b = pP[nz] + pP[nz + 1] * zc
            return np.exp(pP[k] + b * L)
        if loi == "D":
            j1 = jeu(z, 1)
            o = np.argsort(j1[:, 2])[-DERN_X:]
            p = np.polyfit(j1[o, 2], j1[o, 4], 1)
            return np.polyval(p, x)

    # --- erreurs sur la plage cachee
    err = {l: [] for l in LOIS}          # (z, deps, erreur relative)
    for z in Zs:
        c = cache[z]
        if len(c) == 0:
            continue
        de = c[:, 3] - emax1[z]
        for loi in LOIS:
            p = predit(loi, z, c[:, 3], c[:, 2])
            for d, e in zip(de, (p - c[:, 4]) / c[:, 4]):
                err[loi].append((z, d, e))
    # cases
    err_s = {"constant": [], "lineaire": [], "robuste": []}
    err_m = {"constant": [], "lineaire": [], "robuste": []}
    for z in Zs:
        j1, j0 = jeu(z, 1), jeu(z, 0)
        j1 = j1[np.isfinite(j1[:, 7]) & (j1[:, 8] >= nmin)]
        j0 = j0[np.isfinite(j0[:, 7]) & (j0[:, 8] >= nmin)]
        if len(j1) < 6:
            continue
        o = np.argsort(j1[:, 3])[-5:]
        cs, cm = j1[o[-1], 7], j1[o[-1], 6]
        ps = np.polyfit(j1[o, 3], j1[o, 7], 1)
        pm = np.polyfit(j1[o, 3], j1[o, 6], 1)
        h = j0[j0[:, 3] > j1[:, 3].max()]
        sol = derniere_solide(z)
        for r in h:
            if sol is not None:
                err_s["robuste"].append((z, r[3] - j1[:, 3].max(), (sol[7] - r[7]) / r[7]))
                err_m["robuste"].append((z, r[3] - j1[:, 3].max(), (sol[6] - r[6]) / r[7]))
            d = r[3] - j1[:, 3].max()
            err_s["constant"].append((z, d, (cs - r[7]) / r[7]))
            err_s["lineaire"].append((z, d, (np.polyval(ps, r[3]) - r[7]) / r[7]))
            err_m["constant"].append((z, d, (cm - r[6]) / r[7]))
            err_m["lineaire"].append((z, d, (np.polyval(pm, r[3]) - r[6]) / r[7]))

    def resume(lst):
        a = np.array(lst) if lst else np.zeros((0, 3))
        out = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            s = (a[:, 1] >= lo) & (a[:, 1] < hi) if len(a) else np.zeros(0, bool)
            v = np.abs(a[s, 2]) if len(a) else np.zeros(0)
            b = a[s, 2] if len(a) else np.zeros(0)
            out.append((len(v), np.median(v) if len(v) else np.nan, np.percentile(v, 90) if len(v) else np.nan,
                        np.mean(b) if len(b) else np.nan))
        return out

    tb = ["%.2f-%.2f" % (lo, hi) if hi < 10 else ">%.2f" % lo for lo, hi in zip(BINS[:-1], BINS[1:])]
    sortie = os.path.join(base, "extrap_resultats.txt")
    with open(sortie, "w") as f:
        f.write("# etape 9 : fausse extrapolation (jeu 1 -> plage cachee du jeu 0) ; deps = eps - eps max du jeu 1 (MeV/u)\n")
        f.write("# par tranche de deps : N points, mediane |erreur|, 90 % |erreur|, erreur moyenne (biais)\n")
        f.write("# profil moyen mu : erreur relative\n")
        for loi in LOIS:
            f.write("%-28s" % NOMS[loi])
            for t, (n, m, p9, b) in zip(tb, resume(err[loi])):
                f.write("  [%s] %4d %.4f %.4f %+.4f" % (t, n, m, p9, b))
            f.write("\n")
        f.write("# ecart-type de case sres : erreur relative ; moyenne de case mres : erreur / sres\n")
        for nom, dct in (("sres", err_s), ("mres", err_m)):
            for k in dct:
                f.write("%-28s" % (nom + " " + k))
                for t, (n, m, p9, b) in zip(tb, resume(dct[k])):
                    f.write("  [%s] %4d %.4f %.4f %+.4f" % (t, n, m, p9, b))
                f.write("\n")
        f.write("\n# coefficients loi A par Z (ln mu = a + b L + c L^2) et loi C (ln mu = a + b L) ; eps max jeu 1, jeu 0\n")
        for z in Zs:
            a = coef["A"][z]
            c = coef["C"][z]
            e0 = cache[z][:, 3].max() if len(cache[z]) else np.nan
            f.write("%d  A: c %.4f b %.4f a %.4f   C: b %.4f a %.4f   eps_max %.4f %.4f\n" % (z, a[0], a[1], a[2], c[0], c[1],
                                                                                         emax1[z], e0))
        f.write("# loi B : b = %.4f + %.5f (Z-46) ; c = %.4f + %.5f (Z-46)\n" % (pB[nz], pB[nz + 1], pB[nz + 2], pB[nz + 3]))
        f.write("# loi P : b = %.4f + %.5f (Z-46)\n" % (pP[nz], pP[nz + 1]))
    print(open(sortie).read())

    with PdfPages(os.path.join(base, "etude_extrap.pdf")) as pdf:
        # page 1 : couverture
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        axs[0].fill_between(Cv[:, 0], Cv[:, 3], Cv[:, 6], color="0.85", label="KE/A min-max")
        axs[0].fill_between(Cv[:, 0], Cv[:, 4], Cv[:, 5], color="0.6", label="KE/A 5-95 %")
        axs[0].plot(Cv[:, 0], Cv[:, 7], "k--", lw=0.8, label="coupure (jeu 1)")
        axs[0].plot(Cv[:, 0], Cv[:, 11], "C0o-", ms=3, label="eps max mesure (tous)")
        axs[0].set_xlabel("Z")
        axs[0].set_ylabel("MeV/u")
        axs[0].legend(fontsize=7)
        axs[1].fill_between(Cv[:, 0], Cv[:, 8], Cv[:, 9], color="0.75")
        axs[1].set_xlabel("Z")
        axs[1].set_ylabel("n (min - max)")
        for ax in axs:
            ax.grid(alpha=0.3)
        fig.suptitle("couverture par Z")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # page 2 : profils et extrapolations pour trace_Z
        tz = [z for z in trace_Z if z in Zs] or Zs[::max(1, len(Zs) // 6)]
        fig, axs = plt.subplots(2, len(tz), figsize=(3.3 * len(tz), 7), squeeze=False)
        for j, z in enumerate(tz):
            j0, j1 = jeu(z, 0), jeu(z, 1)
            ax = axs[0, j]
            ax.plot(j0[:, 3], j0[:, 4], "k.", ms=2, label="tous")
            ax.plot(j1[:, 3], j1[:, 4], "c.", ms=2, label="jeu 1")
            ee = np.linspace(FRAC_AJ * emax1[z], j0[:, 3].max() * 1.05, 60)
            for i, loi in enumerate(["A", "B", "C", "P"]):
                ax.plot(ee, predit(loi, z, ee, ee * 0), "-", color="C%d" % i, lw=0.9, label=loi)
            ax.axvline(emax1[z], color="k", lw=0.5, ls=":")
            ax.set_title("Z = %d" % z)
            ax.set_xlabel("eps (MeV/u)")
            ax = axs[1, j]
            c = cache[z]
            if len(c):
                for i, loi in enumerate(LOIS):
                    ax.plot(c[:, 3] - emax1[z], (predit(loi, z, c[:, 3], c[:, 2]) - c[:, 4]) / c[:, 4], "o-",
                            color="C%d" % i, ms=2, label=loi)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel("eps - eps max jeu 1 (MeV/u)")
            for a in axs[:, j]:
                a.grid(alpha=0.3)
        axs[0, 0].set_ylabel("profil moyen mu")
        axs[1, 0].set_ylabel("erreur relative (plage cachee)")
        axs[0, 0].legend(fontsize=6)
        axs[1, 0].legend(fontsize=6)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # page 3 : erreurs, toutes Z
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        for i, loi in enumerate(LOIS):
            a = np.array(err[loi])
            if len(a):
                axs[0].plot(a[:, 1], a[:, 2], ".", color="C%d" % i, ms=2, label=NOMS[loi])
                r = resume(err[loi])
                axs[1].plot(range(len(tb)), [x[1] for x in r], "o-", color="C%d" % i, label=NOMS[loi])
        axs[0].axhline(0, color="k", lw=0.6)
        axs[0].set_xlabel("eps - eps max jeu 1 (MeV/u)")
        axs[0].set_ylabel("erreur relative sur mu")
        axs[1].set_xticks(range(len(tb)))
        axs[1].set_xticklabels(tb)
        axs[1].set_xlabel("deps (MeV/u)")
        axs[1].set_ylabel("mediane |erreur relative|")
        axs[1].set_yscale("log")
        for ax in axs:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("fausse extrapolation du profil moyen, tous les Z")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # page 4 : coefficients en fonction de Z
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        axs[0].plot(Zs, [coef["A"][z][1] for z in Zs], "o-", label="A : b")
        axs[0].plot(Zs, [coef["A"][z][0] for z in Zs], "s-", label="A : c")
        zz = np.array(Zs, float)
        axs[0].plot(zz, pB[nz] + pB[nz + 1] * (zz - 46), "--", label="B : b")
        axs[0].plot(zz, pB[nz + 2] + pB[nz + 3] * (zz - 46), "--", label="B : c")
        axs[1].plot(Zs, [coef["C"][z][0] for z in Zs], "o-", label="C : exposant")
        axs[1].plot(zz, pP[nz] + pP[nz + 1] * (zz - 46), "--", label="P : exposant")
        for ax in axs:
            ax.set_xlabel("Z")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("coefficients des lois en fonction de Z (regularite = condition pour extrapoler)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # page 5 : cases pres du bord
        fig, axs = plt.subplots(3, len(tz), figsize=(3.3 * len(tz), 9), squeeze=False)
        for j, z in enumerate(tz):
            sol = derniere_solide(z)
            for jj, st in ((0, "k"), (1, "c")):
                a = complet(z, jj)
                a = a[np.isfinite(a[:, 3])]
                a = a[-18:]
                axs[0, j].plot(a[:, 3], a[:, 7], st + "o-", ms=3, label="jeu %d" % jj)
                axs[1, j].plot(a[:, 3], a[:, 6], st + "o-", ms=3)
                axs[2, j].plot(a[:, 3], np.maximum(a[:, 8], 0.5), st + "o-", ms=3, label="noeuds (jeu %d)" % jj)
                axs[2, j].plot(a[:, 3], np.maximum(a[:, 5], 0.5), st + "s:", ms=2, label="profils (jeu %d)" % jj)
            if sol is not None:
                for ax in axs[:, j]:
                    ax.axvline(sol[3], color="r", lw=0.7, ls="--")
            axs[2, j].axhline(nmin, color="0.5", lw=0.6)
            axs[2, j].axhline(RN_SOLIDE, color="r", lw=0.6, ls=":")
            axs[2, j].set_yscale("log")
            axs[0, j].set_title("Z = %d" % z)
            axs[2, j].set_xlabel("eps (MeV/u)")
            for ax in axs[:, j]:
                ax.grid(alpha=0.3)
        axs[0, 0].set_ylabel("ecart-type de case sres")
        axs[1, 0].set_ylabel("moyenne de case mres")
        axs[2, 0].set_ylabel("effectifs")
        axs[0, 0].legend(fontsize=7)
        axs[2, 0].legend(fontsize=6)
        fig.suptitle("cases pres du bord (tirets rouges : derniere case solide du jeu 1)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # pages 6 et 7 : effet du vertex (si l'etape 9 les a ecrits)
        pv = os.path.join(base, "vertex_cases.txt")
        pg = os.path.join(base, "vertex_g.txt")
        if os.path.exists(pv) and os.path.exists(pg):
            V = np.loadtxt(pv)
            Gv = np.loadtxt(pg)
            fig, axs = plt.subplots(2, len(tz), figsize=(3.3 * len(tz), 6.5), squeeze=False)
            for j, z in enumerate(tz):
                a = V[(V[:, 0] == z) & np.isfinite(V[:, 2])]
                ok_t = a[:, 4] >= nmin
                ok_c = a[:, 6] >= nmin
                axs[0, j].plot(a[ok_t, 2], a[ok_t, 5], "ko-", ms=2, label="tous les noeuds (sres)")
                axs[0, j].plot(a[ok_c, 2], a[ok_c, 8], "C1o-", ms=2, label="noeuds du corps")
                axs[1, j].plot(a[:, 2], np.maximum(a[:, 4], 0.5), "k-", label="noeuds")
                axs[1, j].plot(a[:, 2], np.maximum(a[:, 6], 0.5), "C1-", label="noeuds du corps")
                axs[1, j].axhline(nmin, color="0.5", lw=0.6)
                axs[1, j].set_yscale("log")
                axs[0, j].set_title("Z = %d" % z)
                axs[1, j].set_xlabel("eps (MeV/u)")
                for ax in axs[:, j]:
                    ax.grid(alpha=0.3)
            axs[0, 0].set_ylabel("ecart-type du residu brut")
            axs[1, 0].set_ylabel("effectifs par case")
            axs[0, 0].legend(fontsize=7)
            axs[1, 0].legend(fontsize=7)
            fig.suptitle("ecart-type du residu par case : tous les noeuds, ou noeuds du corps seulement")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
            fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
            tr = sorted(set(Gv[:, 1].astype(int)))
            for k, t in enumerate(tr):
                s_ = (Gv[:, 0] == 0) & (Gv[:, 1] == t)
                lab = "toutes inclinaisons" if t < 0 else "tranche %d" % t
                axs[0].plot(Gv[s_, 2], Gv[s_, 5], "o-", color="k" if t < 0 else "C%d" % k, ms=3, label=lab)
                axs[1].plot(Gv[s_, 2], Gv[s_, 4], "o-", color="k" if t < 0 else "C%d" % k, ms=3, label=lab)
            for z in Zs:
                s_ = (Gv[:, 0] == z) & (Gv[:, 1] == -1) & (Gv[:, 3] >= 200)
                axs[0].plot(Gv[s_, 2], Gv[s_, 5], "-", color="0.75", lw=0.6)
                axs[1].plot(Gv[s_, 2], Gv[s_, 4], "-", color="0.75", lw=0.6)
            axs[0].set_ylabel("g(m) = ecart-type de z")
            axs[1].set_ylabel("moyenne de z")
            for ax in axs:
                ax.set_xlabel("m = indice du noeud depuis le vertex")
                ax.grid(alpha=0.3)
                ax.legend(fontsize=7)
            axs[0].axhline(1, color="k", lw=0.6)
            axs[1].axhline(0, color="k", lw=0.6)
            fig.suptitle("effet du vertex : z = (r - moyenne corps) / ecart-type corps (gris : chaque Z, toutes inclinaisons)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print("graphes : %s" % os.path.join(base, "etude_extrap.pdf"))


if __name__ == "__main__":
    main()
