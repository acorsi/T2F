#!/usr/bin/env python3
# etude_tables.py : forme de la perte d'energie tiree de trois jeux de tables (LG, SRIM, G4), testee sur les donnees
#   python3 etude_tables.py etude_extrap.cfg
#
# On n'utilise des tables que des RAPPORTS : la normalisation de chaque jeu (et donc son unite de dE/dx) disparait.
# Modele commun aux jeux, ajuste sur KE/A dans [dedx_emin, dedx_emax] :
#   ln S_t(Z, e) = n_t + F(u, v),  u = ln(Z / 47), v = ln(e / 0.5),  F = polynome en (u, v) de degre total dedx_degre
#   (sans terme constant), n_t = constante propre au jeu t
# Rapports utiles : forme en energie S_Z(e) / S_Z(e0) = exp(F(Z, e) - F(Z, e0)) ; transfert en Z S_Z(e) / S_Zr(e).
# Systematique : meme modele ajuste sur chaque jeu seul ; ecart entre jeux sur les rapports.
#
# Tests sur les donnees (output_dir/mesures/mu_fin.txt, profil moyen des Z etiquetes) :
#   1. prolongement a grand KE/A (fausse extrapolation) : pour chaque Z, mu mesure jusqu'a e0 = e_top / PROL (e_top :
#      dernier eps ou mu est defini avec au moins NMIN profils), puis prediction de (e0, e_top] par
#      P : loi de puissance (pente de ln mu en ln eps sur [e0 / 1.8, e0], comme etude_trace11.py),
#      T : forme des tables, ln mu(e0) + F(Z, e) - F(Z, e0) (Tj : meme chose avec le modele a constante par jeu),
#      D : forme d'un Z plus leger mesure (le plus proche couvrant e_top), ln mu(e0) + ln mu_Z'(e) - ln mu_Z'(e0)
#   2. transfert en Z vers les Z caches des bords (test B : 4 par bord) depuis le Z garde le plus proche Zr :
#      ln mu_Zr(eps) + F(Z, eps) - F(Zr, eps), compare a la loi L1ln de etude_trace11.py (memes Z gardes)
#
# Cles du cfg : output_dir ; dedx_dir (dossier des jeux) ; dedx_jeux (sous-dossiers, ex. LG, Srim, G4) ;
#   dedx_emin (0.2), dedx_emax (2.0), dedx_degre (3) ; dedx_constantes (jeu_z : constante par jeu et par Z, la
#   normalisation de chaque fichier disparait et F ne porte que la forme en energie (defaut) ; jeu : constante par jeu).
#   Le transfert en Z (rapports S_Z / S_Zr, test 2) utilise toujours le modele a constante par jeu. Fichiers : <dedx_dir>/<jeu>/dedx_Z<Z>.dat, deux premieres
#   colonnes = KE/A (MeV/A), dE/dx (unite quelconque, la meme pour tout le jeu), lignes de commentaire en #.
# Sorties (output_dir/mesures) : tables_modele.txt (coefficients), tables_tests.txt, etude_tables.pdf.

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from etude_trace11 import lire_cfg, sur_grille, predit_vec, NMIN, BORDS

PROL = 1.3          # test 1 : on cache le dernier facteur 1.3 en eps de chaque Z
NPROL_F = 1.8       # loi de puissance : pente ajustee sur [e0 / 1.8, e0]
GT = np.geomspace(0.05, 3.0, 300)   # grille en eps pour les tests


def lire_table(p):
    """KE/A, dE/dx (deux premieres colonnes), tries par KE/A croissant, valeurs > 0"""
    a = np.atleast_2d(np.genfromtxt(p, comments="#"))
    if a.shape[1] < 2:
        raise ValueError("%s : moins de deux colonnes" % p)
    e, s = a[:, 0], a[:, 1]
    ok = np.isfinite(e) & np.isfinite(s) & (e > 0) & (s > 0)
    o = np.argsort(e[ok])
    return e[ok][o], s[ok][o], a.shape[1]


def monomes(deg, par_z=False):
    """termes u^i v^j de F ; avec une constante par (jeu, Z), les termes en u seul (j = 0) sont redondants"""
    return [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i) if i + j > 0 and (j > 0 or not par_z)]


def base_F(Z, e, mon):
    u = np.log(np.asarray(Z, float) / 47.0)
    v = np.log(np.asarray(e, float) / 0.5)
    return np.column_stack([u ** i * v ** j for i, j in mon])


def ajuste(points, jeux, deg, par_z=False):
    """points : liste (jeu, Z, e, lnS) ; chaque jeu pese autant au total ; constante par jeu, ou par (jeu, Z) si par_z
    (forme en energie seulement : la normalisation de chaque Z de chaque jeu disparait) ; renvoie coefficients de F,
    constantes, residus"""
    mon = monomes(deg, par_z)
    J = sorted(set(p[0] for p in points))
    t = np.array([J.index(p[0]) for p in points])
    cle = [(p[0], p[1]) if par_z else p[0] for p in points]
    K = sorted(set(cle))
    tk = np.array([K.index(c) for c in cle])
    Z = np.array([p[1] for p in points], float)
    e = np.array([p[2] for p in points], float)
    y = np.array([p[3] for p in points], float)
    B = base_F(Z, e, mon)
    O = np.zeros((len(points), len(K)))
    O[np.arange(len(points)), tk] = 1.0
    X = np.hstack([O, B])
    nj = np.bincount(t)
    w = 1.0 / nj[t]
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    res = y - X @ c
    return {"mon": mon, "jeux": J, "off": c[:len(K)], "cles": K, "cF": c[len(K):], "res": res, "t": t, "Z": Z,
            "e": e, "par_z": par_z}


def F(mod, Z, e):
    return base_F(np.broadcast_to(Z, np.shape(e)), e, mod["mon"]) @ mod["cF"]


def lit_mu(base):
    mf = np.genfromtxt(os.path.join(base, "mu_fin.txt"), comments="#")   # Z x eps mu nmu
    Zs = np.unique(mf[:, 0]).astype(int)
    L, N = [], []
    for Z in Zs:
        b = mf[mf[:, 0] == Z]
        ok = (b[:, 4] >= NMIN) & (b[:, 3] > 0) & (b[:, 2] > 0)
        L.append(sur_grille(b[ok, 2], np.log(b[ok, 3]), GT))
        N.append(sur_grille(b[ok, 2], b[ok, 4], GT))
    return Zs, np.array(L), np.array(N)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage : python3 etude_tables.py etude_extrap.cfg")
    cfg = lire_cfg(sys.argv[1])
    base = os.path.join(cfg["output_dir"], "mesures")
    for k in ("dedx_dir", "dedx_jeux"):
        if k not in cfg:
            sys.exit("cle %s absente du cfg" % k)
    ddir = cfg["dedx_dir"]
    jeux = [j.strip() for j in cfg["dedx_jeux"].split(",") if j.strip()]
    emin = float(cfg.get("dedx_emin", "0.2").split()[0])
    emax = float(cfg.get("dedx_emax", "2.0").split()[0])
    deg = int(cfg.get("dedx_degre", "3").split()[0])
    par_z = cfg.get("dedx_constantes", "jeu_z").split()[0] == "jeu_z"

    # --- lecture des tables
    points, tab = [], {}
    for j in jeux:
        d = os.path.join(ddir, j)
        if not os.path.isdir(d):
            sys.exit("dossier absent : %s" % d)
        fichiers = sorted(f for f in os.listdir(d) if f.startswith("dedx_Z") and f.endswith(".dat"))
        if not fichiers:
            sys.exit("aucun fichier dedx_Z<Z>.dat dans %s (contenu : %s)" % (d, ", ".join(sorted(os.listdir(d))[:10])))
        zl, ncol, emins, emaxs = [], set(), [], []
        for f in fichiers:
            try:
                Z = int(f[len("dedx_Z"):-len(".dat")])
            except ValueError:
                continue
            e, s, nc = lire_table(os.path.join(d, f))
            ncol.add(nc)
            tab[(j, Z)] = (e, s)
            m = (e >= emin) & (e <= emax)
            for ee, ss in zip(e[m], s[m]):
                points.append((j, Z, ee, np.log(ss)))
            zl.append(Z)
            emins.append(e[0])
            emaxs.append(e[-1])
        print("[tables] %-6s : %d fichiers, Z %d a %d, KE/A %.2e a %.3g MeV/A, colonnes %s" %
              (j, len(zl), min(zl), max(zl), min(emins), min(emaxs), "/".join(str(c) for c in sorted(ncol))))
        if max(ncol) > 2:
            print("[tables]   attention : plus de deux colonnes ; seules les deux premieres sont utilisees")
    if not points:
        sys.exit("aucun point dans [%g, %g] MeV/A" % (emin, emax))

    # --- modele commun : choix du degre (rms des residus par jeu)
    print("[tables] modele commun ln S = n_jeu + F(ln Z, ln e), KE/A dans [%g, %g] : residus rms / max (%%) par jeu" %
          (emin, emax))
    mods = {}
    for pz in (False, True):
        print("  constante par %s :" % ("(jeu, Z), forme en energie seulement" if pz else "jeu"))
        for dg in sorted(set([2, 3, 4, deg])):
            m = ajuste(points, jeux, dg, pz)
            mods[(dg, pz)] = m
            txt = []
            for k, j in enumerate(m["jeux"]):
                r = m["res"][m["t"] == k] * 100.0
                txt.append("%s %.2f / %.2f" % (j, np.sqrt(np.mean(r ** 2)), np.abs(r).max()))
            print("    degre %d (%2d termes)%s : %s" % (dg, len(m["mon"]), " <- retenu" if (dg == deg and pz == par_z)
                                                        else "", " ; ".join(txt)))
    mod = mods[(deg, par_z)]
    mod_jeu = mods[(deg, False)]      # transfert en Z (test 2, rapports S_Z / S_Zr) : constante par jeu seulement
    # residus du jeu au modele commun, par Z (moyenne en %) : un jeu decale en Z se voit ici
    print("[tables] residu moyen par jeu et par Z (%), constante par jeu (un ecart qui suit Z = forme en Z propre au jeu "
          "ou normalisation du fichier) :")
    zall = sorted(set(int(z) for z in mod_jeu["Z"]))
    for k, j in enumerate(mod_jeu["jeux"]):
        s = []
        for z in zall[::4]:
            r = mod_jeu["res"][(mod_jeu["t"] == k) & (mod_jeu["Z"] == z)]
            s.append("%d:%+.1f" % (z, 100.0 * r.mean()) if r.size else "%d:-" % z)
        print("  %-6s %s" % (j, " ".join(s)))

    # --- systematique : modele de meme degre sur chaque jeu seul, ecart sur les rapports
    seuls = {j: ajuste([p for p in points if p[0] == j], [j], deg, par_z) for j in jeux}
    seuls_jeu = {j: ajuste([p for p in points if p[0] == j], [j], deg, False) for j in jeux}
    print("[tables] rapports (modele commun ; ecart max entre jeux ajustes seuls, en %) :")
    for Z in (30, 34, 38, 46, 56, 64):
        for e1, e0 in ((1.4, 1.0), (1.0, 0.7), (0.5, 0.35)):
            rc = np.exp(F(mod, Z, np.array([e1]))[0] - F(mod, Z, np.array([e0]))[0])
            rs = [np.exp(F(seuls[j], Z, np.array([e1]))[0] - F(seuls[j], Z, np.array([e0]))[0]) for j in jeux]
            print("  forme Z %2d : S(%.2f)/S(%.2f) = %.4f (jeux %.4f a %.4f, ecart %.2f %%)" %
                  (Z, e1, e0, rc, min(rs), max(rs), 100.0 * (max(rs) - min(rs)) / rc))
    for Z, Zr in ((30, 34), (34, 38), (37, 38), (64, 60), (61, 60)):
        for e in (0.3, 0.6, 1.0):
            rc = np.exp(F(mod_jeu, Z, np.array([e]))[0] - F(mod_jeu, Zr, np.array([e]))[0])
            rs = [np.exp(F(seuls_jeu[j], Z, np.array([e]))[0] - F(seuls_jeu[j], Zr, np.array([e]))[0]) for j in jeux]
            print("  transfert S_%d/S_%d a %.1f MeV/A = %.4f (jeux %.4f a %.4f, ecart %.2f %%)" %
                  (Z, Zr, e, rc, min(rs), max(rs), 100.0 * (max(rs) - min(rs)) / rc))
    with open(os.path.join(base, "tables_modele.txt"), "w") as f:
        f.write("# etude_tables.py : ln S = n_jeu + somme c_ij u^i v^j, u = ln(Z/47), v = ln(KE/A / 0.5), "
                "KE/A dans [%g, %g], jeux %s\n" % (emin, emax, ", ".join(jeux)))
        f.write("# constantes par %s (non utilisees : seules les differences F(Z, e) - F(Z, e0) servent)\n" %
                ("(jeu, Z)" if par_z else "jeu"))
        f.write("# colonnes : i j c_ij\n")
        for (i, jj), c in zip(mod["mon"], mod["cF"]):
            f.write("%d %d %.10e\n" % (i, jj, c))

    # --- tests sur les donnees
    if not os.path.exists(os.path.join(base, "mu_fin.txt")):
        print("[tables] mu_fin.txt absent : pas de test sur les donnees")
        return
    Zs, L, Nm = lit_mu(base)
    lg = np.log(GT)
    lignes = []
    # test 1 : prolongement a grand KE/A
    print("[tables] test 1, prolongement a grand KE/A : mu mesure jusqu'a e_top / %.1f, predit au-dela ; "
          "erreur (%%) a e_top et mediane |erreur| sur le prolongement, P (puissance) / T (tables, modele retenu) / Tj "
          "(tables, constante par jeu) / D (Z plus leger)"
          % PROL)
    err1 = {"P": [], "T": [], "Tj": [], "D": []}
    for i, Z in enumerate(Zs):
        ok = np.isfinite(L[i])
        if ok.sum() < 10:
            continue
        jt = np.where(ok)[0].max()
        et = GT[jt]
        e0 = et / PROL
        if e0 < emin:
            continue
        j0 = int(np.searchsorted(GT, e0))
        jj = np.arange(j0 + 1, jt + 1)
        m = ok & (GT >= e0 / NPROL_F) & (GT <= GT[j0])
        if m.sum() < 3 or jj.size == 0:
            continue
        a = np.polyfit(lg[m], L[i][m], 1)
        pr = {"P": np.polyval(a, lg[jj]),
              "T": L[i][j0] + F(mod, Z, GT[jj]) - F(mod, Z, np.array([GT[j0]]))[0],
              "Tj": L[i][j0] + F(mod_jeu, Z, GT[jj]) - F(mod_jeu, Z, np.array([GT[j0]]))[0]}
        # Z plus leger le plus proche couvrant e_top
        pr["D"] = np.full(jj.size, np.nan)
        for k in range(i - 1, -1, -1):
            if np.isfinite(L[k][jt]) and np.isfinite(L[k][j0]) and Zs[i] - Zs[k] <= 6:
                pr["D"] = L[i][j0] + L[k][jj] - L[k][j0]
                break
        s = []
        for meth in ("P", "T", "Tj", "D"):
            er = (np.exp(pr[meth] - L[i][jj]) - 1.0) * 100.0
            if np.all(np.isnan(er)):
                s.append("%s -" % meth)
                continue
            err1[meth].append((er[-1], np.nanmedian(np.abs(er))))
            s.append("%s %+.2f/%.2f" % (meth, er[-1], np.nanmedian(np.abs(er))))
            for e_, x_ in zip(GT[jj], er):
                lignes.append("t1 %d %s %.5f %.4f\n" % (Z, meth, e_, x_))
        print("  Z %2d (e0 %.3f, e_top %.3f) : %s" % (Z, e0, et, " ; ".join(s)))
    print("[tables] test 1, sur tous les Z : |erreur a e_top| mediane / max (%)")
    for meth in ("P", "T", "Tj", "D"):
        if err1[meth]:
            v = np.abs(np.array(err1[meth])[:, 0])
            print("  %s : %.2f / %.2f  (%d Z)" % (meth, np.median(v), v.max(), v.size))
    # test 2 : transfert en Z vers les Z caches
    print("[tables] test 2, transfert en Z vers les Z caches depuis le Z garde le plus proche, eps >= %g : "
          "|erreur| mediane / max (%%), tables (T) contre loi L1ln (Z gardes)" % emin)
    for bord, nc, sens in BORDS:
        cach = Zs[:nc] if sens > 0 else Zs[-nc:]
        gard = np.setdiff1d(Zs, cach)
        for z in cach:
            i = list(Zs).index(z)
            zr = gard[np.argmin(np.abs(gard - z))]
            ir = list(Zs).index(zr)
            m = np.isfinite(L[i]) & np.isfinite(L[ir]) & (GT >= emin)
            if not m.any():
                continue
            pt = L[ir][m] + F(mod_jeu, z, GT[m]) - F(mod_jeu, zr, GT[m])
            pl = predit_vec("L1ln", L, Nm, Zs, gard, z, GT)[m]
            et_ = (np.exp(pt - L[i][m]) - 1.0) * 100.0
            el_ = (np.exp(pl - L[i][m]) - 1.0) * 100.0
            okl = np.isfinite(el_)
            for e_, a_, b_ in zip(GT[m], et_, el_):
                lignes.append("t2 %d %d %.5f %.4f %.4f\n" % (z, zr, e_, a_, b_))
            print("  %-4s Z %d (depuis %d) : T %.2f / %.2f ; L1ln %s" %
                  (bord, z, zr, np.median(np.abs(et_)), np.abs(et_).max(),
                   "%.2f / %.2f" % (np.median(np.abs(el_[okl])), np.abs(el_[okl]).max()) if okl.any() else "-"))
    with open(os.path.join(base, "tables_tests.txt"), "w") as f:
        f.write("# etude_tables.py : t1 Z methode eps erreur(%) ; t2 Z_cache Z_depart eps erreur_T(%) erreur_L1ln(%)\n")
        f.writelines(lignes)

    # --- graphes : residus des jeux au modele, forme d ln S / d ln e par jeu et donnees
    with PdfPages(os.path.join(base, "etude_tables.pdf")) as pdf:
        fig, axs = plt.subplots(1, 2, figsize=(13, 5))
        for k, j in enumerate(mod["jeux"]):
            s = mod["t"] == k
            axs[0].plot(mod["e"][s], 100.0 * mod["res"][s], ".", ms=2, label=j)
        axs[0].set_xscale("log")
        axs[0].set_xlabel("KE/A (MeV/A)")
        axs[0].set_ylabel("residu au modele commun (%)")
        axs[0].legend()
        axs[0].grid(alpha=0.3)
        ee = np.geomspace(emin, emax, 60)
        for Z, col in ((34, "tab:blue"), (46, "tab:green"), (60, "tab:red")):
            d = np.gradient(F(mod, Z, ee), np.log(ee))
            axs[1].plot(ee, d, "-", color=col, label="modele Z %d" % Z)
            for j, ls in zip(jeux, (":", "--", "-.")):
                if (j, Z) in tab:
                    e, s_ = tab[(j, Z)]
                    m = (e >= emin) & (e <= emax)
                    if m.sum() > 3:
                        axs[1].plot(e[m][1:], np.diff(np.log(s_[m])) / np.diff(np.log(e[m])), ls, color=col, lw=0.8)
            i = list(Zs).index(Z) if Z in Zs else None
            if i is not None:
                ok = np.isfinite(L[i]) & (GT >= emin)
                if ok.sum() > 3:
                    axs[1].plot(GT[ok][1:], np.diff(L[i][ok]) / np.diff(lg[ok]), "o", ms=2, color=col)
        axs[1].set_xscale("log")
        axs[1].set_xlabel("KE/A ou eps (MeV/A)")
        axs[1].set_ylabel("d ln S / d ln e")
        axs[1].set_title("modele (trait), jeux (pointilles), donnees (points)", fontsize=9)
        axs[1].legend(fontsize=7)
        axs[1].grid(alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("[tables] ecrit %s, %s, %s" % tuple(os.path.join(base, n) for n in
                                           ("tables_modele.txt", "tables_tests.txt", "etude_tables.pdf")))


if __name__ == "__main__":
    main()
