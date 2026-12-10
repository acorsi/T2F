#!/usr/bin/env python3
# etude_trace11.py : etape 11 (etude temporaire) : extrapolation en Z vers les bords de l'ensemble etiquete
#
#   usage :  python3 etude_trace11.py etude_extrap.cfg     (cfg de l'etape 9 : lit output_dir)
#
# lit output_dir/mesures/mu_eps.txt (jeu 0) et, s'ils existent : mu_fin.txt (profil moyen sur la grille fine, utilise
# pour ln mu a la place de la grille grossiere), vertex_cases.txt (ecart-type du corps), fin_z.txt et fin_phase.txt
# (position de fin) ; ecrit output_dir/mesures/extrap_z.txt, extrap_fin.txt et etude_extrap_z.pdf
#
# methode : chaque Z est mis sur une grille commune en eps (energie apparente restante par nucleon, MeV/u, echelle
# log) par interpolation lineaire en ln eps ; on cache les 4 Z de chaque bord, on ajuste les lois sur les Z gardes et on predit les Z caches
# (distance d = 1..4 au dernier Z garde) ; quantites : ln mu, sres/mu, mres/sres, et sb/mu (ecart-type du corps,
# vertex_cases.txt) ; lois, case de eps par case de eps :
#   L1 : lineaire en Z sur les 6 Z gardes les plus proches du bord ;
#   L2 : quadratique en Z sur tous les Z gardes ;
#   L1ln : lineaire en ln Z (loi de puissance) sur les 6 Z les plus proches (ln mu seulement) ;
#   L1lnw : idem, chaque Z pondere par sa statistique (poids 1/sigma^2, sigma^2 ~ 1/nmu) ;
#   L1lnl : idem L1lnw, puis pente b(eps) lissee en ln eps (noyau gaussien de largeur LISSE, chaque case ponderee par
#           1/var(b)), le niveau a(eps) etant recalcule avec la pente lissee
# position de fin (fin_z.txt, fin_phase.txt) : memes Z caches ; lois L0 (moyenne ponderee des 6 Z les plus proches)
# et L1 (lineaire ponderee en Z sur les 6 Z les plus proches) ; pour x_fin mediane, en plus : L1ln (lineaire en ln Z),
# L1inv (lineaire en 1/Z), L2q (quadratique en Z sur les 8 Z les plus proches) ; poids 1/erreur^2 ; x_fin mediane extrapolee en cm/u,
# erreur donnee en mm (x 10 A_moy du Z cache) ; erreur comparee a l'erreur statistique de la valeur mesuree
# l'erreur sur mu est aussi exprimee en unites de Z : (ln mu predit - ln mu mesure) / (d ln mu / dZ) locale

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

NMIN = 100                                  # profils (nmu) et noeuds (rn) minimum par case
G = np.geomspace(3e-3, 1.3, 60)             # grille commune en eps (MeV/u)
NV = 6                                      # Z gardes les plus proches utilises par les lois locales
LISSE = 0.35                                # largeur du lissage de la pente en ln eps (L1lnl)
REG = [("fin", 0.0, 0.03), ("transition", 0.03, 0.15), ("corps", 0.15, 99.0)]
BORDS = [("bas", 4, +1), ("haut", 4, -1)]   # nom, nombre de Z caches, sens (bord bas : Z caches = les plus petits)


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


def sur_grille(e, y, grille=None):
    """interpolation lineaire de y en ln e aux points de la grille (G par defaut) dans [min e, max e]"""
    gr = G if grille is None else grille
    out = np.full(gr.size, np.nan)
    if e.size < 2:
        return out
    o = np.argsort(e)
    le, y = np.log(e[o]), y[o]
    m = (np.log(gr) >= le[0]) & (np.log(gr) <= le[-1])
    out[m] = np.interp(np.log(gr[m]), le, y)
    return out


def lit(base):
    d = np.genfromtxt(os.path.join(base, "mu_eps.txt"), comments="#")
    d = d[d[:, 1] == 0]
    Zs = np.array(sorted(set(d[:, 0].astype(int))))
    Q = {k: [] for k in ("lnmu", "nmu", "sres_mu", "mres_sres", "stat", "sb_mu")}
    pf = os.path.join(base, "mu_fin.txt")
    mf = np.genfromtxt(pf, comments="#") if os.path.exists(pf) else None   # Z x eps mu nmu
    vc = None
    pv = os.path.join(base, "vertex_cases.txt")
    if os.path.exists(pv):
        vc = np.genfromtxt(pv, comments="#")     # Z x eps nmu rn sres rn_corps mres_corps sres_corps
    for Z in Zs:
        a = d[d[:, 0] == Z]
        ok = (a[:, 5] >= NMIN) & (a[:, 4] > 0) & (a[:, 3] > 0)
        if mf is not None:
            b = mf[mf[:, 0] == Z]
            okf = (b[:, 4] >= NMIN) & (b[:, 3] > 0) & (b[:, 2] > 0)
            Q["lnmu"].append(sur_grille(b[okf, 2], np.log(b[okf, 3])))
            Q["nmu"].append(sur_grille(b[okf, 2], b[okf, 4]))
        else:
            Q["lnmu"].append(sur_grille(a[ok, 3], np.log(a[ok, 4])))
            Q["nmu"].append(sur_grille(a[ok, 3], a[ok, 5]))
        ok2 = ok & np.isfinite(a[:, 7]) & (a[:, 8] >= NMIN)
        Q["sres_mu"].append(sur_grille(a[ok2, 3], a[ok2, 7] / a[ok2, 4]))
        Q["mres_sres"].append(sur_grille(a[ok2, 3], a[ok2, 6] / a[ok2, 7]))
        Q["stat"].append(sur_grille(a[ok2, 3], a[ok2, 7] / a[ok2, 4] / np.sqrt(a[ok2, 5])))
        if vc is not None:
            v = vc[vc[:, 0] == Z]
            mu_v = np.interp(v[:, 1], a[:, 2], a[:, 4])
            # colonnes : 0 Z, 1 x, 2 eps, 3 nmu, 4 rn, 5 sres, 6 rn_corps, 7 mres_corps, 8 sres_corps
            okv = (v[:, 6] >= NMIN) & np.isfinite(v[:, 8]) & (mu_v > 0) & (v[:, 2] > 0)
            Q["sb_mu"].append(sur_grille(v[okv, 2], v[okv, 8] / mu_v[okv]))
        else:
            Q["sb_mu"].append(np.full(G.size, np.nan))
    return Zs, {k: np.array(v) for k, v in Q.items()}, mf is not None


def ajuste_lin(u, y, w):
    """moindres carres ponderes y = a + b u (poids w = 1/sigma^2) ; renvoie a, b, var(b) (echelle des residus)"""
    W = w.sum()
    um, ym = (w * u).sum() / W, (w * y).sum() / W
    suu = (w * (u - um) ** 2).sum()
    b = (w * (u - um) * (y - ym)).sum() / suu
    a = ym - b * um
    r = y - a - b * u
    s2 = (w * r * r).sum() / max(u.size - 2, 1) / (W / u.size)
    return a, b, s2 / (suu / (W / u.size))


def predit_vec(loi, Y, Nm, Zs, gard, z, grille=None):
    """prediction de Y (cases x grille) au Z cache z, case de eps par case ; NaN si moins de NV Z gardes"""
    gr = G if grille is None else grille
    p = np.full(gr.size, np.nan)
    A, B, VB, sel = np.full(gr.size, np.nan), np.full(gr.size, np.nan), np.full(gr.size, np.nan), {}
    for j in range(gr.size):
        m = np.isin(Zs, gard) & np.isfinite(Y[:, j])
        if loi in ("L1lnw", "L1lnl"):
            m &= np.isfinite(Nm[:, j]) & (Nm[:, j] > 0)
        zz, yy = Zs[m], Y[m, j]
        if zz.size < NV:
            continue
        o = np.argsort(np.abs(zz - z))[:NV]
        if loi == "L1":
            p[j] = np.polyval(np.polyfit(zz[o], yy[o], 1), z)
        elif loi == "L2":
            p[j] = np.polyval(np.polyfit(zz, yy, 2), z)
        elif loi == "L1ln":
            p[j] = np.polyval(np.polyfit(np.log(zz[o]), yy[o], 1), np.log(z))
        else:
            w = Nm[m, j][o]
            A[j], B[j], VB[j] = ajuste_lin(np.log(zz[o]), yy[o], w)
            sel[j] = (np.log(zz[o]), yy[o], w)
            if loi == "L1lnw":
                p[j] = A[j] + B[j] * np.log(z)
    if loi == "L1lnl":
        lg = np.log(gr)
        ok = np.isfinite(B) & (VB > 0)
        for j in sel:
            k = np.exp(-0.5 * ((lg[ok] - lg[j]) / LISSE) ** 2) / VB[ok]
            b = (k * B[ok]).sum() / k.sum()
            u, y, w = sel[j]
            a = (w * (y - b * u)).sum() / w.sum()
            p[j] = a + b * np.log(z)
    return p


def main():
    cfg = lire_cfg(sys.argv[1])
    base = os.path.join(cfg["output_dir"], "mesures")
    Zs, Q, fine = lit(base)
    a_sb = np.isfinite(Q["sb_mu"]).any()
    quant = [("lnmu", ("L1ln", "L1lnw", "L1lnl", "L1", "L2")), ("sres_mu", ("L1", "L2")), ("mres_sres", ("L1", "L2"))]
    if a_sb:
        quant.append(("sb_mu", ("L1", "L2")))
    lignes, res = [], {}
    for bord, nc, sens in BORDS:
        cach = Zs[:nc] if sens > 0 else Zs[-nc:]
        gard = np.setdiff1d(Zs, cach)
        for z in cach:
            i = list(Zs).index(z)
            dist = int(np.abs(gard - z).min())
            for q, lois in quant:
                Y = Q[q]
                for loi in lois:
                    pv = predit_vec(loi, Y, Q["nmu"], Zs, gard, z)
                    for j in range(G.size):
                        if not (np.isfinite(Y[i, j]) and np.isfinite(pv[j])):
                            continue
                        m = np.isin(Zs, gard) & np.isfinite(Y[:, j])
                        zz, yy = Zs[m], Y[m, j]
                        p = pv[j]
                        if q == "lnmu":
                            err = (np.exp(p - Y[i, j]) - 1.0) * 100.0
                            o = np.argsort(np.abs(zz - z))[:NV]
                            pente = np.polyfit(zz[o], yy[o], 1)[0]
                            ez = (p - Y[i, j]) / pente if abs(pente) > 2e-3 else np.nan
                            st = Q["stat"][i, j] * 100.0
                        elif q == "mres_sres":
                            err, ez, st = p - Y[i, j], np.nan, np.nan
                        else:
                            err, ez, st = (p / Y[i, j] - 1.0) * 100.0, np.nan, np.nan
                        lignes.append("%s %d %d %s %s %.5f %.4f %.4f %.4f %.4f\n" % (bord, z, dist, q, loi, G[j], err, ez,
                                      st, Y[i, j]))
                        res.setdefault((bord, z, q, loi), []).append((G[j], err, ez, p, Y[i, j]))
    with open(os.path.join(base, "extrap_z.txt"), "w") as f:
        f.write("# etape 11 : extrapolation en Z (Z caches aux bords) ; erreur = prediction - mesure : en %% pour lnmu (sur "
                "mu), sres_mu et sb_mu ; en valeur absolue pour mres_sres ; erreur_Z = erreur sur ln mu / (d ln mu / dZ) "
                "locale ; stat = erreur statistique relative sur mu (%%)\n")
        f.write("# colonnes : bord Z_cache distance quantite loi eps erreur erreur_Z stat valeur_mesuree\n")
        f.writelines(lignes)
    # resume console
    print("[extrap-z] %d Z (%d a %d) ; grille de %d cases en eps ; ln mu : %s ; sb_mu (vertex_cases.txt) : %s" %
          (Zs.size, Zs[0], Zs[-1], G.size, "grille fine (mu_fin.txt)" if fine else "grille grossiere (mu_fin.txt absent)",
           "oui" if a_sb else "absent"))
    print("[extrap-z] erreur |prediction - mesure| mediane / max par region de eps (fin < 0.03 < transition < 0.15 < corps)")
    for bord, nc, sens in BORDS:
        cach = Zs[:nc] if sens > 0 else Zs[-nc:]
        for q, lois in quant:
            for loi in lois:
                txt = []
                for z in cach:
                    r = np.array(res.get((bord, z, q, loi), []))
                    dist = int(np.abs(np.setdiff1d(Zs, cach) - z).min())
                    s = []
                    for nom, lo, hi in REG:
                        if r.size == 0:
                            s.append("-")
                            continue
                        m = (r[:, 0] >= lo) & (r[:, 0] < hi)
                        if not m.any():
                            s.append("-")
                            continue
                        e = np.abs(r[m, 1])
                        s.append("%.1f/%.1f" % (np.median(e), e.max()) if q != "mres_sres" else
                                 "%.2f/%.2f" % (np.median(e), e.max()))
                        if q == "lnmu":
                            ez = r[m, 2][np.isfinite(r[m, 2])]
                            s[-1] += "(Z %+.2f)" % np.median(ez) if ez.size else ""
                    txt.append("d=%d %s" % (dist, " ".join(s)))
                print("  %-4s %-9s %-4s : %s" % (bord, q, loi, " | ".join(txt)))
    # graphes
    with PdfPages(os.path.join(base, "etude_extrap_z.pdf")) as pdf:
        for bord, nc, sens in BORDS:
            cach = Zs[:nc] if sens > 0 else Zs[-nc:]
            for q, lois in quant:
                fig, axs = plt.subplots(1, 2, figsize=(13, 5))
                for k, z in enumerate(cach):
                    col = plt.get_cmap("tab10")(k)
                    for loi, ls in zip(lois, ("-", "--", ":", "-.", (0, (1, 3)))):
                        r = np.array(res.get((bord, z, q, loi), []))
                        if r.size == 0:
                            continue
                        if loi == lois[0]:
                            yv = np.exp(r[:, 4]) if q == "lnmu" else r[:, 4]
                            axs[0].plot(r[:, 0], yv, "o", ms=3, color=col, label="Z %d mesure" % z)
                            yp = np.exp(r[:, 3]) if q == "lnmu" else r[:, 3]
                            axs[0].plot(r[:, 0], yp, "-", color=col, lw=0.8)
                        axs[1].plot(r[:, 0], r[:, 1], linestyle=ls, color=col, lw=0.9, label="Z %d %s" % (z, loi))
                axs[0].set_xscale("log")
                axs[1].set_xscale("log")
                axs[0].set_title("bord %s : %s mesure (points) et predit %s (traits)" % (bord, q, lois[0]))
                axs[1].set_title("erreur prediction - mesure (%s)" % ("%" if q != "mres_sres" else "absolue"))
                for ax in axs:
                    ax.set_xlabel("eps (MeV/u)")
                    ax.grid(alpha=0.3)
                axs[1].axhline(0, color="k", lw=0.6)
                axs[0].legend(fontsize=7)
                axs[1].legend(fontsize=6, ncol=2)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
        etude_fin(base, Zs, pdf)
    ingredients(base, cfg, Zs)
    print("[extrap-z] ecrit %s et %s" % (os.path.join(base, "extrap_z.txt"), os.path.join(base, "etude_extrap_z.pdf")))


LOIS_FIN = ("L0", "L1")                                   # toutes les quantites de fin
LOIS_XFIN = ("L0", "L1", "L1ln", "L1inv", "L2q")          # position mediane de fin


def ingredients(base, cfg, Zs):
    """ingredients des Z caches pour le test B de la generation (etude_residu, cles z_caches et ingredients_caches),
    calcules sur les seuls Z gardes : mu(eps) par L1ln, mb/mu et sb/mu du corps par L1, x_fin mediane par L1inv ;
    x(eps) = integrale de eps_ref a eps de d eps / (W mu) (x = 0 a eps_ref, comme l'ancrage total)"""
    pf, pv, pz = (os.path.join(base, n) for n in ("mu_fin.txt", "vertex_cases.txt", "fin_z.txt"))
    if not (os.path.exists(pf) and os.path.exists(pv) and os.path.exists(pz)):
        print("[ingredients] mu_fin.txt, vertex_cases.txt ou fin_z.txt absent : pas d'ingredients")
        return
    if "W_eV" not in cfg or "eps_ref" not in cfg:
        print("[ingredients] W_eV ou eps_ref absent du cfg : pas d'ingredients")
        return
    W, er = float(cfg["W_eV"]), float(cfg["eps_ref"])
    NPROL = 15
    # prolongement de mu au-dela de la plage definie, cote vertex (cle prolongement) : puissance (loi de puissance en
    # eps) ; tables (forme du modele de etude_tables.py, F(Z, e) - F(Z, e0)) ; hybride (forme d'un Z plus leger mesure
    # la ou il existe, sinon tables)
    prol = cfg.get("prolongement", "puissance").split()[0]
    if prol not in ("puissance", "tables", "hybride"):
        sys.exit("prolongement doit valoir puissance, tables ou hybride")
    F_tab = None
    if prol != "puissance":
        pt = cfg.get("tables_modele", os.path.join(base, "tables_modele.txt")).split()[0]
        if not os.path.exists(pt):
            sys.exit("prolongement = %s : modele des tables absent (%s ; lancer etude_tables.py)" % (prol, pt))
        tm = np.atleast_2d(np.genfromtxt(pt, comments="#"))

        def F_tab(Z, e, tm=tm):
            u, v = np.log(Z / 47.0), np.log(e / 0.5)
            return float(sum(c * u ** int(i) * v ** int(j) for i, j, c in tm))
    print("[ingredients] prolongement de mu cote vertex : %s%s" %
          (prol, "" if prol == "puissance" else " (modele %s)" % pt))
    # marge du prolongement cote vertex des Z etiquetes : jusqu'a marge x KE/A maximum du Z dans les donnees
    marge = float(cfg.get("prolongement_marge", "1.1").split()[0])
    kmax = {}
    pc = os.path.join(base, "couverture.txt")
    if os.path.exists(pc):
        cv = np.atleast_2d(np.genfromtxt(pc, comments="#"))   # Z N A_moy keA_min keA_5 keA_95 keA_max ...
        kmax = {int(r[0]): r[6] for r in cv}
    GI = np.geomspace(1e-8, 3.0, 500)
    mf = np.genfromtxt(pf, comments="#")            # Z x eps mu nmu
    vc = np.genfromtxt(pv, comments="#")            # Z x eps nmu rn sres rn_corps mres_corps sres_corps
    fz = np.atleast_2d(np.genfromtxt(pz, comments="#"))
    nmin_pt = int(float(cfg.get("n_min_pt", "50").split()[0]))
    lnmu, lnmu_m, nmu, mb, sb = [], [], [], [], []
    ecart_x = []
    for Z in Zs:
        b = mf[mf[:, 0] == Z]
        ok = (b[:, 4] >= NMIN) & (b[:, 3] > 0) & (b[:, 2] > 0)
        lnmu.append(sur_grille(b[ok, 2], np.log(b[ok, 3]), GI))
        okm = (b[:, 4] >= nmin_pt) & (b[:, 3] > 0) & (b[:, 2] > 0)   # controle B0 : seuil du generateur (n_min_pt)
        lnmu_m.append(sur_grille(b[okm, 2], np.log(b[okm, 3]), GI))
        nmu.append(sur_grille(b[ok, 2], b[ok, 4], GI))
        v = vc[vc[:, 0] == Z]
        mu_v = np.interp(v[:, 1], b[:, 1], b[:, 3])
        okv = (v[:, 6] >= NMIN) & np.isfinite(v[:, 8]) & (mu_v > 0) & (v[:, 2] > 0)
        mb.append(sur_grille(v[okv, 2], v[okv, 7] / mu_v[okv], GI))
        sb.append(sur_grille(v[okv, 2], v[okv, 8] / mu_v[okv], GI))
        # controle de la conversion eps -> x sur le Z mesure : x reconstruit depuis mu(eps) contre x mesure
        xr = x_de_eps(GI, lnmu[-1], W, er)
        xm = sur_grille(b[ok, 2], b[ok, 1], GI)
        m = np.isfinite(xr) & np.isfinite(xm) & (GI >= 1e-3)
        if m.any():
            A = fz[fz[:, 0] == Z, 2]
            ecart_x.append(np.abs(xr[m] - xm[m]).max() * 10.0 * (A[0] if A.size else 1.0))
    lnmu, nmu, mb, sb = (np.array(a) for a in (lnmu, nmu, mb, sb))
    if ecart_x:
        print("[ingredients] controle eps -> x sur les Z mesures (eps >= 1e-3) : ecart max |x reconstruit - x mesure| "
              "median %.3f mm, max %.3f mm" % (np.median(ecart_x), np.max(ecart_x)))
    cach = np.concatenate([Zs[:nc] if sens > 0 else Zs[-nc:] for bord, nc, sens in BORDS])
    gard = np.setdiff1d(Zs, cach)
    # x_fin mediane, L1inv sur les Z gardes
    zf, xfm, etf, Nf = fz[:, 0].astype(int), fz[:, 3], fz[:, 10], fz[:, 1]
    eef = 1.2533 * etf / np.sqrt(Nf) / (10.0 * fz[:, 2])
    mg = np.isin(zf, gard)
    # deux jeux : "extrapoles" (lois sur les Z gardes, test B) et "mesures" (valeurs du Z cache lui-meme, controle B0 :
    # meme generation, seuls les ingredients changent)
    # troisieme jeu, "etiquetes" : profil moyen mesure de chaque Z etiquete, prolonge cote vertex comme ci-dessous,
    # pour les cibles dont le KE/A depasse la plage ou leur propre profil moyen est defini (etude_residu, cle
    # prolongement_mu)
    # quatrieme jeu, "hors" (cle z_hors) : Z hors de l'ensemble etiquete (sans profil moyen), ingredients extrapoles
    # depuis TOUS les Z etiquetes (chemin de production pour Z = 30 ...) ; prolongement cote vertex jusqu'a
    # eps_max_hors (MeV/u, defaut 2.0), faute de KE/A maximum connu
    z_hors = [int(round(float(v))) for v in cfg.get("z_hors", "").split(",") if v.strip()]
    eps_max_hors = float(cfg.get("eps_max_hors", "2.0").split()[0])
    lignes = {"extrapoles": [], "mesures": [], "etiquetes": [], "hors": []}
    print("[ingredients] Z caches (lois sur les %d Z gardes) : plage de eps, x_fin mediane predite (mesuree)" % gard.size)
    paires = [(z, j) for z in cach for j in ("extrapoles", "mesures")] + [(z, "etiquetes") for z in Zs]
    for z in z_hors:
        if z in Zs:
            print("[ingredients] z_hors : Z %d a un profil moyen mesure, ignore (Z etiquete)" % z)
        else:
            paires.append((z, "hors"))
    if z_hors:
        print("[ingredients] Z hors de l'ensemble etiquete (lois sur les %d Z etiquetes) : %s" %
              (Zs.size, ", ".join(str(z) for z, j in paires if j == "hors")))
    if True:
        for z, jeu in paires:
            i = list(Zs).index(z) if jeu != "hors" else -1
            mes = xfm[zf == z]
            if jeu == "hors":
                lp = predit_vec("L1ln", lnmu, nmu, Zs, Zs, z, GI)
                bp = predit_vec("L1", mb, nmu, Zs, Zs, z, GI)
                sp = predit_vec("L1", sb, nmu, Zs, Zs, z, GI)
                xf = pred_fin("L1inv", zf, xfm, eef, z)
            elif jeu == "extrapoles":
                lp = predit_vec("L1ln", lnmu, nmu, Zs, gard, z, GI)
                bp = predit_vec("L1", mb, nmu, Zs, gard, z, GI)
                sp = predit_vec("L1", sb, nmu, Zs, gard, z, GI)
                xf = pred_fin("L1inv", zf[mg], xfm[mg], eef[mg], z)
            else:
                lp, bp, sp = np.array(lnmu_m[i]), mb[i].copy(), sb[i].copy()
                xf = mes[0] if mes.size else np.nan
            # plage contigue autour de eps_ref ou mu est defini
            j0 = int(np.argmin(np.abs(GI - er)))
            if not np.isfinite(lp[j0]) or not np.isfinite(xf):
                print("[ingredients] Z %d (%s) : mu non defini a eps_ref ou x_fin absente, ignore" % (z, jeu))
                continue
            lo, hi = j0, j0
            while lo > 0 and np.isfinite(lp[lo - 1]):
                lo -= 1
            while hi + 1 < GI.size and np.isfinite(lp[hi + 1]):
                hi += 1
            # au-dela de la plage definie cote vertex, jusqu'a prolongement_marge (defaut 1.1) fois le KE/A maximum du
            # Z (couverture.txt), eps_max_hors pour les Z hors : ln mu prolonge pas a pas ; prolongement = puissance :
            # lineaire en ln eps (pente des NPROL derniers points) ; hybride : accroissement de ln mu du Z mesure plus
            # leger le plus proche (a 6 Z au plus) defini a ce eps, sinon du modele des tables (F_tab) ; tables : modele
            # des tables seulement ; mb/mu et sb/mu constants. (Les tables de generation ne gardent que la partie
            # couverte par la grille fine du profil moyen du Z, voir prolonger_mu dans src/etude_recomb.cpp.)
            h_loi = hi
            nD = nT = 0
            lim = eps_max_hors if jeu == "hors" else (marge * kmax[z] if z in kmax else 0.0)
            if lim > GI[hi]:
                a = np.polyfit(np.log(GI[hi - NPROL + 1:hi + 1]), lp[hi - NPROL + 1:hi + 1], 1)
                # Z plus legers dont la forme peut servir (hybride) : Z gardes seulement pour les ingredients
                # extrapoles (pas de fuite des Z caches), tous les Z mesures pour le controle B0
                legers = [k for k in range(len(Zs)) if Zs[k] < z and z - Zs[k] <= 6 and
                          (jeu != "extrapoles" or Zs[k] in gard)]
                legers.sort(key=lambda k: z - Zs[k])
                while hi + 1 < GI.size and GI[hi] < lim:
                    hi += 1
                    if prol == "puissance":
                        lp[hi] = np.polyval(a, np.log(GI[hi]))
                    else:
                        d = np.nan
                        if prol == "hybride":
                            for k in legers:
                                if np.isfinite(lnmu[k][hi]) and np.isfinite(lnmu[k][hi - 1]):
                                    d = lnmu[k][hi] - lnmu[k][hi - 1]
                                    nD += 1
                                    break
                        if not np.isfinite(d):
                            d = F_tab(z, GI[hi]) - F_tab(z, GI[hi - 1])
                            nT += 1
                        lp[hi] = lp[hi - 1] + d
                    bp[hi], sp[hi] = bp[hi - 1], sp[hi - 1]
            sl = slice(lo, hi + 1)
            e, l = GI[sl], lp[sl]
            for arr in (bp, sp):                       # trous : valeur definie la plus proche
                a = arr[sl]
                okk = np.isfinite(a)
                idx = np.arange(a.size)
                a[~okk] = np.interp(idx[~okk], idx[okk], a[okk]) if okk.any() else np.nan
                arr[sl] = a
            x = x_de_eps(e, l, W, er)
            lignes[jeu].append("F %d %.8f\n" % (z, xf))
            lignes[jeu].append("E %d %.6e\n" % (z, GI[h_loi]))
            for j in range(e.size):
                lignes[jeu].append("P %d %.6e %.8f %.6e %.6e %.6e\n" % (z, e[j], x[j], np.exp(l[j]), bp[sl][j],
                                                                       sp[sl][j]))
            if jeu == "etiquetes":
                continue
            print("  Z %d %-10s : eps %.2e a %.3f MeV/u (defini jusqu'a %.3f, KE/A max du Z %.3f ; prolongement : "
                  "%d points par un Z plus leger, %d par les tables) ; x_fin %.6f cm/u "
                  "(mesure %.6f, ecart %+.3f mm)" % (z, jeu, e[0], e[-1], GI[h_loi], kmax.get(z, np.nan), nD, nT, xf,
                                                    mes[0] if mes.size else np.nan,
                                                    (xf - mes[0]) * 10.0 * fz[zf == z, 2][0] if mes.size else np.nan))
    for jeu, nomf, titre in (("extrapoles", "ingredients_caches.txt", "extrapoles, lois ajustees sur les seuls Z gardes"),
                             ("mesures", "ingredients_mesures.txt", "mesures sur les Z caches eux-memes (controle B0)"),
                             ("etiquetes", "prolongement_etiquetes.txt", "profil moyen de chaque Z etiquete, prolonge "
                              "cote vertex (cle prolongement_mu de etude_residu)"),
                             ("hors", "ingredients_hors.txt", "Z hors de l'ensemble etiquete (cle z_hors), lois "
                              "ajustees sur tous les Z etiquetes")):
        if jeu == "hors" and not lignes["hors"]:
            continue
        p = os.path.join(base, nomf)
        with open(p, "w") as f:
            f.write("# etape 11 : ingredients des Z caches, %s\n" % titre)
            f.write("# F Z x_fin_mediane(cm/u)\n# E Z eps_max defini (au-dela : mu prolonge en loi de puissance)\n"
                    "# P Z eps(MeV/u) x(cm/u) mu(e-/cm) mb/mu sb/mu\n")
            f.writelines(lignes[jeu])
        print("[ingredients] ecrit %s" % p)

def x_de_eps(e, lnmu, W, er):
    """x(eps) = integrale de eps_ref a eps de d eps / (W mu), trapezes en ln eps (x en cm/u, mu en e-/cm,
    W en eV) ; NaN la ou mu n'est pas defini"""
    x = np.full(e.size, np.nan)
    ok = np.isfinite(lnmu)
    if ok.sum() < 2:
        return x
    le = np.log(e[ok])
    g = e[ok] * 1e6 / (W * np.exp(lnmu[ok]))     # d x / d ln eps
    c = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(le))])
    x[ok] = c - np.interp(np.log(er), le, c)
    return x


def pred_fin(loi, zz, yy, ee, z):
    """poids 1/ee^2 ; sur les NV Z les plus proches : L0 moyenne, L1 lineaire en Z, L1ln lineaire en ln Z, L1inv
    lineaire en 1/Z ; L2q : quadratique en Z sur les NV + 2 Z les plus proches"""
    o = np.argsort(np.abs(zz - z))[:(NV + 2 if loi == "L2q" else NV)]
    w = 1.0 / ee[o] ** 2
    if loi == "L0":
        return (w * yy[o]).sum() / w.sum()
    if loi == "L1ln":
        return np.polyval(np.polyfit(np.log(zz[o]), yy[o], 1, w=np.sqrt(w)), np.log(z))
    if loi == "L1inv":
        return np.polyval(np.polyfit(1.0 / zz[o], yy[o], 1, w=np.sqrt(w)), 1.0 / z)
    if loi == "L2q":
        return np.polyval(np.polyfit(zz[o], yy[o], 2, w=np.sqrt(w)), z)
    return np.polyval(np.polyfit(zz[o], yy[o], 1, w=np.sqrt(w)), z)


def etude_fin(base, Zall, pdf):
    pz, pp = os.path.join(base, "fin_z.txt"), os.path.join(base, "fin_phase.txt")
    if not (os.path.exists(pz) and os.path.exists(pp)):
        print("[extrap-fin] fin_z.txt ou fin_phase.txt absent : position de fin non etudiee")
        return
    fz = np.atleast_2d(np.genfromtxt(pz, comments="#"))
    # Z N A_moy xfin_med xfin_med_mm q05 q16 q50 q84 q95 et rallonge pente erreur_pente keA_moy n_moy
    fp = np.atleast_2d(np.genfromtxt(pp, comments="#"))
    # Z case phase_min phase_max N q16 q50 q84 moy et
    Zs = fz[:, 0].astype(int)
    N, Am, et = fz[:, 1], fz[:, 2], fz[:, 10]
    mm = 10.0 * Am                                     # cm/u -> mm
    # quantite : (nom, valeur, erreur statistique, facteur d'affichage de l'erreur, unite)
    Qf = [("xfin_med", fz[:, 3], 1.2533 * et / np.sqrt(N) / mm, mm, "mm"),
          ("dend_et", et, et / np.sqrt(2.0 * N), np.ones_like(N), "mm"),
          ("dend_q05", fz[:, 5], 2.1 * et / np.sqrt(N), np.ones_like(N), "mm"),
          ("dend_q95", fz[:, 9], 2.1 * et / np.sqrt(N), np.ones_like(N), "mm"),
          ("rallonge", fz[:, 11], np.sqrt(np.maximum(fz[:, 11] * (1 - fz[:, 11]), 0.25 / N) / N), np.ones_like(N), ""),
          ("pente", fz[:, 12], fz[:, 13], np.ones_like(N), "mm/(MeV/u)")]
    nph = int(fp[:, 1].max()) + 1
    for b in range(nph):
        a = fp[fp[:, 1] == b]
        ia = {int(r[0]): r for r in a}
        moy = np.array([ia[z][8] if z in ia else np.nan for z in Zs])
        e = np.array([ia[z][9] if z in ia else np.nan for z in Zs])
        n = np.array([ia[z][4] if z in ia else np.nan for z in Zs])
        Qf.append(("ph%d_moy" % b, moy, e / np.sqrt(n), np.ones_like(N), "mm"))
        Qf.append(("ph%d_et" % b, e, e / np.sqrt(2.0 * n), np.ones_like(N), "mm"))
    lignes = []
    print("[extrap-fin] position de fin : erreur prediction - mesure (lois dans l'ordre indique) et erreur statistique de la "
          "mesure, par Z cache (lois ponderees, %d Z les plus proches ; L2q : %d)" % (NV, NV + 2))
    res = {}
    for bord, nc, sens in BORDS:
        cach = Zs[:nc] if sens > 0 else Zs[-nc:]
        gard = np.setdiff1d(Zs, cach)
        for nom, y, ey, fac, un in Qf:
            lois = LOIS_XFIN if nom == "xfin_med" else LOIS_FIN
            txt = []
            for z in cach:
                i = int(np.where(Zs == z)[0][0])
                m = np.isin(Zs, gard) & np.isfinite(y) & np.isfinite(ey) & (ey > 0)
                dist = int(np.abs(gard - z).min())
                s = []
                for loi in lois:
                    if m.sum() < NV + (2 if loi == "L2q" else 0) or not np.isfinite(y[i]):
                        s.append("-")
                        continue
                    p = pred_fin(loi, Zs[m], y[m], ey[m], z)
                    err = (p - y[i]) * fac[i]
                    st = ey[i] * fac[i]
                    lignes.append("%s %d %d %s %s %.5g %.5g %.5g\n" % (bord, z, dist, nom, loi, p * fac[i], err, st))
                    res[(bord, nom, loi, z)] = p
                    s.append("%+.3g" % err)
                txt.append("d=%d %s (stat %.2g)" % (dist, "/".join(s), ey[i] * fac[i]))
            print("  %-4s %-9s %-10s %s : %s" % (bord, nom, un, "/".join(lois), " | ".join(txt)))
    with open(os.path.join(base, "extrap_fin.txt"), "w") as f:
        f.write("# etape 11 : extrapolation en Z de la position de fin (Z caches aux bords) ; erreur = prediction - mesure, "
                "dans l'unite de la quantite (xfin_med : mm) ; stat = erreur statistique de la mesure\n")
        f.write("# colonnes : bord Z_cache distance quantite loi prediction erreur stat\n")
        f.writelines(lignes)
    # graphe : chaque quantite en fonction de Z, Z caches et predictions L1
    nq = len(Qf)
    nl = (nq + 3) // 4
    fig, axs = plt.subplots(nl, 4, figsize=(16, 3.2 * nl))
    axs = np.atleast_2d(axs)
    for k, (nom, y, ey, fac, un) in enumerate(Qf):
        ax = axs[k // 4, k % 4]
        yy = y * fac if nom != "xfin_med" else y * 1e4
        ee = ey * fac if nom != "xfin_med" else ey * 1e4
        ax.errorbar(Zs, yy, ee, fmt="o", ms=3, color="k", lw=0.8)
        for bord, nc, sens in BORDS:
            cach = Zs[:nc] if sens > 0 else Zs[-nc:]
            for loi, col in (("L0", "tab:blue"), ("L1", "tab:red"), ("L1ln", "tab:green"), ("L1inv", "tab:purple"),
                             ("L2q", "tab:orange")):
                pz = [(z, res[(bord, nom, loi, z)]) for z in cach if (bord, nom, loi, z) in res]
                if pz:
                    zz = np.array([a for a, b in pz])
                    pp_ = np.array([b for a, b in pz])
                    i = np.isin(Zs, zz)
                    f_ = fac[i] if nom != "xfin_med" else 1e4
                    ax.plot(zz, pp_ * f_, "x", color=col, ms=7, label=loi if bord == "bas" else None)
        ax.set_title(nom + (" (1e-4 cm/u)" if nom == "xfin_med" else (" (%s)" % un if un else "")), fontsize=9)
        ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=7)
    for k in range(nq, nl * 4):
        axs[k // 4, k % 4].axis("off")
    fig.suptitle("position de fin : mesure (points) et prediction des Z caches (croix)")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    print("[extrap-fin] ecrit %s" % os.path.join(base, "extrap_fin.txt"))


if __name__ == "__main__":
    main()
