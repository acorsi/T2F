#!/usr/bin/env python3
# etude_gef.py : passage d'une population GEF au crible du domaine du generateur (niveau 1, sans generateur)
#
#   usage :  python3 etude_gef.py etude_gef.cfg
#
# Fichier GEF (une ligne par evenement) : Z1 A1 KE1 0 Z2 A2 KE2 0 nu1 nu2 angle
#   A apres emission des neutrons, KE en MeV, angle entre les fragments en rad.
# Directions : axe de fission isotrope (fragment 1), fragment 2 a l'angle du fichier, azimut tire autour de l'axe.
# Angles comme etude_angles / etude_select : inclinaison = atan2(|u_z|, sqrt(u_x^2 + u_y^2)) ;
#   coupure cible : refus si |u_y| / |u| < cos(theta_cible_max).
# KE/A de GEF compare directement a eps = W Q / A (le PHD n'est pas retire des traces).
#
# Aucun profil n'est calcule : on verifie seulement que les fragments passent les filtres du generateur.
# Classement de chaque fragment (les deux fragments de chaque evenement ; le premier motif l'emporte) :
#   refus : Z hors [z_min_ext, z_max_ext] ; theta > theta_cible_max ; inclinaison > incl_max ;
#           KE/A < eps_ref (ancrage impossible) ; KE/A au-dela de la zone prolongee du Z (derniere ligne P)
#   accepte : Z mesure (profil moyen etiquete) ou extrapole (ingredients hors bornes) ;
#             vertex dans la zone definie (KE/A <= ligne E du Z) ou prolonge (au-dela, jusqu'a la derniere ligne P)
#
# Cles du .cfg :
#   gef_file          fichier GEF
#   gef_n_max         evenements lus (0 = tous)
#   seed              graine des directions
#   z_min_ext, z_max_ext   domaine en Z (extrapolation comprise)
#   incl_max, theta_cible_max, eps_ref
#   mesures_dir       dossier des mesures (output_dir/mesures de build_tables) : prolongement_etiquetes.txt (Z etiquetes) et ingredients_hors.txt
#   output_dir        dossier des sorties (gef_bilan.txt, etude_gef.pdf)
# Bilan par fragment et bilan par evenement (les tables servent aux deux fragments : un evenement n'est utilisable
# que si ses deux fragments sont acceptes).
import os
import sys
import numpy as np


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


def lire_ingredients(path):
    """Z -> (eps defini max (ligne E), eps max de la zone prolongee (derniere ligne P))"""
    e_def, e_max = {}, {}
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        for ligne in f:
            v = ligne.split()
            if not v or v[0].startswith("#"):
                continue
            if v[0] == "E":
                e_def[int(v[1])] = float(v[2])
            elif v[0] == "P":
                z, e = int(v[1]), float(v[2])
                e_max[z] = max(e_max.get(z, 0.0), e)
    return {z: (e_def[z], e_max.get(z, e_def[z])) for z in e_def}


def lire_gef(path, nmax):
    try:
        import pandas as pd
        d = pd.read_csv(path, sep=r"\s+", header=None, nrows=(nmax if nmax > 0 else None),
                        comment="#").to_numpy(dtype=float)
    except ImportError:
        d = np.loadtxt(path, max_rows=(nmax if nmax > 0 else None))
    if d.ndim != 2 or d.shape[1] < 11:
        raise SystemExit("[gef] format inattendu : %s colonnes (11 attendues)" % (d.shape,))
    return d


def directions(n, ang, rng):
    """u1 isotrope ; u2 a l'angle ang de u1, azimut uniforme autour de u1"""
    c = rng.uniform(-1.0, 1.0, n)
    ph = rng.uniform(0.0, 2.0 * np.pi, n)
    s = np.sqrt(1.0 - c * c)
    u1 = np.stack([s * np.cos(ph), s * np.sin(ph), c], axis=1)
    # base orthonormee (e1, e2) perpendiculaire a u1
    a = np.where(np.abs(u1[:, [0]]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    e1 = np.cross(u1, a)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(u1, e1)
    ps = rng.uniform(0.0, 2.0 * np.pi, n)
    u2 = (np.cos(ang)[:, None] * u1 + np.sin(ang)[:, None] *
          (np.cos(ps)[:, None] * e1 + np.sin(ps)[:, None] * e2))
    return u1, u2


def angles(u):
    uxy = np.sqrt(u[:, 0] ** 2 + u[:, 1] ** 2)
    incl = np.degrees(np.arctan2(np.abs(u[:, 2]), uxy))
    cy = np.abs(u[:, 1]) / np.linalg.norm(u, axis=1)
    return incl, cy


MOTIFS = ["Z hors domaine", "theta > max", "inclinaison > max", "ancrage impossible (KE/A < eps_ref)",
          "KE/A au-dela de la zone prolongee", "Z sans ingredients"]
ACC = ["mesure, vertex defini", "mesure, vertex prolonge", "extrapole, vertex defini", "extrapole, vertex prolonge"]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage : python3 etude_gef.py etude_gef.cfg")
    cfg = lire_cfg(sys.argv[1])
    g = lambda k, d=None: cfg[k].split()[0] if k in cfg else d
    nmax = int(g("gef_n_max", "0"))
    seed = int(g("seed", "12345"))
    zmin, zmax = int(g("z_min_ext", "30")), int(g("z_max_ext", "68"))
    incl_max, th_max = float(g("incl_max", "75")), float(g("theta_cible_max", "80"))
    eps_ref = float(g("eps_ref", "0.2"))
    e9 = g("mesures_dir")
    out = g("output_dir", ".")
    os.makedirs(out, exist_ok=True)

    mes = lire_ingredients(os.path.join(e9, "prolongement_etiquetes.txt"))
    ext = lire_ingredients(os.path.join(e9, "ingredients_hors.txt"))
    if not mes:
        raise SystemExit("[gef] aucun Z etiquete lu dans %s/prolongement_etiquetes.txt" % e9)
    print("[gef] Z etiquetes : %d (%d a %d) ; Z hors bornes avec ingredients : %s" %
          (len(mes), min(mes), max(mes), ", ".join(str(z) for z in sorted(ext)) or "aucun"))
    manq = [z for z in range(zmin, zmax + 1) if z not in mes and z not in ext]
    if manq:
        print("[gef] ATTENTION : Z du domaine sans ingredients (a ajouter a z_hors) : %s" %
              ", ".join(str(z) for z in manq))

    d = lire_gef(g("gef_file"), nmax)
    nev = d.shape[0]
    rng = np.random.default_rng(seed)
    u1, u2 = directions(nev, d[:, 10], rng)
    Z = np.concatenate([d[:, 0], d[:, 4]]).astype(int)
    A = np.concatenate([d[:, 1], d[:, 5]])
    KE = np.concatenate([d[:, 2], d[:, 6]])
    inc1, cy1 = angles(u1)
    inc2, cy2 = angles(u2)
    incl = np.concatenate([inc1, inc2])
    cy = np.concatenate([cy1, cy2])
    kea = KE / A
    N = Z.size
    print("[gef] %d evenements lus (%s), %d fragments ; somme Z min/max %d/%d ; angle moyen %.4f rad" %
          (nev, g("gef_file"), N, int((d[:, 0] + d[:, 4]).min()), int((d[:, 0] + d[:, 4]).max()), d[:, 10].mean()))

    # limites par fragment
    edef = np.full(N, np.nan)
    emax = np.full(N, np.nan)
    est_mes = np.zeros(N, bool)
    for z in np.unique(Z):
        s = Z == z
        if z in mes:
            edef[s], emax[s] = mes[z]
            est_mes[s] = True
        elif z in ext:
            edef[s], emax[s] = ext[z]

    cls = np.full(N, -1)                  # 0..5 : refus ; 10..13 : acceptes
    reste = np.ones(N, bool)
    conds = [(Z < zmin) | (Z > zmax), cy < np.cos(np.radians(th_max)), incl > incl_max, kea < eps_ref,
             kea > emax, ~np.isfinite(edef)]
    for k, c in enumerate(conds):
        m = reste & c
        cls[m] = k
        reste &= ~m
    pro = kea > edef
    cls[reste & est_mes & ~pro] = 10
    cls[reste & est_mes & pro] = 11
    cls[reste & ~est_mes & ~pro] = 12
    cls[reste & ~est_mes & pro] = 13

    def fr(m):
        p = m.sum() / N
        return 100.0 * p, 100.0 * np.sqrt(p * (1.0 - p) / N)

    lignes = []
    lignes.append("# etude_gef : %d evenements, %d fragments (les deux fragments de chaque evenement)" % (nev, N))
    lignes.append("# domaine : Z %d-%d, theta <= %g, inclinaison <= %g, KE/A >= %g ; directions isotropes (seed %d)"
                  % (zmin, zmax, th_max, incl_max, eps_ref, seed))
    lignes.append("# categorie  fraction(%)  erreur(%)  effectif")
    for k, nom in enumerate(MOTIFS):
        p, e = fr(cls == k)
        lignes.append("refus     %-40s %8.4f %8.4f %10d" % (nom, p, e, (cls == k).sum()))
    for k, nom in enumerate(ACC):
        p, e = fr(cls == 10 + k)
        lignes.append("accepte   %-40s %8.4f %8.4f %10d" % (nom, p, e, (cls == 10 + k).sum()))
    p, e = fr(cls >= 10)
    lignes.append("total accepte                                      %8.4f %8.4f %10d" % (p, e, (cls >= 10).sum()))
    # sans les coupures angulaires (population vue par le detecteur, si l'acceptance est filtree en amont)
    hors_ang = (cls != 1) & (cls != 2)
    na = hors_ang.sum()
    lignes.append("# parmi les fragments qui passent les coupures angulaires (%d) :" % na)
    for k in (0, 3, 4, 5):
        lignes.append("refus     %-40s %8.4f %10d" % (MOTIFS[k], 100.0 * (cls[hors_ang] == k).sum() / na,
                                                     (cls[hors_ang] == k).sum()))
    for k in range(4):
        lignes.append("accepte   %-40s %8.4f %10d" % (ACC[k], 100.0 * (cls[hors_ang] == 10 + k).sum() / na,
                                                     (cls[hors_ang] == 10 + k).sum()))
    lignes.append("")
    lignes.append("# par Z : Z N frac(%) statut eps_def eps_max KEA_q50 KEA_q99 refus_Z refus_theta refus_incl "
                  "refus_ancrage refus_prol prolonges(% des acceptes)")
    for z in np.unique(Z):
        s = Z == z
        n = s.sum()
        st = "mesure" if z in mes else ("extrapole" if z in ext else ("hors" if (z < zmin or z > zmax) else "SANS"))
        acc = s & (cls >= 10)
        prl = (s & ((cls == 11) | (cls == 13))).sum()
        lignes.append("%3d %9d %8.4f %-9s %7.3f %7.3f %7.3f %7.3f %8d %8d %8d %8d %8d %7.2f" %
                      (z, n, 100.0 * n / N, st, edef[s][0] if np.isfinite(edef[s][0]) else np.nan,
                       emax[s][0] if np.isfinite(emax[s][0]) else np.nan, np.median(kea[s]),
                       np.quantile(kea[s], 0.99), (s & (cls == 0)).sum(), (s & (cls == 1)).sum(),
                       (s & (cls == 2)).sum(), (s & (cls == 3)).sum(), (s & (cls == 4)).sum(),
                       100.0 * prl / acc.sum() if acc.sum() else np.nan))
    # bilan par evenement (les tables servent aux deux fragments) : fragment 1 = indices 0..nev-1, fragment 2 = nev..
    c1, c2 = cls[:nev], cls[nev:]
    a1, a2 = c1 >= 10, c2 >= 10
    x1 = (c1 == 11) | (c1 == 12) | (c1 == 13)          # chemin extrapole : Z extrapole ou vertex prolonge
    x2 = (c2 == 11) | (c2 == 12) | (c2 == 13)
    ok = a1 & a2
    mot = np.where(~a1, c1, np.where(~a2, c2, -1))      # motif du premier fragment refuse (fragment 1 d'abord)
    mot = np.where(~a1 & ~a2, np.minimum(c1, c2), mot)  # les deux refuses : premier motif dans l'ordre des motifs

    def bloc_ev(sel, titre):
        n = sel.sum()
        lignes.append("# evenements %s : %d" % (titre, n))
        if n == 0:
            return

        def ev(m, nom):
            q = (sel & m).sum() / n
            lignes.append("evenement %-46s %8.4f %8.4f %10d" % (nom, 100.0 * q, 100.0 * np.sqrt(q * (1 - q) / n),
                                                                 (sel & m).sum()))
        ev(ok, "deux fragments acceptes")
        ev(ok & ~x1 & ~x2, "  dont aucun chemin extrapole")
        ev(ok & (x1 ^ x2), "  dont un fragment par chemin extrapole")
        ev(ok & x1 & x2, "  dont deux fragments par chemin extrapole")
        ev(~ok, "refuse")
        ev(~a1 ^ ~a2, "  dont un seul fragment refuse")
        ev(~a1 & ~a2, "  dont les deux fragments refuses")
        for k, nom in enumerate(MOTIFS):
            ev(~ok & (mot == k), "  motif : " + nom)

    lignes.append("")
    lignes.append("# bilan par evenement : categorie  fraction(%)  erreur(%)  effectif")
    bloc_ev(np.ones(nev, bool), "tous")
    ang_ok = (c1 != 1) & (c1 != 2) & (c2 != 1) & (c2 != 2)
    bloc_ev(ang_ok, "dont les deux fragments passent les coupures angulaires")
    p = os.path.join(out, "gef_bilan.txt")
    with open(p, "w") as f:
        f.write("\n".join(lignes) + "\n")
    for l in lignes:
        if l and not l[0].isdigit() and not l.startswith(" ") and not l.startswith("# par Z") and \
                not l.startswith("# categorie"):
            print("[gef] " + l)
    print("[gef] ecrit %s" % p)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError:
        print("[gef] matplotlib absent : pas de PDF")
        return
    pp = os.path.join(out, "etude_gef.pdf")
    with PdfPages(pp) as pdf:
        fig, ax = plt.subplots(figsize=(10, 5))
        zs = np.arange(Z.min(), Z.max() + 1)
        for nom, m, col in (("mesure", np.isin(Z, list(mes)), "C0"), ("extrapole", np.isin(Z, list(ext)), "C1"),
                            ("refus Z / sans ingredients", ~np.isin(Z, list(mes) + list(ext)), "C3")):
            h = np.array([(m & (Z == z)).sum() for z in zs])
            ax.bar(zs, h / N, color=col, label=nom)
        ax.set_yscale("log")
        ax.set_xlabel("Z")
        ax.set_ylabel("fraction des fragments")
        ax.legend()
        ax.set_title("GEF : distribution en Z et statut")
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        sel = rng.choice(N, min(N, 200000), replace=False)
        ax.scatter(Z[sel] + rng.uniform(-0.3, 0.3, sel.size), kea[sel], s=1, alpha=0.2, color="k")
        for dct, col, nom in ((mes, "C0", "mesure"), (ext, "C1", "extrapole")):
            zz = sorted(dct)
            ax.plot(zz, [dct[z][0] for z in zz], "o-", color=col, label="%s : limite definie" % nom)
            ax.plot(zz, [dct[z][1] for z in zz], "s--", color=col, label="%s : fin de la zone prolongee" % nom)
        ax.axhline(eps_ref, color="C3", ls=":", label="eps_ref")
        ax.set_xlabel("Z")
        ax.set_ylabel("KE/A (MeV/u)")
        ax.legend(fontsize=8)
        ax.set_title("GEF : KE/A par Z (200k fragments) et limites du generateur")
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        se = rng.choice(nev, min(nev, 200000), replace=False)
        stat = np.where(~ok[se], 2, np.where(x1[se] | x2[se], 1, 0))
        for k, nom, col in ((0, "deux acceptes, aucun chemin extrapole", "C0"),
                            (1, "deux acceptes, au moins un chemin extrapole", "C1"), (2, "refuse", "C3")):
            m = stat == k
            ax.scatter(d[se[m], 0] + rng.uniform(-0.3, 0.3, m.sum()), d[se[m], 2] / d[se[m], 1], s=1, alpha=0.3,
                       color=col, label="%s (%.2f %%)" % (nom, 100.0 * m.mean()))
        ax.set_xlabel("Z du fragment 1 (premiere colonne du fichier)")
        ax.set_ylabel("KE/A du fragment 1 (MeV/u)")
        ax.legend(fontsize=8, markerscale=8)
        ax.set_title("GEF : statut de l'evenement (200k evenements)")
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        axs[0].hist(incl, bins=90, range=(0, 90), histtype="step", color="k")
        axs[0].axvline(incl_max, color="C3")
        axs[0].set_xlabel("inclinaison (deg)")
        axs[1].hist(np.degrees(np.arccos(np.clip(cy, 0, 1))), bins=90, range=(0, 90), histtype="step", color="k")
        axs[1].axvline(th_max, color="C3")
        axs[1].set_xlabel("theta par rapport a l'axe y (deg)")
        fig.suptitle("GEF, directions isotropes : coupures angulaires")
        pdf.savefig(fig)
        plt.close(fig)
    print("[gef] ecrit %s" % pp)


if __name__ == "__main__":
    main()
