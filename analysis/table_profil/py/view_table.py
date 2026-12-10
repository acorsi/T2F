#!/usr/bin/env python3
"""
view_table.py : visualisation des tables de profils (formats 3 et 4) ecrites par ./table_profil (tache build_table).

Usage :
    python3 view_table.py view_table.cfg
(sans argument : view_table.cfg dans le dossier courant)

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    tables_dir   = tables            dossier des profil_Z<Z>.dat (obligatoire)
    Z_list       =                   Z a afficher, separes par des virgules ; vide = tous ceux du dossier
    compare_dirs =                   autres dossiers de tables a superposer, separes par des virgules ;
                                     vide = pas de comparaison
    output       = view_table.pdf    fichier PDF de sortie (une page par Z)
    q_frac_min   = 0.02              sigma_loc / q_moy n'est trace que la ou q_moy > q_frac_min x max(q_moy)

Par Z :
  - q_moy +- sigma_loc en fonction de x, avec l'ancrage (x = 0), la fin des profils generes (x_fin) et la zone
    extrapolee (n = 0, en gris) ;
  - n en fonction de x (echelle log) et le seuil n_min_pt ;
  - sigma_loc / q_moy ;
  - correlation du bruit local entre noeuds : mesure reco, mesure sur les profils generes, parametre d'entree et
    filtre ; parametres de decalage, d'echelle et de calibration ;
  - avec compare_dirs : q_moy et sigma_loc / q_moy de chaque dossier, en fonction de x - x_demi, ou x_demi est le
    point ou q_moy franchit la moitie de son maximum cote fin de trace.

Necessite numpy et matplotlib.
"""
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

CFG_KEYS = {"tables_dir": None, "Z_list": "", "compare_dirs": "", "output": "view_table.pdf", "q_frac_min": "0.02"}


def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[view_table] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[view_table] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[view_table] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[view_table] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[view_table] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        cfg["q_frac_min"] = float(cfg["q_frac_min"])
        cfg["Z_list"] = [int(s) for s in cfg["Z_list"].split(",") if s.strip()]
    except ValueError as err:
        sys.exit("[view_table] valeur illisible dans %s : %s" % (path, err))
    cfg["compare_dirs"] = [s.strip() for s in cfg["compare_dirs"].split(",") if s.strip()]
    return cfg


NUM = re.compile(r"(\w+) = ([-+0-9.eE]+|nan|inf|-inf)(?=\s|$)")


def numbers_after(line, key):
    """liste des nombres qui suivent 'key =' sur la ligne"""
    m = re.search(r"\b%s =((?:\s+[-+0-9.eE]+|\s+nan)+)" % key, line)
    return np.array([float(t) for t in m.group(1).split()]) if m else None


def read_table(path):
    """renvoie (en-tete : dict, donnees : tableau (n_points, 4)).
    Les lignes 'mesure_reco :' et 'mesure_generee :' vont dans hdr['reco'] et hdr['gen'] ; les autres paires
    cle = nombre dans hdr (la derniere occurrence l'emporte : les parametres de generation)."""
    hdr = {"reco": {}, "gen": {}}
    with open(path) as g:
        for line in g:
            if not line.startswith("#"):
                break
            body = line[1:].strip()
            m = re.match(r"origine = (\S+)", body)
            if m:
                hdr["origine"] = m.group(1)
            m = re.match(r"voisins :(.*)", body)
            if m:
                hdr["voisins"] = m.group(1).strip()
            sub = None
            if body.startswith("mesure_reco"):
                sub = hdr["reco"]
            elif body.startswith("mesure_generee"):
                sub = hdr["gen"]
            if sub is not None:
                for k, v in NUM.findall(body):
                    sub[k] = float(v)
                sub["rho"] = numbers_after(body, "rho")
                continue
            vec_key = [key for key in ("rho_entree", "rho_filtre", "h") if body.startswith(key + " =")]
            if vec_key:
                hdr[vec_key[0]] = numbers_after(body, vec_key[0])
                continue
            for k, v in NUM.findall(body):
                try:
                    hdr[k] = float(v)
                except ValueError:
                    pass
    if int(hdr.get("format", 0)) not in (3, 4):
        sys.exit("[view_table] %s : format %s, format 3 ou 4 attendu" % (path, hdr.get("format")))
    data = np.loadtxt(path, comments="#", ndmin=2)
    return hdr, data


def x_half(x, q):
    """point ou q franchit la moitie de son maximum en montant depuis la fin de trace (interpolation lineaire)"""
    top = q.max()
    if top <= 0:
        return np.nan
    j = int(np.nonzero(q >= 0.5 * top)[0][0])
    if j == 0:
        return x[0]
    return x[j - 1] + (0.5 * top - q[j - 1]) / (q[j] - q[j - 1]) * (x[j] - x[j - 1])


def sigma_over_q(q, s, frac):
    out = np.full(len(q), np.nan)
    ok = q > frac * q.max()
    out[ok] = s[ok] / q[ok]
    return out


def page(pdf, z, path, cfg, others):
    hdr, d = read_table(path)
    x, n, q, s = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    meas = n > 0
    x_data = hdr.get("x_max_donnees", np.nan)

    nrow = 3 if others else 2
    fig, ax = plt.subplots(nrow, 2, figsize=(13, 4.0 * nrow))
    ax = np.atleast_2d(ax)

    x_fin = hdr.get("x_fin", np.nan)

    def zones(a):
        a.axvline(0.0, color="k", lw=0.8)
        if np.isfinite(x_fin):
            a.axvline(x_fin, color="C3", ls=":", lw=1.0)
        if np.isfinite(x_data) and x[-1] > x_data:
            a.axvspan(x_data, x[-1], color="0.85", zorder=0)

    a = ax[0, 0]
    a.fill_between(x, q - s, q + s, color="C0", alpha=0.25, label="q_moy +- sigma_loc")
    a.plot(x, q, "C0-", lw=1.2, label="q_moy")
    zones(a)
    a.set_xlabel("x = r/A (cm/u), 0 = ancrage ; pointilles rouges : x_fin ; gris : extrapole"); a.set_ylabel("e-/cm")
    a.set_title("Z = %d (%s) : %d profils, A_moy = %.1f, KE/A app. %.3f-%.3f MeV/u"
                % (z, hdr.get("origine", "mesure"), hdr.get("n_profils", 0), hdr.get("A_moy", 0),
                   hdr.get("KEsurA_min", np.nan), hdr.get("KEsurA_max", np.nan)), fontsize=10)
    a.legend(fontsize=8, loc="upper left")

    a = ax[0, 1]
    if meas.any():
        a.semilogy(x[meas], n[meas], "C1.-", ms=3)
        if "n_min_pt" in hdr:
            a.axhline(hdr["n_min_pt"], color="C3", ls="--", lw=0.8, label="n_min_pt")
        a.legend(fontsize=8)
    else:
        a.text(0.5, 0.5, "table synthetisee (complete_tables)\nvoisins : %s" % hdr.get("voisins", "?"),
               transform=a.transAxes, ha="center", va="center", fontsize=9)
    zones(a)
    a.set_xlabel("x (cm/u)"); a.set_ylabel("n (profils par point)")

    a = ax[1, 0]
    a.plot(x, sigma_over_q(q, s, cfg["q_frac_min"]), "C0-")
    zones(a)
    a.set_xlabel("x (cm/u)"); a.set_ylabel("sigma_loc / q_moy")
    a.set_ylim(bottom=0.0)

    a = ax[1, 1]
    for lab, vec, sty in (("mesure reco", hdr["reco"].get("rho"), "ko-"),
                          ("mesure generee", hdr["gen"].get("rho"), "C3s--"),
                          ("entree", hdr.get("rho_entree"), "C0^:"),
                          ("filtre", hdr.get("rho_filtre"), "C2v:")):
        if vec is not None and len(vec):
            a.plot(np.arange(1, len(vec) + 1), vec, sty, ms=4, lw=1.0, label=lab)
    a.axhline(0.0, color="0.6", lw=0.6)
    a.set_xlabel("ecart entre noeuds k"); a.set_ylabel("correlation du bruit local")
    a.legend(fontsize=8, loc="lower left")
    r, gnr = hdr["reco"], hdr["gen"]
    txt = ("delta_sigma_mm : entree %.3g, reco %.3g, generee %.3g\n"
           "g_sigma : entree %.3g, reco %.3g, generee %.3g\n"
           "corr_delta_g : entree %.3g, reco %.3g, generee %.3g\n"
           "calibration : iteration %d sur %d ; fermeture q_moy %.2g, sigma_loc %.2g\n"
           "plancher delta %.3g mm, g %.3g ; gain delta %.3g, g %.3g\n"
           "noeuds par profil : reco %.2f, generee %.2f ; zeros en fin : reco %.2f, generee %.2f"
           % (hdr.get("delta_sigma_mm", np.nan), r.get("delta_sigma_mm", np.nan), gnr.get("delta_sigma_mm", np.nan),
              hdr.get("g_sigma", np.nan), r.get("g_sigma", np.nan), gnr.get("g_sigma", np.nan),
              hdr.get("corr_delta_g", np.nan), r.get("corr_delta_g", np.nan), gnr.get("corr_delta_g", np.nan),
              int(hdr.get("calibration_iteration_retenue", -1)), int(hdr.get("calib_iter", -1)),
              hdr.get("fermeture_rms_q_moy", np.nan), hdr.get("fermeture_rms_sigma_loc", np.nan),
              hdr.get("plancher_delta_mm", np.nan), hdr.get("plancher_g", np.nan),
              hdr.get("gain_delta", np.nan), hdr.get("gain_g", np.nan),
              hdr.get("reco_noeuds_par_profil", np.nan), hdr.get("generee_noeuds_par_profil", np.nan),
              hdr.get("reco_zeros_fin", np.nan), hdr.get("generee_zeros_fin", np.nan)))
    a.text(0.98, 0.97, txt, transform=a.transAxes, ha="right", va="top", fontsize=7,
           bbox=dict(boxstyle="round", fc="white", ec="0.7"))

    if others:
        a0, a1 = ax[2, 0], ax[2, 1]
        for lab, (h2, d2) in [(cfg["tables_dir"], (hdr, d))] + others:
            x2, q2, s2 = d2[:, 0], d2[:, 2], d2[:, 3]
            xh = x_half(x2, q2)
            leg = "%s (eps_ref = %g)" % (os.path.basename(os.path.normpath(lab)), h2.get("eps_ref", np.nan))
            a0.plot(x2 - xh, q2, "-", lw=1.0, label=leg)
            a1.plot(x2 - xh, sigma_over_q(q2, s2, cfg["q_frac_min"]), "-", lw=1.0, label=leg)
        a0.set_xlabel("x - x_demi (cm/u)"); a0.set_ylabel("q_moy (e-/cm)")
        a1.set_xlabel("x - x_demi (cm/u)"); a1.set_ylabel("sigma_loc / q_moy")
        a1.set_ylim(bottom=0.0)
        a0.set_title("comparaison, alignee sur la mi-hauteur de la chute", fontsize=9)
        a0.legend(fontsize=7); a1.legend(fontsize=7)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "view_table.cfg")
    if not os.path.isdir(cfg["tables_dir"]):
        sys.exit("[view_table] dossier introuvable : %s" % cfg["tables_dir"])
    for dd in cfg["compare_dirs"]:
        if not os.path.isdir(dd):
            sys.exit("[view_table] dossier de comparaison introuvable : %s" % dd)
    files = {}
    for p in glob.glob(os.path.join(cfg["tables_dir"], "profil_Z*.dat")):
        m = re.search(r"profil_Z(\d+)\.dat$", p)
        if m:
            files[int(m.group(1))] = p
    zs = sorted(files) if not cfg["Z_list"] else [z for z in cfg["Z_list"] if z in files]
    missing = [z for z in cfg["Z_list"] if z not in files]
    if missing:
        print("[view_table] pas de table pour Z = %s dans %s" % (missing, cfg["tables_dir"]))
    if not zs:
        sys.exit("[view_table] aucune table a afficher")
    with PdfPages(cfg["output"]) as pdf:
        for z in zs:
            others = []
            for dd in cfg["compare_dirs"]:
                p2 = os.path.join(dd, "profil_Z%d.dat" % z)
                if os.path.isfile(p2):
                    others.append((dd, read_table(p2)))
            page(pdf, z, files[z], cfg, others)
    print("[view_table] %d page(s) -> %s" % (len(zs), cfg["output"]))


if __name__ == "__main__":
    main()
