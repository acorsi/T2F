#!/usr/bin/env python3
"""
view_noise.py : figures du diagnostic noise_check de ./table_profil (une page par Z).

Usage :
    python3 view_noise.py view_noise.cfg
(sans argument : view_noise.cfg dans le dossier courant)

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    noise_dir  = noise              dossier des fichiers noise_Z<Z>_*.txt (obligatoire)
    Z_list     =                    Z a afficher, separes par des virgules ; vide = tous ceux du dossier
    output     = view_noise.pdf     fichier PDF de sortie
    q_frac_min = 0.02               les rapports sigma / q ne sont traces que la ou q > q_frac_min x max(q)

Par Z :
  1. histogramme du decalage delta (mm), echelle log, avec +- un demi-pad et +- un pad ;
  2. delta (mm) en fonction de KE/A apparent ;
  3. histogramme de l'echelle g ;
  4. sigma / q le long de x : brut, apres realignement, residu (apres decalage et echelle) ;
  5. sigma du residu en fonction du niveau m_al, avec l'ajustement sigma^2 = a + b m + c m^2 ;
  6. correlation entre noeuds distants de lag : residu (tous, tiers de A, moities de trace) et ecarts bruts.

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

CFG_KEYS = {"noise_dir": None, "Z_list": "", "output": "view_noise.pdf", "q_frac_min": "0.02"}


def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[view_noise] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[view_noise] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[view_noise] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[view_noise] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[view_noise] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        cfg["q_frac_min"] = float(cfg["q_frac_min"])
        cfg["Z_list"] = [int(s) for s in cfg["Z_list"].split(",") if s.strip()]
    except ValueError as err:
        sys.exit("[view_noise] valeur illisible dans %s : %s" % (path, err))
    return cfg


def read_resume(path):
    res = {}
    with open(path) as g:
        for line in g:
            if line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            toks = v.split()
            if not toks:
                continue
            try:
                res[k.strip()] = float(toks[0])
            except ValueError:
                pass
    return res


def ratio(s, q, frac):
    out = np.full(len(q), np.nan)
    ok = q > frac * np.nanmax(q)
    out[ok] = s[ok] / q[ok]
    return out


def page(pdf, z, d, cfg):
    base = os.path.join(d, "noise_Z%d_" % z)
    R = read_resume(base + "resume.txt")
    X = np.loadtxt(base + "x.txt", ndmin=2)
    LV = np.loadtxt(base + "niveau.txt", ndmin=2)
    RH = np.loadtxt(base + "rho.txt", ndmin=2)
    P = np.loadtxt(base + "profils.txt", ndmin=2)
    pad = np.nan
    # taille de pad : relue dans la ligne de commentaire du resume
    with open(base + "resume.txt") as g:
        for line in g:
            m = re.search(r"frac_delta_sup_pad = \S+\s+\(\|delta\| > ([0-9.eE+-]+) mm\)", line)
            if m:
                pad = float(m.group(1))
    ok = P[:, 3] > 0
    dmm, keA, A, gsc, edge = P[ok, 7], P[ok, 1], P[ok, 0], P[ok, 8], P[ok, 4] > 0

    fig, ax = plt.subplots(3, 2, figsize=(13, 12.5))
    fig.suptitle("noise_check Z = %d : %d profils (%d ajustes, %d au bord du balayage)"
                 % (z, R.get("n_profils", 0), R.get("n_ajustes", 0), R.get("n_bord", 0)), fontsize=11)

    a = ax[0, 0]
    lim = max(np.nanmax(np.abs(dmm)), pad if np.isfinite(pad) else 0.0) * 1.05
    a.hist(dmm, bins=np.linspace(-lim, lim, 121), color="C0", histtype="stepfilled", alpha=0.6)
    a.set_yscale("log")
    if np.isfinite(pad):
        for v, ls in ((0.5 * pad, "--"), (pad, "-")):
            a.axvline(v, color="C3", ls=ls, lw=0.8)
            a.axvline(-v, color="C3", ls=ls, lw=0.8)
    a.set_xlabel("decalage delta (mm)"); a.set_ylabel("profils")
    a.set_title("sigma robuste %.3g mm ; |delta| > demi-pad : %.2f %%, > pad : %.2f %%"
                % (R.get("delta_mm_sigma_robuste", np.nan), 100 * R.get("frac_delta_sup_demi_pad", np.nan),
                   100 * R.get("frac_delta_sup_pad", np.nan)), fontsize=9)

    a = ax[0, 1]
    a.plot(keA[~edge], dmm[~edge], ".", ms=1.5, alpha=0.3, color="C0", label="ajuste")
    if edge.any():
        a.plot(keA[edge], dmm[edge], "x", ms=4, color="C3", label="bord du balayage")
    a.set_xlabel("KE/A apparent (MeV/u)"); a.set_ylabel("delta (mm)")
    a.set_title("corr(delta, KE/A) = %.3f ; corr(delta, A) = %.3f ; corr(delta, g) = %.3f"
                % (R.get("corr_delta_keA", np.nan), R.get("corr_delta_A", np.nan), R.get("corr_delta_g", np.nan)),
                fontsize=9)
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.hist(gsc, bins=80, color="C2", histtype="stepfilled", alpha=0.6)
    a.set_xlabel("echelle g (corps de la trace)"); a.set_ylabel("profils")
    a.set_title("moyenne %.4g, ecart-type %.3g, sigma robuste %.3g"
                % (R.get("g_moyenne", np.nan), R.get("g_ecart_type", np.nan), R.get("g_sigma_robuste", np.nan)), fontsize=9)

    a = ax[1, 1]
    x, q_raw, s_raw, m_al, s_al, s_res, body = X[:, 0], X[:, 2], X[:, 3], X[:, 5], X[:, 6], X[:, 8], X[:, 11] > 0
    f = cfg["q_frac_min"]
    a.plot(x, ratio(s_raw, q_raw, f), "C0-", label="brut : sigma / q_moy")
    a.plot(x, ratio(s_al, m_al, f), "C1-", label="realigne : sigma_al / m_al")
    a.plot(x, ratio(s_res, m_al, f), "C3-", label="residu : sigma_res / m_al")
    if body.any():
        a.axvspan(x[body].min(), x[body].max(), color="0.9", zorder=0, label="corps de la trace")
    a.axvline(0.0, color="k", lw=0.8)
    a.set_xlabel("x (cm/u), 0 = ancrage"); a.set_ylabel("rapport")
    a.set_ylim(bottom=0.0)
    a.legend(fontsize=8)
    a.set_title("corps : sigma/q brut %.3g, realigne %.3g, residu %.3g"
                % (R.get("corps_sigma_sur_q_brut", np.nan), R.get("corps_sigma_sur_q_realigne", np.nan),
                   R.get("corps_sigma_sur_q_residu", np.nan)), fontsize=9)

    a = ax[2, 0]
    good = (LV[:, 3] > 50) & np.isfinite(LV[:, 2]) & np.isfinite(LV[:, 4])
    m, sr = LV[good, 2], LV[good, 4]
    a.plot(m, sr, "o", color="C3", label="sigma du residu")
    if good.sum() >= 3:
        c2, c1, c0 = np.polyfit(m, sr ** 2, 2)
        mm = np.linspace(0, m.max(), 200)
        a.plot(mm, np.sqrt(np.clip(c0 + c1 * mm + c2 * mm ** 2, 0, None)), "k--", lw=1,
               label="sigma^2 = a + b m + c m^2\na = %.3g, b = %.3g, c = %.3g" % (c0, c1, c2))
    a.set_xlabel("niveau m_al (e-/cm)"); a.set_ylabel("sigma du residu (e-/cm)")
    a.set_ylim(bottom=0.0)
    a.legend(fontsize=8)

    a = ax[2, 1]
    lag = RH[:, 0]
    a.plot(lag, RH[:, 2], "o-", color="C3", lw=2, label="residu, tous")
    a.plot(lag, RH[:, 3], "s--", color="0.4", label="ecarts bruts q - q_moy")
    for k, (c, lab) in enumerate((("C0", "A tiers 1"), ("C1", "A tiers 2"), ("C2", "A tiers 3"))):
        a.plot(lag, RH[:, 4 + k], ":", color=c, label="residu, " + lab)
    a.plot(lag, RH[:, 7], "-.", color="C4", label="residu, cote ancrage")
    a.plot(lag, RH[:, 8], "-.", color="C5", label="residu, cote vertex")
    a.axhline(0.0, color="k", lw=0.8)
    a.set_xlabel("ecart (noeuds)"); a.set_ylabel("correlation")
    a.set_title("rho(1) residu = %.3f ; brut = %.3f" % (R.get("rho1_residu", np.nan), R.get("rho1_brut", np.nan)), fontsize=9)
    a.legend(fontsize=7)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "view_noise.cfg")
    d = cfg["noise_dir"]
    if not os.path.isdir(d):
        sys.exit("[view_noise] dossier introuvable : %s" % d)
    found = {}
    for p in glob.glob(os.path.join(d, "noise_Z*_resume.txt")):
        m = re.search(r"noise_Z(\d+)_resume\.txt$", p)
        if m:
            found[int(m.group(1))] = p
    zs = sorted(found) if not cfg["Z_list"] else [z for z in cfg["Z_list"] if z in found]
    missing = [z for z in cfg["Z_list"] if z not in found]
    if missing:
        print("[view_noise] pas de diagnostic pour Z = %s dans %s" % (missing, d))
    if not zs:
        sys.exit("[view_noise] aucun diagnostic a afficher")
    with PdfPages(cfg["output"]) as pdf:
        for z in zs:
            page(pdf, z, d, cfg)
    print("[view_noise] %d page(s) -> %s" % (len(zs), cfg["output"]))


if __name__ == "__main__":
    main()
