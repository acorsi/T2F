#!/usr/bin/env python3
"""
angle_diag.py : les fluctuations des profils reconstruits dependent-elles de la geometrie de la trace ?

Tous les Z sont mis ensemble : chaque grandeur d'un profil est d'abord exprimee en ecart a sa moyenne sur les profils
du meme Z (on retire la dependance en Z), puis moyennee par tranche d'une variable d'angle. On ne decoupe jamais en Z
et en angle a la fois. Legers et lourds sont aussi separes (A du fragment < A du partenaire : leger).

Variables d'angle (direction u du fragment, vertex v, repere du fichier h5) :
  psi    = atan2(|ux|, |uy|) en degres, dans [0, 90] : azimut dans le plan des pads par rapport aux rangees (axe y) ;
  phase  = ((v_x - phase_origine_cm) mod pad_pitch_cm) / pad_pitch_cm, dans [0, 1[ : position du vertex en x par
           rapport au reseau des pads (une origine mal choisie decale seulement l'axe) ;
  incl   = atan(|uz| / racine(ux^2 + uy^2)) en degres : inclinaison par rapport au plan des pads (z = derive).
Fragment 0 : direction u0 ; fragment 1 : direction u1 (convention de reco_file.hpp : 0 = demi-plan y > y_plane).

Grandeurs par profil (avec la table de son Z ; decalage sh et echelle g ajustes comme fluct_diag.py ; residu
r_m = q_m - g q_moy(x_m - sh) ; s_m = sigma_loc de la table au noeud) :
  vtx2     : moyenne de (r_m / s_m)^2 aux noeuds 0 a 2, divisee par la meme moyenne sur le corps du profil ;
  vtx_e0   : r_0 / s_0 (biais au premier noeud) ;
  var_tab  : moyenne de (r_m / s_m)^2 sur le corps ;
  rho1, rho3 : autocorrelation du residu reduit dans le corps, ecart 1 et 3 noeuds ;
  zf       : nombre de noeuds nuls a la fin du profil ;
  fin_mm   : position du dernier noeud non nul par rapport a x_fin + sh (mm, en x : negatif = plus loin vers la fin
             de trace, trace plus longue) ;
  n_c1     : noeuds non nuls sous le seuil apres le dernier noeud >= q_thr (couronne 1 de la reco) ;
  fin_lit_mm : position du dernier noeud >= q_thr (dernier pad allume), meme convention que fin_mm ;
  delta_mm : decalage de la chute 10 A sh (mm), en valeur absolue d'ecart a la mediane du Z (|.|) ;
  g        : echelle d'amplitude.
Corps : noeuds 3 et suivants ou g q_moy >= 0.5 max, hors des 3 derniers noeuds (comme fluct_diag.py).

Usage (depuis le dossier table_profil) :
    python3 py/angle_diag.py py/angle_diag.cfg

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    reco_file         =             fichier h5 de reco_profil (obligatoire)
    table_dir         =             tables completes (obligatoire)
    Z_list            =             Z etudies (obligatoire) ; tables mesurees ou synthetisees
    n_events          = 0           evenements lus depuis le debut (0 = tous)
    n_max             = 5000        profils au plus par Z (les deux fragments d'un evenement peuvent etre pris)
    seed              = 12345
    pad_pitch_cm      = 0.515       pas des pads en x (5 mm + 0.15 mm d'inter-pad), dans l'unite de vertex (cm)
    seuil_pad_e       = 5000        seuil d'un pad (e-) ; ramene a un noeud : q_thr = seuil_pad_e x p / delta (e-/cm),
                                    un pad contenant ~ 1/p noeuds (partage de charge entre pads ignore)
    phase_origine_cm  = 0.2575      origine de la phase du vertex
    n_psi             = 9           tranches egales de psi sur [0, 90]
    n_phase           = 10          tranches egales de la phase sur [0, 1[
    n_incl            = 6           tranches de l'inclinaison (quantiles)
    output            = angle_diag  <output>.txt et <output>.pdf
    aberrants_dir     =             dossier des listes aberrants_Z<Z>.txt ; vide = aucune

Rapport : pour chaque variable d'angle et chaque population (tous, legers, lourds), une ligne par tranche : effectif
et ecart moyen a la moyenne du Z de chaque grandeur ; puis, par grandeur, le chi2 reduit de la constance en angle
(erreurs statistiques des moyennes) : ~1 = pas de dependance visible ; >> 1 = dependance a modeliser.
Puis, tous Z et tous profils ensemble (aucun decoupage croise) :
  - reduction a une variable : les dependances en inclinaison et en psi s'expliquent-elles par une seule variable
    geometrique ? p = delta cos(incl) / pas (longueur d'un noeud projetee sur le plan des pads, en pas ; ne depend que
    de l'inclinaison) ; p_y = delta |u_y| / pas (avance d'un noeud d'une rangee a l'autre). Modeles : f(p), f(p_y),
    f(incl) + g(psi) ; fonction lisse ajustee sur une moitie des profils, chi2 de constance du reste en inclinaison et
    en psi mesure sur l'autre moitie, compare a une reference (memes calculs sur des grandeurs melangees entre
    profils, qui donne le niveau du seul bruit de la fonction ajustee) ;
  - rho(k), k = 1..15, et distribution de la fin de trace (dernier noeud non nul, nombre de zeros) par tranche de p
    et de p_y ;
  - fin de profil (seuil d'un pad ramene a un noeud) : dernier pad allume, couronne 1, zeros de fin ;
  - recensement des motifs de fin apres le dernier noeud au-dessus du seuil ('0' nul, 'v' non nul) : frequences et
    couverture des motifs les plus frequents, tous et par tranche de p ;
  - dependance en A a l'interieur de chaque Z (A - moyenne des A du Z) : moyennes des deux moities et pente commune,
    pour chaque grandeur (sur un fichier de gen_from_table, les fragments sont apparies au hasard : le decoupage
    leger / lourd n'y a pas de sens, celui-ci si).

Necessite numpy, h5py, matplotlib, bank_test.py et adv_test.py (meme dossier).
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank_test as bt  # noqa: E402

CFG_KEYS = {"reco_file": None, "table_dir": None, "Z_list": None, "n_events": "0", "n_max": "5000", "seed": "12345",
            "pad_pitch_cm": "0.515", "phase_origine_cm": "0.2575", "n_psi": "9", "n_phase": "10", "n_incl": "6",
            "output": "angle_diag", "aberrants_dir": "", "seuil_pad_e": "5000"}
QTY = ["vtx2", "vtx_e0", "var_tab", "rho1", "rho3", "zf", "fin_mm", "delta_mm", "g", "n_c1", "fin_lit_mm"]
N_VERTEX = 3
MAX_LAG = 15
DELTA_NODE_CM = None    # pas des noeuds (cm), lu dans le fichier


def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[angle_diag] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[angle_diag] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[angle_diag] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[angle_diag] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[angle_diag] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        cfg["Z_list"] = [int(s) for s in cfg["Z_list"].split(",") if s.strip()]
        for k in ("n_events", "n_max", "seed", "n_psi", "n_phase", "n_incl"):
            cfg[k] = int(cfg[k])
        for k in ("pad_pitch_cm", "phase_origine_cm", "seuil_pad_e"):
            cfg[k] = float(cfg[k])
    except ValueError as err:
        sys.exit("[angle_diag] valeur illisible dans %s : %s" % (path, err))
    if cfg["pad_pitch_cm"] <= 0:
        sys.exit("[angle_diag] pad_pitch_cm doit etre > 0")
    return cfg


def profile_quantities(v, A, tab, delta, q_thr):
    """grandeurs d'un profil (dictionnaire) ou None ; q_thr : seuil d'un pad ramene a un noeud (e-/cm)"""
    r = bt.anchor_x(v, A, delta, tab["hdr"]["Q_ref"])
    if r is None:
        return None
    xn, _ = r
    sh, g = bt.fit_shift_scale(xn, v, tab, A)
    if not (np.isfinite(sh) and np.isfinite(g)):
        return None
    mu = g * np.interp(xn - sh, tab["x"], tab["q"], left=0.0, right=tab["q"][-1])
    s = np.interp(xn, tab["x"], tab["s"], left=0.0, right=tab["s"][-1])
    n = len(v)
    body = np.ones(n, dtype=bool)
    body[:N_VERTEX] = False
    body[(mu < 0.5 * mu.max()) | (np.arange(n) >= n - 3)] = False
    body &= s > 0
    idx = np.nonzero(body)[0]
    if len(idx) < 6 or not np.all(s[:N_VERTEX] > 0):
        return None
    e = (v - mu) / np.where(s > 0, s, 1.0)
    lo, hi = idx[0], idx[-1] + 1
    eb = e[lo:hi] - e[lo:hi].mean()
    var_b = np.mean(e[idx] ** 2)
    den = np.sum(eb * eb)
    if not (den > 0 and var_b > 0):
        return None
    nz = 0
    while nz < n and v[n - 1 - nz] <= 0.0:
        nz += 1
    if nz >= n:
        return None
    x_last = xn[n - 1 - nz]
    # fin de profil : dernier noeud >= q_thr (dernier pad allume, approximativement) ; entre lui et les zeros de fin,
    # noeuds sous le seuil (couronne 1) : nombre de non nuls n_c1, nombre de nuls n_c1_0, valeurs / q_thr
    lit = np.nonzero(v >= q_thr)[0]
    if len(lit) == 0:
        return None
    il = lit[-1]
    seg = v[il + 1:n - nz]
    c1 = seg[seg > 0] / q_thr
    L = len(eb)
    rk = np.array([np.sum(eb[:L - k] * eb[k:]) if L > k else 0.0 for k in range(1, MAX_LAG + 1)])
    rd = np.array([np.sqrt(np.sum(eb[:L - k] ** 2) * np.sum(eb[k:] ** 2)) if L > k else 0.0
                   for k in range(1, MAX_LAG + 1)])
    return {"_rk": rk, "_rd": rd, "vtx2": np.mean(e[:N_VERTEX] ** 2) / var_b, "vtx_e0": e[0], "var_tab": var_b,
            "rho1": np.sum(eb[:-1] * eb[1:]) / den, "rho3": np.sum(eb[:-3] * eb[3:]) / den,
            "zf": float(nz), "fin_mm": 10.0 * A * (x_last - tab["hdr"]["x_fin"] - sh),
            "delta_mm": 10.0 * A * sh, "g": g, "n_c1": float(len(c1)),
            "fin_lit_mm": 10.0 * A * (xn[il] - tab["hdr"]["x_fin"] - sh),
            "_c1": c1, "_c1_0": int(np.sum(seg <= 0)),
            "_pat": "".join("v" if x > 0 else "0" for x in v[il + 1:])}


def chi2_const(vals, x, edges):
    """chi2 reduit de la constance de la moyenne de chaque colonne de vals par tranche de x (erreurs statistiques)"""
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    mus, ses = [], []
    for j in range(len(edges) - 1):
        m = b == j
        if m.sum() < 20:
            continue
        mus.append(vals[m].mean(axis=0))
        ses.append(vals[m].std(axis=0) / np.sqrt(m.sum()))
    mus, ses = np.array(mus), np.array(ses)
    out = []
    for q in range(vals.shape[1]):
        ok = ses[:, q] > 0
        if ok.sum() < 2:
            out.append(np.nan)
            continue
        w = 1.0 / ses[ok, q] ** 2
        m0 = np.sum(w * mus[ok, q]) / w.sum()
        out.append(np.sum(w * (mus[ok, q] - m0) ** 2) / (ok.sum() - 1))
    return np.array(out)


def smooth_fit(x, vals, x_eval, n_bins=12):
    """fonction lisse de x ajustee sur (x, vals) pour chaque colonne : moyennes par tranche (quantiles),
    interpolation lineaire entre les centres ; renvoie ses valeurs aux points x_eval"""
    e = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)
    out = np.zeros((len(x_eval), vals.shape[1]))
    xc = np.array([x[b == j].mean() for j in range(len(e) - 1)])
    for q in range(vals.shape[1]):
        mc = np.array([vals[b == j, q].mean() for j in range(len(e) - 1)])
        out[:, q] = np.interp(x_eval, xc, mc)
    return out


def reduction_test(C, ang, edges, cfg):
    """les dependances en inclinaison et en psi se ramenent-elles a une seule variable ? Les profils sont separes
    au hasard en deux moities : la fonction lisse de chaque modele (12 tranches, interpolation lineaire) est ajustee
    sur la premiere et retiree de la seconde, sur laquelle on mesure le chi2 reduit de constance du reste en
    inclinaison et en psi (tranches du rapport). Modeles : aucun ; f(p) (p ne depend que de l'inclinaison) ;
    f(p_y) ; f(incl) + g(psi) (ajustement alterne). ~1 : le modele suffit."""
    ei, ep = edges["incl"], edges["psi"]
    rng = np.random.default_rng(cfg["seed"] + 1)
    half = rng.random(len(C)) < 0.5
    a, b = half, ~half
    Cb = C[b]

    def fits(Ca):
        """fonctions des modeles ajustees sur (angles de la moitie a, Ca), evaluees sur la moitie b"""
        f = [("aucun", np.zeros_like(Cb))]
        f.append(("f(p)", smooth_fit(ang["p"][a], Ca, ang["p"][b])))
        f.append(("f(p_y)", smooth_fit(ang["p_y"][a], Ca, ang["p_y"][b])))
        fa = np.zeros_like(Ca)
        fb = np.zeros_like(Ca)
        for _ in range(4):
            fa = smooth_fit(ang["incl"][a], Ca - fb, ang["incl"][a])
            fb = smooth_fit(ang["psi"][a], Ca - fa, ang["psi"][a])
        f.append(("f(incl)+g(psi)", smooth_fit(ang["incl"][a], Ca - fb, ang["incl"][b])
                  + smooth_fit(ang["psi"][a], Ca - fa, ang["psi"][b])))
        return f

    real = fits(C[a])
    # reference : memes ajustement et test quand les grandeurs sont melangees entre profils (aucune dependance en
    # angle) ; le chi2 obtenu mesure ce qu'ajoute le seul bruit de la fonction ajustee
    Cn = C[rng.permutation(len(C))]
    null = fits(Cn[a])
    out = []
    lines = ["# ==== reduction a une variable (tous) : p = delta cos(incl) / pas (ne depend que de l'inclinaison) ;",
             "#      p_y = delta |u_y| / pas",
             "# chi2 reduit de constance du reste, en inclinaison / en psi : fonction ajustee sur une moitie des profils,",
             "# chi2 mesure sur l'autre moitie. Ligne 'ref' : meme calcul sur des grandeurs melangees entre profils",
             "# (bruit de la fonction ajustee seul). Le modele suffit si son chi2 est proche de sa ref.",
             "# %-18s  %s" % ("modele", "  ".join("%13s" % n for n in QTY))]
    for (name, f), (_, f0) in zip(real, null):
        ci = chi2_const(Cb - f, ang["incl"][b], ei)
        cp = chi2_const(Cb - f, ang["psi"][b], ep)
        ci0 = chi2_const(Cn[b] - f0, ang["incl"][b], ei)
        cp0 = chi2_const(Cn[b] - f0, ang["psi"][b], ep)
        out.append((name, (ci, cp), (ci0, cp0)))
        lines.append("  %-18s  %s" % (name, "  ".join("%6.3g/%-6.3g" % (x, y) for x, y in zip(ci, cp))))
        lines.append("  %-18s  %s" % ("  ref", "  ".join("%6.3g/%-6.3g" % (x, y) for x, y in zip(ci0, cp0))))
    return lines, out


def rho_and_end_tables(Zc, Q, RK, RD, ang, n_b=6):
    """rho(k) et distribution de la fin de trace par tranche de p et de p_y (quantiles), tous Z"""
    jz, jf = QTY.index("zf"), QTY.index("fin_mm")
    fin_c = Q[:, jf].copy()
    for z in np.unique(Zc):
        m = Zc == z
        fin_c[m] -= np.median(Q[m, jf])
    lines = []
    for var in ("p", "p_y"):
        e = np.unique(np.quantile(ang[var], np.linspace(0, 1, n_b + 1)))
        b = np.clip(np.searchsorted(e, ang[var], side="right") - 1, 0, len(e) - 2)
        lines.append("# ==== par tranche de %s (quantiles), tous Z" % var)
        lines.append("# rho(k), k = 1..%d (corps, residu / sigma_loc table, profils mis ensemble)" % MAX_LAG)
        for j in range(len(e) - 1):
            m = b == j
            r = RK[m].sum(axis=0) / np.maximum(RD[m].sum(axis=0), 1e-300)
            lines.append("  %.3f-%.3f %6d  %s" % (e[j], e[j + 1], m.sum(), " ".join("%+.3f" % x for x in r)))
        lines.append("# fin de trace : dernier noeud non nul au-dela de la mediane du Z (mm, positif = plus loin vers la fin")
        lines.append("#   de trace, trace plus longue) : quantiles 5 16 50 84 95 % ; zeros en fin : fraction 0 1 2 3 >=4")
        for j in range(len(e) - 1):
            m = b == j
            qf = np.percentile(-fin_c[m], [5, 16, 50, 84, 95])
            zf = Q[m, jz]
            fz = [np.mean(zf == k) for k in range(4)] + [np.mean(zf >= 4)]
            lines.append("  %.3f-%.3f %6d  %s   |  %s" % (e[j], e[j + 1], m.sum(), " ".join("%+6.2f" % x for x in qf),
                                                      " ".join("%.3f" % x for x in fz)))
    return lines


def crown_tables(Zc, Q, C1, C10, ang, cfg, n_b=6):
    """fin de profil decomposee : dernier noeud au-dessus du seuil (pad allume), couronne 1 (noeuds sous le seuil),
    zeros de fin (couronne 2)"""
    jz, jf, jc, jl = QTY.index("zf"), QTY.index("fin_mm"), QTY.index("n_c1"), QTY.index("fin_lit_mm")
    # positions comptees vers la fin de trace (positif = plus loin, trace plus longue), moins la mediane du Z
    fin_c = -Q[:, jf].copy()
    lit_c = -Q[:, jl].copy()
    for z in np.unique(Zc):
        m = Zc == z
        fin_c[m] -= np.median(-Q[m, jf])
        lit_c[m] -= np.median(-Q[m, jl])
    c1_len = Q[:, jl] - Q[:, jf]          # du dernier pad allume au dernier non nul (mm, >= 0)
    zf = Q[:, jz].astype(int)
    nc = Q[:, jc].astype(int)
    L = ["# ==== fin de profil (tous Z) : seuil d'un pad %g e- ramene a un noeud : q_thr = seuil x p / delta (e-/cm)"
         % cfg["seuil_pad_e"],
         "#   (un pad contient ~ 1/p noeuds ; approximation : partage de charge entre pads ignore)",
         "#   fin_lit : dernier noeud >= q_thr ; couronne 1 : noeuds entre fin_lit et les zeros de fin ; positions en mm",
         "#   comptees vers la fin de trace (positif = plus loin, trace plus longue), moins la mediane du Z",
         "# repartition jointe : lignes n_c1 (noeuds non nuls sous le seuil) = 0..4, >=5 ; colonnes zeros de fin = 0..4, >=5"]
    for a in range(6):
        ma = (nc == a) if a < 5 else (nc >= 5)
        row = [np.mean(ma & ((zf == b) if b < 5 else (zf >= 5))) for b in range(6)]
        L.append("  n_c1 %s  %s   (total %.3f)" % (str(a) if a < 5 else ">=5", " ".join("%.4f" % x for x in row), ma.mean()))
    L.append("# noeuds nuls a l'interieur de la couronne 1 (entre fin_lit et les zeros de fin) : moyenne %.3f, "
             "fraction de profils qui en ont %.3f" % (C10.mean(), np.mean(C10 > 0)))
    allc = np.concatenate([c for c in C1 if len(c)]) if any(len(c) for c in C1) else np.zeros(0)
    if len(allc):
        L.append("# valeurs des noeuds non nuls de la couronne 1 / q_thr : quantiles 5 16 50 84 95 %% : %s"
                 % " ".join("%.3f" % x for x in np.percentile(allc, [5, 16, 50, 84, 95])))
        for r in range(3):
            vr = np.array([c[r] for c in C1 if len(c) > r])
            if len(vr):
                L.append("#   %de noeud apres fin_lit : N %d, quantiles %s" % (r + 1, len(vr), " ".join(
                    "%.3f" % x for x in np.percentile(vr, [5, 16, 50, 84, 95]))))
    L.append("# fin_lit au-dela de la mediane du Z (mm) : quantiles 5 16 50 84 95 %% : %s"
             % " ".join("%+.2f" % x for x in np.percentile(lit_c, [5, 16, 50, 84, 95])))
    L.append("# longueur de la couronne 1 non nulle, de fin_lit au dernier non nul (mm) : quantiles 5 16 50 84 95 %% : %s"
             % " ".join("%.2f" % x for x in np.percentile(c1_len, [5, 16, 50, 84, 95])))
    lng = fin_c > 3.0
    L.append("# profils longs (dernier non nul a plus de 3 mm au-dela de la mediane du Z) : fraction %.4f" % lng.mean())
    for name, m in (("longs", lng), ("autres", ~lng)):
        if m.sum() == 0:
            continue
        L.append("#   %-6s N %6d : n_c1 moy %.2f (fraction 0 : %.3f), zeros moy %.2f, fin_lit au-dela de la med : "
                 "mediane %+.2f mm, longueur couronne 1 : mediane %.2f mm"
                 % (name, m.sum(), nc[m].mean(), np.mean(nc[m] == 0), zf[m].mean(), np.median(lit_c[m]),
                    np.median(c1_len[m])))
    for var in ("p", "p_y"):
        e = np.unique(np.quantile(ang[var], np.linspace(0, 1, n_b + 1)))
        b = np.clip(np.searchsorted(e, ang[var], side="right") - 1, 0, len(e) - 2)
        L.append("# par tranche de %s : N ; n_c1 fraction 0 1 2 3 >=4 ; fin_lit au-dela de la med, quantiles 5 16 50 84 95 %% ;"
                 " valeur mediane couronne 1 / q_thr" % var)
        for j in range(len(e) - 1):
            m = b == j
            fr = [np.mean(nc[m] == k) for k in range(4)] + [np.mean(nc[m] >= 4)]
            cm = [c for c, mm in zip(C1, m) if mm and len(c)]
            med = np.median(np.concatenate(cm)) if cm else np.nan
            L.append("  %.3f-%.3f %6d  %s  |  %s  |  %.3f" % (e[j], e[j + 1], m.sum(), " ".join("%.3f" % x for x in fr),
                                                         " ".join("%+6.2f" % x for x in np.percentile(lit_c[m], [5, 16, 50, 84, 95])),
                                                         med))
    return L


def mass_tables(Zc, Aa, C):
    """dependance en A a l'interieur de chaque Z : grandeurs centrees sur leur Z (C), en fonction de
    A - moyenne(A du Z) ; moyennes des deux moities (A sous / au-dessus de la mediane du Z) et pente commune (par u,
    moindres carres, erreur statistique), tous Z ensemble"""
    Ar = np.zeros(len(Aa))
    low = np.zeros(len(Aa), dtype=bool)
    for z in np.unique(Zc):
        m = Zc == z
        Ar[m] = Aa[m] - Aa[m].mean()
        low[m] = Aa[m] < np.median(Aa[m])
    L = ["# ==== dependance en A a l'interieur du Z (tous Z) : A_rel = A - moyenne des A du Z ; ecart-type de A_rel %.2f u"
         % Ar.std(),
         "#   bas / haut : moyenne de la grandeur (centree sur son Z) pour A sous / au-dessus (ou egal) de la mediane du Z ;",
         "#   pente : par u de A_rel, +- erreur statistique ; t = pente / erreur (|t| >> 3 : dependance en A visible)",
         "# %-11s %10s %10s %12s %12s %8s" % ("grandeur", "bas", "haut", "pente/u", "erreur", "t")]
    sxx = np.sum(Ar * Ar)
    for j, n in enumerate(QTY):
        y = C[:, j]
        if not sxx > 0:
            break
        b = np.sum(Ar * y) / sxx
        res = y - b * Ar
        eb = np.sqrt(np.sum(res * res) / (len(y) - 2) / sxx)
        L.append("  %-11s %+10.4f %+10.4f %+12.5f %12.5f %+8.1f" % (n, y[low].mean(), y[~low].mean(), b, eb,
                                                                   b / eb if eb > 0 else np.nan))
    return L


def pattern_tables(PAT, ang, n_b=6, n_top=15):
    """recensement des motifs de fin (apres le dernier noeud >= q_thr) : tous, puis par tranche de p (quantiles)"""
    from collections import Counter
    PAT = np.array(PAT, dtype=object)
    L = ["# ==== motifs de fin apres le dernier noeud >= q_thr ('0' nul, 'v' non nul sous le seuil), tous Z",
         "#   couverture : fraction des profils couverte par les k motifs les plus frequents"]

    def block(sel, title):
        c = Counter(PAT[sel])
        n = int(sel.sum())
        top = c.most_common()
        cum = np.cumsum([m for _, m in top]) / n
        cov = " ".join("%d:%.3f" % (k, cum[min(k, len(cum)) - 1]) for k in (1, 3, 5, 10, 15, 30) if len(cum))
        L.append("# %s : N %d, motifs distincts %d, couverture %s" % (title, n, len(c), cov))
        L.append("#   " + "  ".join("%s %.3f" % (m if m else "(vide)", k / n) for m, k in top[:n_top]))

    block(np.ones(len(PAT), dtype=bool), "tous")
    e = np.unique(np.quantile(ang["p"], np.linspace(0, 1, n_b + 1)))
    b = np.clip(np.searchsorted(e, ang["p"], side="right") - 1, 0, len(e) - 2)
    for j in range(len(e) - 1):
        block(b == j, "p %.3f-%.3f" % (e[j], e[j + 1]))
    return L


def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "angle_diag.cfg")
    rng = np.random.default_rng(cfg["seed"])
    T = bt.load_tables(cfg["table_dir"])
    delta, off, nn, val, fZ, fA, notc = bt.load_profiles(cfg["reco_file"])
    with h5py.File(cfg["reco_file"], "r") as f:
        for key in ("vertex", "u0", "u1"):
            if key not in f:
                sys.exit("[angle_diag] %s absent de %s" % (key, cfg["reco_file"]))
        vtx = np.array(f["vertex"], dtype=float)
        U = np.stack([np.array(f["u0"], dtype=float), np.array(f["u1"], dtype=float)], axis=1)   # (n, 2, 3)
    n_ev = len(nn) if cfg["n_events"] <= 0 else min(cfg["n_events"], len(nn))
    excl = bt.adv.read_aberrants(cfg["aberrants_dir"])
    print("[angle_diag] vertex x : %.3g a %.3g (unite du fichier, supposee cm comme delta = %g) ; pas des pads %g, "
          "origine de la phase %g" % (vtx[:n_ev, 0].min(), vtx[:n_ev, 0].max(), delta, cfg["pad_pitch_cm"],
                                     cfg["phase_origine_cm"]))

    rows = []        # (Z, leger 1 / lourd 0 / inconnu -1, psi, phase, incl, p, p_y, grandeurs...)
    RK, RD = [], []  # numerateurs et denominateurs de rho(k) par profil
    C1, C10 = [], [] # couronne 1 : valeurs / seuil des noeuds non nuls ; nombre de noeuds nuls
    PAT = []         # motif de fin apres le dernier noeud >= q_thr : '0' nul, 'v' non nul sous le seuil
    for z in cfg["Z_list"]:
        if z not in T:
            print("[angle_diag] Z = %d : pas de table, ignore" % z)
            continue
        cand = [(i, k) for i in range(n_ev) for k in (0, 1)
                if fZ[i, k] == z and fA[i, k] > 0 and notc[i, k] == 0 and nn[i, k] >= 3 and 2 * i + k not in excl]
        if cfg["n_max"] > 0 and len(cand) > cfg["n_max"]:
            cand = [cand[j] for j in sorted(rng.choice(len(cand), cfg["n_max"], replace=False))]
        n_ok = 0
        for i, k in cand:
            A = int(fA[i, k])
            u = U[i, k]
            nu = np.linalg.norm(u)
            if not nu > 0:
                continue
            u = u / nu
            uxy = np.hypot(u[0], u[1])
            pp = delta * uxy / cfg["pad_pitch_cm"]
            if not pp > 0:
                continue
            # seuil d'un pad ramene a un noeud : un pad contient ~ 1 / p noeuds de charge q delta chacun
            q_thr = cfg["seuil_pad_e"] * pp / delta
            q = profile_quantities(bt.prof_values(i, k, off, nn, val), A, T[z], delta, q_thr)
            if q is None:
                continue
            psi = np.degrees(np.arctan2(abs(u[0]), abs(u[1])))
            incl = np.degrees(np.arctan2(abs(u[2]), uxy))
            ph = np.mod(vtx[i, 0] - cfg["phase_origine_cm"], cfg["pad_pitch_cm"]) / cfg["pad_pitch_cm"]
            Ap = int(fA[i, 1 - k])
            light = -1 if Ap <= 0 or Ap == A else (1 if A < Ap else 0)
            rows.append([z, light, psi, ph, incl, delta * uxy / cfg["pad_pitch_cm"],
                         delta * abs(u[1]) / cfg["pad_pitch_cm"], A] + [q[n] for n in QTY])
            RK.append(q["_rk"])
            RD.append(q["_rd"])
            C1.append(q["_c1"])
            PAT.append(q["_pat"])
            C10.append(q["_c1_0"])
            n_ok += 1
        print("[angle_diag] Z = %d : %d profils" % (z, n_ok))
    if not rows:
        sys.exit("[angle_diag] aucun profil")
    R = np.array(rows, dtype=float)
    Zc, Lc = R[:, 0].astype(int), R[:, 1].astype(int)
    ang = {"psi": R[:, 2], "phase": R[:, 3], "incl": R[:, 4], "p": R[:, 5], "p_y": R[:, 6]}
    Aa = R[:, 7]
    Q = R[:, 8:]
    RK, RD = np.array(RK), np.array(RD)
    # delta_mm : ecart absolu a la mediane du Z (dispersion) ; puis toutes les grandeurs centrees par Z
    D = Q.copy()
    jd = QTY.index("delta_mm")
    zmean = {}
    for z in np.unique(Zc):
        m = Zc == z
        D[m, jd] = np.abs(Q[m, jd] - np.median(Q[m, jd]))
        zmean[z] = D[m].mean(axis=0)
    glob = D.mean(axis=0)
    C = D - np.array([zmean[z] for z in Zc])

    edges = {"psi": np.linspace(0.0, 90.0, cfg["n_psi"] + 1),
             "phase": np.linspace(0.0, 1.0, cfg["n_phase"] + 1),
             "incl": np.unique(np.quantile(ang["incl"], np.linspace(0, 1, cfg["n_incl"] + 1)))}
    pops = (("tous", np.ones(len(R), dtype=bool)), ("legers", Lc == 1), ("lourds", Lc == 0))

    def binned(var, sel):
        e = edges[var]
        b = np.clip(np.searchsorted(e, ang[var], side="right") - 1, 0, len(e) - 2)
        out = []
        for j in range(len(e) - 1):
            m = sel & (b == j)
            nb = int(m.sum())
            if nb < 20:
                out.append((nb, np.full(len(QTY), np.nan), np.full(len(QTY), np.nan)))
                continue
            out.append((nb, C[m].mean(axis=0), C[m].std(axis=0) / np.sqrt(nb)))
        return out

    lines = ["# angle_diag : reco %s, tables %s, profils aberrants retires selon %s"
             % (cfg["reco_file"], cfg["table_dir"], cfg["aberrants_dir"] or "(aucune liste)"),
             "# profils : %d (legers %d, lourds %d), Z = %s" % (len(R), int((Lc == 1).sum()), int((Lc == 0).sum()),
                                                                ",".join(str(z) for z in sorted(zmean))),
             "# grandeurs : ecart a la moyenne de leur Z (moyenne par tranche) ; moyenne globale (tous Z) :",
             "#   " + "  ".join("%s %.4g" % (n, glob[j]) for j, n in enumerate(QTY)),
             "#   delta_mm : |decalage - mediane du Z| (mm)",
             "# chi2_red : constance en angle, erreurs statistiques (~1 : rien de visible)"]
    summary = {}
    for var, unit in (("psi", "deg"), ("phase", "pas"), ("incl", "deg")):
        e = edges[var]
        for pname, sel in pops:
            B = binned(var, sel)
            lines.append("# ---- %s (%s), %s" % (var, unit, pname))
            lines.append("# %-13s %7s  %s" % ("tranche", "N", "  ".join("%9s" % n for n in QTY)))
            for j, (nb, mu, se) in enumerate(B):
                lines.append("  %5.3g-%-6.3g %7d  %s" % (e[j], e[j + 1], nb,
                                                        "  ".join("%+9.4f" % x for x in mu)))
            mus = np.array([b[1] for b in B])
            ses = np.array([b[2] for b in B])
            ns = np.array([b[0] for b in B], dtype=float)
            chi = []
            for q in range(len(QTY)):
                ok = np.isfinite(mus[:, q]) & (ses[:, q] > 0)
                if ok.sum() < 2:
                    chi.append(np.nan)
                    continue
                w = 1.0 / ses[ok, q] ** 2
                m0 = np.sum(w * mus[ok, q]) / w.sum()
                chi.append(np.sum(w * (mus[ok, q] - m0) ** 2) / (ok.sum() - 1))
            lines.append("# %-13s %7s  %s" % ("chi2_red", "", "  ".join("%9.3g" % c for c in chi)))
            summary[(var, pname)] = (B, chi)
    red_lines, red = reduction_test(C, ang, edges, cfg)
    lines += red_lines
    lines += rho_and_end_tables(Zc, Q, RK, RD, ang)
    lines += crown_tables(Zc, Q, C1, np.array(C10), ang, cfg)
    lines += pattern_tables(PAT, ang)
    lines += mass_tables(Zc, Aa, C)
    with open(cfg["output"] + ".txt", "w") as g:
        g.write("\n".join(lines) + "\n")
    print("[angle_diag] chi2 reduit de la constance en angle (tous) :")
    print("  %-6s  %s" % ("", "  ".join("%9s" % n for n in QTY)))
    for var in ("psi", "phase", "incl"):
        print("  %-6s  %s" % (var, "  ".join("%9.3g" % c for c in summary[(var, "tous")][1])))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    labels = {"vtx2": "variance vertex / corps", "vtx_e0": "residu reduit noeud 0", "var_tab": "variance corps / sigma_loc^2",
              "rho1": "rho1 corps", "rho3": "rho3 corps", "zf": "noeuds nuls en fin", "fin_mm": "dernier noeud non nul (mm)",
              "delta_mm": "|decalage| (mm)", "g": "echelle g"}
    with PdfPages(cfg["output"] + ".pdf") as pdf:
        for var, xl in (("psi", "psi = atan2(|ux|, |uy|) (deg)"), ("phase", "phase du vertex (pas des pads)"),
                        ("incl", "inclinaison (deg)")):
            e = edges[var]
            xc = 0.5 * (e[1:] + e[:-1])
            fig, ax = plt.subplots(3, 3, figsize=(15, 11))
            for q, a in enumerate(ax.ravel()):
                for (pname, _), c in zip(pops, ("k", "C0", "C3")):
                    B, chi = summary[(var, pname)]
                    mu = np.array([b[1][q] for b in B])
                    se = np.array([b[2][q] for b in B])
                    a.errorbar(xc, mu, yerr=se, fmt="o-", ms=3, color=c, lw=0.8,
                               label="%s (chi2 %.3g)" % (pname, chi[q]))
                a.axhline(0, color="0.6", lw=0.6)
                a.set_title("%s (moyenne %.3g)" % (labels[QTY[q]], glob[q]), fontsize=9)
                a.set_xlabel(xl, fontsize=8)
                a.legend(fontsize=7)
            fig.suptitle("ecart a la moyenne du Z, en fonction de %s" % var)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for a, var in zip(ax, ("psi", "phase", "incl")):
            a.hist(ang[var], bins=50, histtype="step", color="k")
            a.set_xlabel(var)
        fig.suptitle("distributions des variables d'angle")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("[angle_diag] reduction a une variable (chi2 reduit restant en inclinaison / en psi, tous) :")
    print("  %-14s  %s" % ("", "  ".join("%13s" % n for n in QTY)))
    for name, (ci, cp), (ci0, cp0) in red:
        print("  %-14s  %s" % (name, "  ".join("%6.3g/%-6.3g" % (a, b) for a, b in zip(ci, cp))))
        print("  %-14s  %s" % ("  ref", "  ".join("%6.3g/%-6.3g" % (a, b) for a, b in zip(ci0, cp0))))
    print("[angle_diag] rapport : %s.txt, figures : %s.pdf" % (cfg["output"], cfg["output"]))


if __name__ == "__main__":
    main()
