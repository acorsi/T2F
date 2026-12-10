#!/usr/bin/env python3
"""
fluct_diag.py : diagnostic des fluctuations des profils reconstruits, par rapport aux tables (formats 3 et 4).

Questions :
  1. decomposition de la variance locale (en electrons par noeud) : sigma^2 = a_Z + b n + c n^2, n = charge moyenne
     du noeud (electrons) ; a_Z : terme constant propre a chaque Z (straggling de Bohr, proportionnel a Z^2, plus
     electronique, la meme pour tous les Z) ; b : terme proportionnel a la charge (Fano) ; c : terme proportionnel
     (gain...). b et c sont communs a tous les Z. On ajuste ensuite a_Z = a_0 + k_B Z^2 ;
  2. structure du reste, apres division par l'ecart-type du modele : autocorrelations entre noeuds (1 a max_lag),
     asymetrie, aplatissement, excès de variance au vertex et en fin de trace, decalage de la fin de trace et du vertex,
     en fonction de Z, et en fonction de la charge locale (tous Z melanges). Plat en Z : on peut mettre en commun.

Usage (depuis le dossier table_profil) :
    python3 py/fluct_diag.py py/fluct_diag.cfg

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    reco_file    =               fichier h5 de reco_profil (obligatoire)
    table_dir    =               tables completes (obligatoire)
    Z_list       =               Z etudies (obligatoire) ; seules les tables mesurees (avec mesure_reco) sont utilisees
    n_events     = 0             evenements lus depuis le debut (0 = tous)
    n_max        = 20000         profils au plus par Z
    n_niveaux    = 10            tranches de charge locale par Z
    max_lag      = 15
    seed         = 12345
    output       = fluct_diag    <output>.txt et <output>.pdf
    aberrants_dir =              dossier des listes aberrants_Z<Z>.txt (noise_check avec one_fragment = 0) : ces
                                 profils sont retires ; vide = aucun
    distances_fin = 0, 0.6, 1.2, 1.8, 2.4, 3.6
                                 bornes (cm) des tranches de distance a la fin du profil (partie 3) ; au-dela de la
                                 derniere borne : corps
    pad_pitch_cm  = 0.515        pas des pads (cm)
    seuil_pad_e   = 5000         seuil d'un pad (e-) ; ramene a un noeud : q_thr = seuil_pad_e x p / delta (e-/cm),
                                 p = delta x |u_xy| / pad_pitch_cm (comme angle_diag.py)

Partie 3 (residu en fonction de la distance a la fin du profil) : la reco relache le lissage en fin de trace
(prod_refine / refine_geom : penalite x lam_end_fac sur les noeuds a l >= L_base - lam_end_zone). Distance d (cm) d'un
noeud m a la fin = (i_lit - m) delta, i_lit = dernier noeud >= q_thr (dernier pad allume, a peu pres) ; les noeuds
apres i_lit (couronne 1, zeros) et les noeuds du vertex (0 a 2) sont exclus. Par tranche de d : variance de
t = r / sigma_loc de la table (meme grandeur que var_tab), sigma robuste^2 de t, rho1 et rho2 de t (paires de noeuds
toutes deux dans la tranche ; t suppose de moyenne nulle). La meme analyse sur le h5 de gen_from_table donne la
comparaison. Si le fichier a les attributs lam_end_zone et lam_end_fac (sortie de prod_refine), la position du debut du
lissage relache (L_base - lam_end_zone) est donnee en distance a i_lit.

Pour chaque profil (un fragment par evenement, tire au hasard ; etiquete, contenu) : ancrage et abscisse x comme
table_profil ; decalage sh et echelle g ajustes contre q_in de la table (comme bank_test.py) ; moyenne du noeud
mu_m = g q_in(x_m - sh) ; residu r_m = (q_m - mu_m) delta et charge n_m = mu_m delta (electrons par noeud).
Regions : vertex = noeuds 0 a 2 ; fin = noeuds ou mu < 0.5 max(mu), ou a moins de 3 noeuds de la fin ; corps = le reste.
La decomposition de la variance utilise le corps. Le residu reduit est divise par le modele de variance ajuste sur ces
memes profils (var_corps vaut 1 par construction) ; var_tab divise par sigma_loc de la table. Le script accepte aussi le
h5 de gen_from_table.py en reco_file : on compare alors les memes grandeurs, reco contre genere.

Necessite numpy, h5py, matplotlib et bank_test.py (meme dossier).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank_test as bt  # noqa: E402

CFG_KEYS = {"reco_file": None, "table_dir": None, "Z_list": None, "n_events": "0", "n_max": "20000",
            "n_niveaux": "10", "max_lag": "15", "seed": "12345", "output": "fluct_diag", "aberrants_dir": "",
            "distances_fin": "0, 0.6, 1.2, 1.8, 2.4, 3.6", "pad_pitch_cm": "0.515", "seuil_pad_e": "5000"}
N_VERTEX = 3


def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[fluct_diag] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[fluct_diag] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[fluct_diag] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[fluct_diag] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[fluct_diag] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        cfg["Z_list"] = [int(s) for s in cfg["Z_list"].split(",") if s.strip()]
        for k in ("n_events", "n_max", "n_niveaux", "max_lag", "seed"):
            cfg[k] = int(cfg[k])
        cfg["distances_fin"] = [float(s) for s in cfg["distances_fin"].split(",") if s.strip()]
        for k in ("pad_pitch_cm", "seuil_pad_e"):
            cfg[k] = float(cfg[k])
    except ValueError as err:
        sys.exit("[fluct_diag] valeur illisible dans %s : %s" % (path, err))
    d = cfg["distances_fin"]
    if len(d) < 2 or any(d[j + 1] <= d[j] for j in range(len(d) - 1)) or d[0] < 0.0:
        sys.exit("[fluct_diag] distances_fin : au moins 2 bornes croissantes >= 0")
    if not (cfg["pad_pitch_cm"] > 0.0 and cfg["seuil_pad_e"] > 0.0):
        sys.exit("[fluct_diag] pad_pitch_cm et seuil_pad_e doivent etre > 0")
    return cfg


def extract(i, k, tab, delta, off, nn, val, fA, q_thr, l_knee):
    """profil -> (charge n_m, residu r_m en electrons, region : 0 corps, 1 vertex, 2 fin, eps_mm, dxd_mm,
    zeros en fin de profil (nombre de noeuds nuls consecutifs a la fin), sigma_loc de la table aux noeuds en electrons,
    distance a la fin d_m (cm, nan apres le dernier noeud >= q_thr et au vertex), debut du lissage relache en distance
    a la fin (cm, nan si l_knee est nan)) ou None"""
    A = int(fA[i, k])
    v = bt.prof_values(i, k, off, nn, val)
    r = bt.anchor_x(v, A, delta, tab["hdr"]["Q_ref"])
    if r is None:
        return None
    xn, x_end = r
    sh, g = bt.fit_shift_scale(xn, v, tab, A)
    if not (np.isfinite(sh) and np.isfinite(g)):
        return None
    mu = g * np.interp(xn - sh, tab["x"], tab["q"], left=0.0, right=tab["q"][-1])
    n = len(v)
    reg = np.zeros(n, dtype=int)
    reg[:N_VERTEX] = 1
    reg[(mu < 0.5 * mu.max()) | (np.arange(n) >= n - 3)] = 2
    c_d = delta * (0.5 * v[0] + v[1:].sum()) / A
    dxd = 10.0 * A * (xn[0] - bt.x_start(tab, g, sh, c_d))
    eps = 10.0 * A * (x_end - tab["hdr"]["x_fin"] - sh)
    nz = 0
    while nz < n and v[n - 1 - nz] <= 0.0:
        nz += 1
    s_tab = np.interp(xn, tab["x"], tab["s"], left=0.0, right=tab["s"][-1])   # comme le generateur : sigma_loc(x_m)
    lit = np.nonzero(v >= q_thr)[0]
    dist = np.full(n, np.nan)
    knee = np.nan
    if len(lit):
        il = int(lit[-1])
        dist[:il + 1] = (il - np.arange(il + 1)) * delta
        knee = il * delta - l_knee
    dist[:N_VERTEX] = np.nan
    return mu * delta, (v - mu) * delta, reg, eps, dxd, nz, s_tab * delta, dist, knee


def lsq(X, y, w):
    Wh = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * Wh[:, None], y * Wh, rcond=None)
    return coef


def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "fluct_diag.cfg")
    rng = np.random.default_rng(cfg["seed"])
    T = bt.load_tables(cfg["table_dir"])
    delta, off, nn, val, fZ, fA, notc = bt.load_profiles(cfg["reco_file"])
    import h5py
    with h5py.File(cfg["reco_file"], "r") as f:
        for key in ("u0", "u1"):
            if key not in f:
                sys.exit("[fluct_diag] %s absent de %s" % (key, cfg["reco_file"]))
        U = np.stack([np.array(f["u0"], dtype=float), np.array(f["u1"], dtype=float)], axis=1)   # (n, 2, 3)
        lissage = dict((key, float(f.attrs[key])) for key in ("lam", "lam_end_fac", "lam_end_zone") if key in f.attrs)
        has_knee = "lam_end_zone" in lissage and "lam_end_fac" in lissage and "L_base" in f
        LB = np.array(f["L_base"], dtype=float) if has_knee else None
    if has_knee:
        print("[fluct_diag] lissage de la reco : %s" % ", ".join("%s = %g" % kv for kv in sorted(lissage.items())))
    else:
        print("[fluct_diag] pas d'attributs lam_end_zone / lam_end_fac (fichier genere ?) : debut du lissage relache non donne")

    def q_thr_of(i, k):
        u = U[i, k]
        nu = np.linalg.norm(u)
        if not nu > 0:
            return np.inf
        pp = delta * np.hypot(u[0], u[1]) / nu / cfg["pad_pitch_cm"]
        return cfg["seuil_pad_e"] * pp / delta if pp > 0 else np.inf

    def knee_of(i, k):
        return LB[i, k] - lissage["lam_end_zone"] if has_knee else np.nan
    n_ev = len(nn) if cfg["n_events"] <= 0 else min(cfg["n_events"], len(nn))
    events = bt.pick_one_per_event(range(n_ev), fZ, fA, notc, nn, rng)
    excl = bt.adv.read_aberrants(cfg["aberrants_dir"])
    n0 = len(events)
    events = [(i, k) for i, k in events if 2 * i + k not in excl]
    print("[fluct_diag] profils aberrants retires : %d (liste de %d)" % (n0 - len(events), len(excl)))
    zs = [z for z in cfg["Z_list"] if z in T and "delta_sigma_mm" in T[z]["reco"]]
    skipped = [z for z in cfg["Z_list"] if z not in zs]
    if skipped:
        print("[fluct_diag] Z sans table mesuree, ignores : %s" % skipped)
    L = cfg["max_lag"]

    data = {}
    for z in zs:
        ev = [(i, k) for i, k in events if fZ[i, k] == z]
        if cfg["n_max"] > 0 and len(ev) > cfg["n_max"]:
            ev = [ev[j] for j in sorted(rng.choice(len(ev), cfg["n_max"], replace=False))]
        prof = [p for p in (extract(i, k, T[z], delta, off, nn, val, fA, q_thr_of(i, k), knee_of(i, k))
                            for i, k in ev) if p is not None]
        if len(prof) < 50:
            print("[fluct_diag] Z = %d : %d profils, ignore" % (z, len(prof)))
            continue
        data[z] = prof
        print("[fluct_diag] Z = %d : %d profils" % (z, len(prof)))
    zs = sorted(data)
    if len(zs) < 3:
        sys.exit("[fluct_diag] moins de 3 Z exploitables")

    # ---- 1. variance par tranche de charge, corps de la trace
    bins = {}
    for z in zs:
        n_all = np.concatenate([p[0][p[2] == 0] for p in data[z]])
        r_all = np.concatenate([p[1][p[2] == 0] for p in data[z]])
        edges = np.quantile(n_all, np.linspace(0, 1, cfg["n_niveaux"] + 1))
        rows = []
        for b in range(cfg["n_niveaux"]):
            m = (n_all >= edges[b]) & (n_all <= edges[b + 1])
            if m.sum() < 100:
                continue
            rr = r_all[m]
            s = 1.4826 * np.median(np.abs(rr - np.median(rr)))          # robuste
            rr = rr[np.abs(rr - np.median(rr)) < 6 * s]
            rows.append((n_all[m].mean(), rr.var(), len(rr)))
        bins[z] = np.array(rows)
    # modele : sigma^2 = a_Z + b n + c n^2 (b, c communs), moindres carres ponderes (poids ~ nombre / sigma^4)
    X, y, w = [], [], []
    for iz, z in enumerate(zs):
        for nm, var, cnt in bins[z]:
            row = np.zeros(len(zs) + 2)
            row[iz] = 1.0
            row[-2] = nm
            row[-1] = nm * nm
            X.append(row)
            y.append(var)
            w.append(cnt / var ** 2)
    X, y, w = np.array(X), np.array(y), np.array(w)
    coef = lsq(X, y, w)
    aZ = dict(zip(zs, coef[:len(zs)]))
    b_fit, c_fit = coef[-2], coef[-1]
    # a_Z = a_0 + k_B Z^2
    za = np.array(zs, dtype=float)
    av = np.array([aZ[z] for z in zs])
    wz = np.array([len(data[z]) for z in zs], dtype=float)
    a0, kB = lsq(np.stack([np.ones_like(za), za ** 2], axis=1), av, wz)
    # sans terme propre a Z : sigma^2 = a + b n + c n^2 commun (pour comparer)
    X2 = np.stack([np.ones(len(y)), X[:, -2], X[:, -1]], axis=1)
    coef2 = lsq(X2, y, w)
    chi_sep = np.sum(w * (y - X @ coef) ** 2) / max(len(y) - X.shape[1], 1)
    chi_com = np.sum(w * (y - X2 @ coef2) ** 2) / max(len(y) - 3, 1)

    def sig_model(z, nmu):
        return np.sqrt(np.maximum(aZ[z] + b_fit * nmu + c_fit * nmu * nmu, 1.0))

    # ---- 2. structure du reste (residu reduit)
    res = {}
    for z in zs:
        num = np.zeros(L + 1)
        d1 = np.zeros(L + 1)
        d2 = np.zeros(L + 1)
        e_body, e_vtx, eps, dxd, zf, t_body = [], [], [], [], [], []
        for nmu, r, reg, ep, dx, nz, st, _, _ in data[z]:
            e = r / sig_model(z, nmu)
            body = reg == 0
            e_body.append(e[body])
            e_vtx.append(e[reg == 1])
            eps.append(ep)
            dxd.append(dx)
            zf.append(nz)
            ok = body & (st > 0)
            t_body.append(r[ok] / st[ok])
            idx = np.nonzero(body)[0]
            if len(idx) < 3:
                continue
            lo, hi = idx[0], idx[-1] + 1                                 # corps contigu
            eb = e[lo:hi] - e[lo:hi].mean()
            for k in range(L + 1):
                if len(eb) > k:
                    num[k] += np.sum(eb[:len(eb) - k] * eb[k:])
                    d1[k] += np.sum(eb[:len(eb) - k] ** 2)
                    d2[k] += np.sum(eb[k:] ** 2)
        rho = num / np.sqrt(np.maximum(d1 * d2, 1e-300))
        eb = np.concatenate(e_body)
        sb = eb.std()
        mb = eb - eb.mean()
        evx = np.array([x for s in e_vtx for x in s])
        zf = np.array(zf)
        tb = np.concatenate(t_body)
        res[z] = {"rho": rho, "var_corps": eb.var(), "asym": np.mean(mb ** 3) / sb ** 3,
                  "aplat": np.mean(mb ** 4) / sb ** 4,
                  "var_vertex_rel": evx.var() / eb.var(), "eps_med": np.median(eps),
                  "eps_sig": 1.4826 * np.median(np.abs(np.array(eps) - np.median(eps))),
                  "dxd_med": np.median(dxd), "dxd_sig": 1.4826 * np.median(np.abs(np.array(dxd) - np.median(dxd))),
                  "eps": np.array(eps), "zeros_fin_moy": zf.mean(), "frac_zeros_fin": np.mean(zf > 0),
                  "var_tab": tb.var() if len(tb) else np.nan}

    # autocorrelation en fonction de la charge locale, tous Z melanges : chaque paire de noeuds (m, m + k) du corps
    # est classee selon la charge moyenne des deux noeuds (quarts de la distribution des charges des noeuds du corps)
    lvl_edges = np.quantile(np.concatenate([np.concatenate([p[0][p[2] == 0] for p in data[z]]) for z in zs]),
                            [0, 0.25, 0.5, 0.75, 1.0])
    num = np.zeros((4, L + 1))
    d1 = np.zeros((4, L + 1))
    d2 = np.zeros((4, L + 1))
    for z in zs:
        for nmu, r, reg, _, _, _, _, _, _ in data[z]:
            idx = np.nonzero(reg == 0)[0]
            if len(idx) < 3:
                continue
            lo, hi = idx[0], idx[-1] + 1
            e = r[lo:hi] / sig_model(z, nmu[lo:hi])
            e = e - e.mean()
            c = nmu[lo:hi]
            for k in range(L + 1):
                if len(e) <= k:
                    break
                cls = np.clip(np.searchsorted(lvl_edges[1:-1], 0.5 * (c[:len(c) - k] + c[k:]), side="right"), 0, 3)
                num[:, k] += np.bincount(cls, weights=e[:len(e) - k] * e[k:], minlength=4)
                d1[:, k] += np.bincount(cls, weights=e[:len(e) - k] ** 2, minlength=4)
                d2[:, k] += np.bincount(cls, weights=e[k:] ** 2, minlength=4)
    rho_lvl = [num[b] / np.sqrt(np.maximum(d1[b] * d2[b], 1e-300)) for b in range(4)]

    # ---- 3. residu t = r / sigma_loc (table) par tranche de distance a la fin du profil
    edges = cfg["distances_fin"]
    nb = len(edges)                         # tranches 0 .. nb-2 : [edges[j], edges[j+1]) ; nb-1 : corps (>= derniere borne)
    labels = ["%.2f-%.2f" % (edges[j], edges[j + 1]) for j in range(nb - 1)] + [">=%.2f" % edges[-1]]
    fin = {}
    knees = []
    for z in zs:
        s1 = np.zeros(nb); s2 = np.zeros(nb); cnt = np.zeros(nb)
        num = np.zeros((nb, 3)); d1 = np.zeros((nb, 3)); d2 = np.zeros((nb, 3))
        tb = [[] for _ in range(nb)]
        for p in data[z]:
            r, st, dist, knee = p[1], p[6], p[7], p[8]
            if np.isfinite(knee):
                knees.append(knee)
            ok = np.isfinite(dist) & (st > 0)
            t = np.where(ok, r / np.where(st > 0, st, 1.0), np.nan)
            cls = np.full(len(t), -1)
            cls[ok] = np.clip(np.searchsorted(edges, dist[ok], side="right") - 1, 0, nb - 1)
            cls[ok & (dist < edges[0])] = -1
            for j in range(nb):
                m = cls == j
                if m.any():
                    tb[j].append(t[m])
            for lag in (1, 2):
                a_, b_ = cls[:-lag], cls[lag:]
                same = (a_ >= 0) & (a_ == b_)
                if same.any():
                    ta, tb_ = t[:-lag][same], t[lag:][same]
                    np.add.at(num[:, lag], a_[same], ta * tb_)
                    np.add.at(d1[:, lag], a_[same], ta * ta)
                    np.add.at(d2[:, lag], a_[same], tb_ * tb_)
        rows = []
        for j in range(nb):
            tt = np.concatenate(tb[j]) if tb[j] else np.zeros(0)
            if len(tt) < 30:
                rows.append((len(tt), np.nan, np.nan, np.nan, np.nan))
                continue
            sr = 1.4826 * np.median(np.abs(tt - np.median(tt)))
            r1 = num[j, 1] / np.sqrt(d1[j, 1] * d2[j, 1]) if d1[j, 1] * d2[j, 1] > 0 else np.nan
            r2 = num[j, 2] / np.sqrt(d1[j, 2] * d2[j, 2]) if d1[j, 2] * d2[j, 2] > 0 else np.nan
            rows.append((len(tt), tt.var(), sr * sr, r1, r2))
        fin[z] = rows

    # ---- rapport
    W = T[zs[0]]["hdr"]["W"]
    lines = ["# fluct_diag : reco %s, tables %s, profils aberrants retires selon %s" % (cfg["reco_file"], cfg["table_dir"],
                                                                                   cfg["aberrants_dir"] or "(aucune liste)"),
             "# 1. variance du residu (electrons^2 par noeud, corps de la trace) : sigma^2 = a_Z + b n + c n^2",
             "#    b = %.4g (Fano : b = F = 0.2 sans reponse ; b / 0.2 = facteur de la reponse)   c = %.4g" % (b_fit, c_fit),
             "#    a_Z = a_0 + k_B Z^2 : a_0 = %.4g e^2 (sigma %.0f e)   k_B = %.4g e^2 (Z = 44 : sigma %.0f e)"
             % (a0, np.sqrt(max(a0, 0)), kB, np.sqrt(max(kB * 44 * 44, 0))),
             "#    chi2 reduit : a propre a chaque Z %.3g ; a commun a tous les Z %.3g" % (chi_sep, chi_com),
             "# 2. residu reduit e = r / sigma_modele (modele de la partie 1, ajuste sur ces memes profils : var_corps vaut 1",
             "#    par construction) ; var_tab : variance de r / sigma_loc de la table (corps) ; sigma_loc est une entree du",
             "#    generateur, pas une mesure : comparer var_tab a la meme grandeur obtenue en lancant fluct_diag sur le h5 de",
             "#    gen_from_table ; var_vertex_rel : variance aux noeuds 0-2 / corps ; eps : position de la fin de trace",
             "#    par rapport a x_fin + decalage (mm) ; dxd : vertex par rapport au depart du modele (mm) ; zf_moy : nombre moyen",
             "#    de noeuds nuls a la fin du profil reconstruit ; zf_frac : fraction de profils qui finissent par au moins un zero",
             "# Z  profils  a_Z  sigma_aZ(e)  var_corps  var_tab  asym  aplat  var_vertex_rel  eps_med  eps_sig  dxd_med  dxd_sig  zf_moy  zf_frac  rho1..rho%d" % L]
    for z in zs:
        R = res[z]
        lines.append("%3d %6d %.4g %7.0f %.3f %.3f %+.3f %.3f %.3f %+.3f %.3f %+.3f %.3f %.3f %.3f  %s"
                     % (z, len(data[z]), aZ[z], np.sqrt(max(aZ[z], 0)), R["var_corps"], R["var_tab"], R["asym"], R["aplat"],
                        R["var_vertex_rel"], R["eps_med"], R["eps_sig"], R["dxd_med"], R["dxd_sig"], R["zeros_fin_moy"],
                        R["frac_zeros_fin"],
                        " ".join("%+.3f" % v for v in R["rho"][1:])))
    lines.append("# autocorrelation du residu reduit par quart de charge locale (paires de noeuds du corps classees par la")
    lines.append("# charge moyenne des deux noeuds, tous Z) :")
    for b in range(4):
        lines.append("#   n = %.3g a %.3g e : %s" % (lvl_edges[b], lvl_edges[b + 1],
                                                   " ".join("%+.3f" % v for v in rho_lvl[b][1:])))
    lines.append("# 3. residu t = r / sigma_loc de la table en fonction de la distance d a la fin du profil (cm, du noeud au")
    lines.append("#    dernier noeud >= q_thr ; seuil d'un pad %g e-, pas %g cm ; vertex exclu) ; par tranche : nombre de noeuds,"
                 % (cfg["seuil_pad_e"], cfg["pad_pitch_cm"]))
    lines.append("#    variance de t, sigma robuste^2 de t, rho1, rho2 (paires de noeuds dans la tranche)")
    if has_knee:
        lines.append("#    lissage de la reco : %s ; penalite x lam_end_fac pour les noeuds a l >= L_base - lam_end_zone"
                     % ", ".join("%s = %g" % kv for kv in sorted(lissage.items())))
        if knees:
            kq = np.percentile(knees, [5, 16, 50, 84, 95])
            lines.append("#    debut du lissage relache, en distance d a la fin (cm) : quantiles 5 16 50 84 95 %% : %s ; "
                         "fraction des profils ou il est au-dela du corps (d >= %.2f) : %.3f"
                         % (" ".join("%.2f" % x for x in kq), edges[-1], float(np.mean(np.array(knees) >= edges[-1]))))
    else:
        lines.append("#    (fichier sans attributs lam_end_zone / lam_end_fac : debut du lissage relache non donne)")
    lines.append("# Z  tranche(cm)  n_noeuds  var_t  sigrob2_t  rho1  rho2")
    for z in zs:
        for j, (cn, vt, sr2, r1, r2) in enumerate(fin[z]):
            lines.append("%3d %-11s %8d %.4f %.4f %+.3f %+.3f" % (z, labels[j], cn, vt, sr2, r1, r2))
    with open(cfg["output"] + ".txt", "w") as g:
        g.write("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    cmap = plt.get_cmap("viridis")
    col = {z: cmap((z - zs[0]) / max(zs[-1] - zs[0], 1)) for z in zs}
    with PdfPages(cfg["output"] + ".pdf") as pdf:
        fig, ax = plt.subplots(2, 2, figsize=(13, 9))
        a = ax[0, 0]
        for z in zs:
            B = bins[z]
            a.plot(B[:, 0], np.sqrt(B[:, 1]), "o", ms=3, color=col[z])
            nn_ = np.linspace(B[:, 0].min(), B[:, 0].max(), 20)
            a.plot(nn_, sig_model(z, nn_), "-", lw=0.8, color=col[z])
        a.plot([], [], "o", color="k", label="mesure (couleur : Z)")
        a.plot([], [], "-", color="k", label="modele a_Z + b n + c n^2")
        a.plot(nn_, np.sqrt(0.2 * nn_), "--", color="C3", label="Fano seul (F = 0.2)")
        a.set_xlabel("charge moyenne du noeud n (electrons)")
        a.set_ylabel("sigma du residu (electrons)")
        a.legend(fontsize=8)
        a.set_title("corps de la trace : b = %.3g, c = %.3g" % (b_fit, c_fit), fontsize=10)
        a = ax[0, 1]
        a.plot(za, np.sqrt(np.maximum(av, 0)), "ko", ms=4, label="sigma(a_Z)")
        zz = np.linspace(za.min(), za.max(), 50)
        a.plot(zz, np.sqrt(np.maximum(a0 + kB * zz ** 2, 0)), "C0-", label="racine(a_0 + k_B Z^2)")
        a.axhline(np.sqrt(max(a0, 0)), color="C1", ls=":", label="racine(a_0)")
        a.set_xlabel("Z")
        a.set_ylabel("electrons par noeud")
        a.set_title("terme constant : a_0 = (%.0f e)^2, k_B = %.3g e^2" % (np.sqrt(max(a0, 0)), kB), fontsize=10)
        a.legend(fontsize=8)
        a = ax[1, 0]
        for z in zs:
            a.plot(range(1, L + 1), res[z]["rho"][1:], "-", lw=0.8, color=col[z])
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xlabel("ecart entre noeuds")
        a.set_ylabel("autocorrelation du residu reduit")
        a.set_title("par Z (couleur : Z)", fontsize=10)
        a = ax[1, 1]
        for b in range(4):
            a.plot(range(1, L + 1), rho_lvl[b][1:], "-", lw=1.0, label="n %.2g-%.2g e" % (lvl_edges[b], lvl_edges[b + 1]))
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xlabel("ecart entre noeuds")
        a.set_ylabel("autocorrelation du residu reduit")
        a.set_title("par quart de charge locale (tous Z)", fontsize=10)
        a.legend(fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(2, 4, figsize=(18, 8))
        for a, key, lab in ((ax[0, 0], "var_tab", "variance de r / sigma_loc table (corps)"),
                            (ax[0, 1], "aplat", "aplatissement (3 = gaussien)"),
                            (ax[0, 2], "var_vertex_rel", "variance au vertex / corps"),
                            (ax[1, 0], "eps_sig", "fin de trace : sigma robuste (mm)"),
                            (ax[1, 1], "dxd_sig", "vertex : sigma robuste (mm)"),
                            (ax[1, 2], "zeros_fin_moy", "noeuds nuls en fin de profil (moyenne)"),
                            (ax[0, 3], "frac_zeros_fin", "fraction de profils finissant par un zero"),
                            (ax[1, 3], "asym", "asymetrie du residu reduit")):
            a.plot(zs, [res[z][key] for z in zs], "ko-", ms=3)
            a.set_xlabel("Z")
            a.set_ylabel(lab)
        ax[0, 1].axhline(3.0, color="C3", ls=":")
        ax[0, 0].axhline(1.0, color="C3", ls=":")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for z in zs[::max(1, len(zs) // 8)]:
            e = res[z]["eps"]
            lo, hi = np.percentile(e, [1, 99])
            ax[0].hist(e, bins=60, range=(lo, hi), histtype="step", density=True, color=col[z], label="Z %d" % z)
        ax[0].set_xlabel("position de la fin de trace / x_fin + decalage (mm)")
        ax[0].legend(fontsize=7)
        ax[1].plot(zs, [res[z]["eps_med"] for z in zs], "ko-", ms=3)
        ax[1].set_xlabel("Z")
        ax[1].set_ylabel("mediane (mm)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # partie 3 : t = r / sigma_loc par tranche de distance a la fin
        fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
        xc = np.arange(nb)
        for z in zs:
            R3 = np.array(fin[z], dtype=float)
            for a, c, lab in ((ax[0], 1, "variance de t"), (ax[1], 2, "sigma robuste^2 de t"),
                              (ax[2], 3, "rho1 de t"), (ax[3], 4, "rho2 de t")):
                a.plot(xc, R3[:, c], "o-", ms=3, lw=0.8, color=col[z])
                a.set_ylabel(lab)
        for a in ax:
            a.set_xticks(xc)
            a.set_xticklabels(labels, rotation=45, fontsize=7)
            a.set_xlabel("distance a la fin (cm)")
        ax[0].set_title("couleur : Z" + ("" if not (has_knee and knees) else
                                         " ; debut du lissage relache : d median %.2f cm" % float(np.median(knees))),
                        fontsize=9)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("[fluct_diag] rapport : %s.txt, figures : %s.pdf" % (cfg["output"], cfg["output"]))


if __name__ == "__main__":
    main()
