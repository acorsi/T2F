#!/usr/bin/env python3
"""
bank_test.py : PROTOTYPE de generation "table + banque de fluctuations", et test par classifieur (C2ST).

Idee : la forme moyenne depend de Z (table par Z) ; les fluctuations d'un profil (decalage de la chute, echelle,
fin de trace, bruit noeud par noeud, vertex) viennent surtout du detecteur et de la reco : on les mesure sur tous
les profils etiquetes, en unites reduites, et on les "transplante" d'un profil donneur sur la table du Z demande.

Separation des donnees : les evenements [0, n_events_bank) servent aux tables (./table_profil avec
n_events = n_events_bank) et a la banque ; les evenements suivants donnent la population de reference (un fragment
par evenement, tire au hasard). Pour cette population, trois generateurs :
  table      : modele actuel des tables (bruit gaussien filtre, comme gen_from_table.py) ;
  banque     : table + fluctuations d'un donneur de longueur voisine, de n'importe quel Z, chaque donneur utilise une
               seule fois tant que possible (taux de reutilisation affiche) ;
  banque_aZ  : idem, donneur d'un AUTRE Z que le fragment (teste la mise en commun entre Z, utile aux Z rares).
Chacun est compare a la reference reco par le C2ST de adv_test.py (memes variables, meme classifieur).

Usage (depuis le dossier table_profil) :
    python3 py/bank_test.py py/bank_test.cfg

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    reco_file      =              fichier h5 de reco_profil (obligatoire)
    table_dir      =              tables completes construites avec n_events = n_events_bank (obligatoire)
    n_events_bank  =              evenements [0, n) pour la banque ; les suivants pour la reference (obligatoire)
    Z_list         =              Z testes (obligatoire)
    n_max          = 20000        profils de reference au plus par Z
    n_voisins      = 50           le donneur est tire parmi les n_voisins profils de la banque de longueur la plus
                                  proche (et suffisante)
    n_folds        = 5
    n_importance   = 8
    seed           = 12345
    output         = bank_test    <output>.txt et <output>.pdf

Banque : pour chaque profil etiquete et contenu des evenements de la banque (un fragment par evenement, au hasard),
avec la table de son Z (q_in, sigma_in : parametres d'entree du generateur) :
  - ancrage et abscisse x comme table_profil ; decalage sh (moindres carres sur la chute, gabarit q_in) et echelle g
    (moindres carres sur le corps de la trace) ;
  - delta_mm = 10 A sh, et z_delta = delta_mm / sigma_delta_reco(Z), z_g = (g - 1) / sigma_g_reco(Z) (mesures reco
    de l'en-tete) ;
  - fin de trace : eps_mm = 10 A (x_fin_profil - x_fin_table - sh), x_fin_profil = fin du profil (r = 0) ;
  - vertex : dxd_mm = 10 A (x_vertex - x_d modele), ecart entre le vertex du donneur et le depart que donne le
    modele pour son energie (le bruit deplace le point de depart) ;
  - bruit e_m = (q_m - g q_in(x_m - sh)) / max(sigma_in(x_m), 0.1 sigma_corps) (plancher : le bruit reste defini
    au-dela du support de q_in, en fin de trace).
Generation pour (Z, A, KE) : delta_mm = z_delta sigma_delta_reco(Z), g = 1 + z_g sigma_g_reco(Z), depart x_d comme la
table plus dxd_mm / (10 A), fin du profil en x_fin + sh + eps_mm / (10 A), M = arrondi((x_d - fin) / (delta / A)) noeuds ; bruit : les 3
premiers noeuds prennent e_0..e_2 du donneur (vertex), les autres la fin de sa sequence (alignee sur la fin de trace) ;
q = g q_in(x - sh) + sigma_in(x) e, borne a 0, integrale imposee a KE / W.

Necessite numpy, h5py, scikit-learn, matplotlib et adv_test.py (meme dossier).
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adv_test as adv  # noqa: E402

CFG_KEYS = {"reco_file": None, "table_dir": None, "n_events_bank": None, "Z_list": None, "n_max": "20000",
            "n_voisins": "50", "n_folds": "5", "n_importance": "8", "seed": "12345", "output": "bank_test"}
N_VERTEX = 3


def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[bank_test] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[bank_test] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[bank_test] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[bank_test] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[bank_test] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        cfg["Z_list"] = [int(s) for s in cfg["Z_list"].split(",") if s.strip()]
        for k in ("n_events_bank", "n_max", "n_voisins", "n_folds", "n_importance", "seed"):
            cfg[k] = int(cfg[k])
    except ValueError as err:
        sys.exit("[bank_test] valeur illisible dans %s : %s" % (path, err))
    return cfg


# ------------------------------------------------------------------ tables
def read_table(path):
    hdr, reco = {}, {}
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            t = line[1:].split()
            if t[:2] == ["h", "="]:
                hdr["h"] = np.array([float(v) for v in t[2:]])
                continue
            target = hdr
            if t and t[0] == "mesure_reco":
                target = reco
            elif t and t[0] in ("mesure_generee", "rho_entree", "rho_filtre"):
                continue
            for i in range(len(t) - 2):
                if t[i + 1] == "=":
                    try:
                        target[t[i]] = float(t[i + 2])
                    except ValueError:
                        pass
    d = np.loadtxt(path, comments="#", ndmin=2)
    return {"hdr": hdr, "reco": reco, "x": d[:, 0], "q": d[:, 2], "s": d[:, 3]}


def load_tables(table_dir):
    T = {}
    for z in range(1, 121):
        p = os.path.join(table_dir, "profil_Z%d.dat" % z)
        if os.path.isfile(p):
            T[z] = read_table(p)
    if not T:
        sys.exit("[bank_test] aucune table dans %s" % table_dir)
    # dispersions mesurees sur la reco (normalisation de delta et g) ; Z synthetises : Z mesure le plus proche
    measured = [z for z in T if "delta_sigma_mm" in T[z]["reco"] and "g_sigma" in T[z]["reco"]]
    if not measured:
        sys.exit("[bank_test] aucune table avec mesure_reco dans %s" % table_dir)
    for z in T:
        zz = min(measured, key=lambda m: (abs(m - z), m))
        T[z]["sd_reco"] = T[zz]["reco"]["delta_sigma_mm"]
        T[z]["sg_reco"] = T[zz]["reco"]["g_sigma"]
    return T


# ------------------------------------------------------------------ profils
def load_profiles(path):
    with h5py.File(path, "r") as f:
        delta = float(f.attrs["delta"])
        off = np.array(f["prof_off"], dtype=np.int64)
        nn = np.array(f["n_nodes"], dtype=np.int64)
        val = np.array(f["prof_val"], dtype=float)
        fZ = np.array(f["frag_Z"], dtype=np.int64)
        fA = np.array(f["frag_A"], dtype=np.int64)
        notc = np.array(f["not_contained"], dtype=np.int64)
    return delta, off, nn, val, fZ, fA, notc


def pick_one_per_event(ev_range, fZ, fA, notc, nn, rng):
    """(evenement, fragment) : un fragment par evenement tire au hasard, garde s'il est etiquete, contenu, >= 3 noeuds"""
    out = []
    for i in ev_range:
        k = int(rng.integers(2))
        if fA[i, k] > 0 and notc[i, k] == 0 and nn[i, k] >= 3:
            out.append((i, k))
    return out


def prof_values(i, k, off, nn, val):
    s = off[i] + (nn[i, 0] if k == 1 else 0)
    return val[s:s + nn[i, k]]


def anchor_x(v, A, delta, Q_ref):
    """abscisse x des noeuds (x = r/A - x_ancrage) et x de la fin du profil ; None si integrale < Q_ref"""
    n = len(v)
    u = v[::-1]
    xx = delta * np.arange(0, n + 1) / A
    qq = np.concatenate([[0.0], u])
    I = np.concatenate([[0.0], np.cumsum(0.5 * (qq[1:] + qq[:-1]) * np.diff(xx))])
    if I[-1] < Q_ref:
        return None
    j = int(np.searchsorted(I, Q_ref))
    hseg, qa, qb, R = xx[j] - xx[j - 1], qq[j - 1], qq[j], Q_ref - I[j - 1]
    a2 = 0.5 * (qb - qa) / hseg
    den = qa + np.sqrt(max(qa * qa + 4 * a2 * R, 0.0))
    t = 2 * R / den if den > 0 else 0.0
    xa = xx[j - 1] + min(max(t, 0.0), hseg)
    xnodes = (delta * (n - np.arange(n)) / A) - xa          # noeud m a r = (n - m) delta
    return xnodes, -xa


def fit_shift_scale(xn, v, tab, A):
    """decalage sh (cm/u) par moindres carres sur la chute (gabarit q_in), puis echelle g sur le corps"""
    xt, qt = tab["x"], tab["q"]
    qmax = qt.max()
    # zone de chute du gabarit : de 10 a 90 % du maximum, cote fin, elargie de 2 noeuds
    above10 = np.nonzero(qt >= 0.1 * qmax)[0]
    above90 = np.nonzero(qt >= 0.9 * qmax)[0]
    if len(above10) == 0 or len(above90) == 0:
        return np.nan, np.nan
    dxn = tab["hdr"]["delta"] / A
    lo, hi = xt[above10[0]] - 2 * dxn, xt[above90[0]] + 2 * dxn
    sel = (xn >= lo - 1.0 / A) & (xn <= hi + 1.0 / A)
    if sel.sum() < 3:
        return np.nan, np.nan
    xs, vs = xn[sel], v[sel]
    D = 1.0 / A                                               # +- 2 pads de 5 mm = 10 mm, en cm/u : 1 cm / A
    shifts = np.linspace(-D, D, 201)
    pred = np.interp((xs[None, :] - shifts[:, None]).ravel(), xt, qt, left=0.0, right=qt[-1]).reshape(len(shifts), -1)
    F = ((vs[None, :] - pred) ** 2).sum(axis=1)
    k = int(np.argmin(F))
    sh = shifts[k]
    if 0 < k < len(shifts) - 1:
        den = F[k - 1] - 2 * F[k] + F[k + 1]
        if den > 0:
            sh += 0.5 * (shifts[1] - shifts[0]) * (F[k - 1] - F[k + 1]) / den
    t = np.interp(xn - sh, xt, qt, left=0.0, right=qt[-1])
    body = t >= 0.5 * qmax
    if body.sum() < 3:
        return sh, np.nan
    g = float((v[body] * t[body]).sum() / (t[body] ** 2).sum())
    return sh, g


FLOOR = 0.1


def sig_eff(tab, x):
    """sigma_in(x) avec un plancher FLOOR x sigma du corps : le bruit reste defini au-dela du support de q_in (fin de
    trace), ou la reco peut avoir de petites valeurs non nulles"""
    if "s_body" not in tab:
        body = tab["q"] >= 0.5 * tab["q"].max()
        tab["s_body"] = float(np.median(tab["s"][body])) if body.any() else float(tab["s"].max())
    s = np.interp(x, tab["x"], tab["s"], left=0.0, right=tab["s"][-1])
    return np.maximum(s, FLOOR * tab["s_body"])


def build_bank(events, delta, off, nn, val, fZ, fA, T):
    bank = []
    for i, k in events:
        z = int(fZ[i, k])
        if z not in T:
            continue
        tab = T[z]
        A = int(fA[i, k])
        v = prof_values(i, k, off, nn, val)
        r = anchor_x(v, A, delta, tab["hdr"]["Q_ref"])
        if r is None:
            continue
        xn, x_end = r
        sh, g = fit_shift_scale(xn, v, tab, A)
        if not (np.isfinite(sh) and np.isfinite(g)):
            continue
        mean = g * np.interp(xn - sh, tab["x"], tab["q"], left=0.0, right=tab["q"][-1])
        sig = sig_eff(tab, xn)
        e = (v - mean) / sig
        # position du vertex du donneur par rapport au depart que donnerait le modele pour son energie
        c_d = delta * (0.5 * v[0] + v[1:].sum()) / A
        dxd_mm = 10.0 * A * (xn[0] - x_start(tab, g, sh, c_d))
        bank.append({"dxd_mm": dxd_mm, "Z": z, "n": len(v), "zd": 10.0 * A * sh / tab["sd_reco"] if tab["sd_reco"] > 0 else 0.0,
                     "zg": (g - 1.0) / tab["sg_reco"] if tab["sg_reco"] > 0 else 0.0,
                     "eps_mm": 10.0 * A * (x_end - tab["hdr"]["x_fin"] - sh), "e": e})
    return bank


# ------------------------------------------------------------------ generateurs
def x_start(tab, g, sh, c):
    xs, qs = tab["x"] + sh, g * tab["q"]
    I = np.concatenate([[0.0], np.cumsum(0.5 * (qs[1:] + qs[:-1]) * np.diff(xs))])
    if c >= I[-1]:
        return xs[-1]
    j = int(np.searchsorted(I, c))
    hseg, qa, qb, R = xs[j] - xs[j - 1], qs[j - 1], qs[j], c - I[j - 1]
    a2 = 0.5 * (qb - qa) / hseg
    den = qa + np.sqrt(max(qa * qa + 4 * a2 * R, 0.0))
    t = 2 * R / den if den > 0 else 0.0
    return xs[j - 1] + min(max(t, 0.0), hseg)


def finish(tab, g, sh, xm, b, KE, W, delta, floor=False):
    mean = g * np.interp(xm - sh, tab["x"], tab["q"], left=0.0, right=tab["q"][-1])
    sig = sig_eff(tab, xm) if floor else np.interp(xm, tab["x"], tab["s"], left=0.0, right=tab["s"][-1])
    q = np.clip(mean + sig * b, 0.0, None)
    I_e = delta * (0.5 * q[0] + q[1:].sum()) if len(q) else 0.0
    if I_e > 0:
        q = q * (KE * 1e6 / W) / I_e
    return q


def gen_table(tab, A, KE, rng):
    """modele actuel (algorithme de gen_from_table.py / README section 6)"""
    h = tab["hdr"]
    W, delta = h["W"], h["delta"]
    c = KE * 1e6 / (W * A)
    z1, z2 = rng.normal(), rng.normal()
    rho = h["corr_delta_g"]
    g = h["g_moyenne"] + h["g_sigma"] * (rho * z1 + np.sqrt(max(0.0, 1 - rho * rho)) * z2)
    sh = h["delta_sigma_mm"] * z1 / (10.0 * A)
    xd = x_start(tab, g, sh, c)
    dxn = delta / A
    M = int(np.floor((xd - (tab["x"][0] + sh)) / dxn)) + 1
    xm = xd - dxn * np.arange(max(M, 0))
    xm = xm[xm - sh > h["x_fin"]]
    hh = h["h"]
    K = (len(hh) - 1) // 2
    b = np.convolve(rng.normal(size=len(xm) + 2 * K), hh, mode="valid")
    return finish(tab, g, sh, xm, b, KE, W, delta)


class Bank:
    """banque de donneurs ; chaque donneur n'est utilise qu'une fois tant que c'est possible (un donneur reutilise
    donne des profils generes qui partagent exactement le meme bruit, ce que le classifieur reconnait)"""
    def __init__(self, bank):
        self.b = bank
        self.n = np.array([d["n"] for d in bank])
        self.Z = np.array([d["Z"] for d in bank])
        self.order = np.argsort(self.n, kind="stable")
        self.reset()

    def reset(self):
        self.used = np.zeros(len(self.b), dtype=bool)
        self.n_draw = 0
        self.n_reuse = 0

    def draw(self, M_need, z_excl, n_vois, rng):
        """donneur inutilise de longueur >= M_need la plus proche (tirage parmi n_vois) ; z_excl : Z interdit"""
        self.n_draw += 1
        ns = self.n[self.order]
        j0 = int(np.searchsorted(ns, M_need))
        base = self.order[j0:]
        if len(base) == 0:                                    # aucun donneur assez long : les plus longs
            base = self.order[::-1]
        if z_excl is not None:
            base = base[self.Z[base] != z_excl]
        cand = base[~self.used[base]]
        if len(cand) == 0:                                    # tous utilises : reutilisation (comptee)
            cand = base
            self.n_reuse += 1
        j = int(cand[int(rng.integers(min(n_vois, len(cand))))])
        self.used[j] = True
        return self.b[j]


def gen_bank(tab, A, KE, bank, z_excl, n_vois, rng):
    h = tab["hdr"]
    W, delta = h["W"], h["delta"]
    c = KE * 1e6 / (W * A)
    dxn = delta / A
    # longueur estimee sans fluctuation, pour choisir un donneur assez long
    xd0 = x_start(tab, 1.0, 0.0, c)
    M0 = int(round((xd0 - h["x_fin"]) / dxn))
    d = bank.draw(M0 + 2, z_excl, n_vois, rng)
    sh = d["zd"] * tab["sd_reco"] / (10.0 * A)
    g = 1.0 + d["zg"] * tab["sg_reco"]
    xd = x_start(tab, g, sh, c) + d["dxd_mm"] / (10.0 * A)
    x_end = h["x_fin"] + sh + d["eps_mm"] / (10.0 * A)
    M = max(int(round((xd - x_end) / dxn)), 3)
    # grille des noeuds calee sur la fin de trace (comme le donneur : la fin est a n_nodes delta du vertex) ; le
    # vertex tombe a moins d'un demi-noeud de x_d, l'ecart d'energie est repris par l'integrale imposee
    xm = x_end + dxn * (M - np.arange(M))
    e = d["e"]
    b = np.zeros(M)
    nv = min(N_VERTEX, M, len(e))
    b[:nv] = e[:nv]
    rest = M - nv
    take = min(rest, len(e) - nv)
    if take > 0:
        b[M - take:] = e[len(e) - take:]                      # aligne sur la fin de trace
    return finish(tab, g, sh, xm, b, KE, W, delta, floor=True)


# ------------------------------------------------------------------ principal
def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "bank_test.cfg")
    rng = np.random.default_rng(cfg["seed"])
    T = load_tables(cfg["table_dir"])
    delta, off, nn, val, fZ, fA, notc = load_profiles(cfg["reco_file"])
    n_ev = len(nn)
    nb = cfg["n_events_bank"]
    if not (0 < nb < n_ev):
        sys.exit("[bank_test] n_events_bank doit etre dans ]0, %d[" % n_ev)
    for z in cfg["Z_list"]:
        if z not in T:
            sys.exit("[bank_test] pas de table pour Z = %d dans %s" % (z, cfg["table_dir"]))
    W = T[cfg["Z_list"][0]]["hdr"]["W"]

    ev_bank = pick_one_per_event(range(0, nb), fZ, fA, notc, nn, rng)
    ev_ref = pick_one_per_event(range(nb, n_ev), fZ, fA, notc, nn, rng)
    bank = Bank(build_bank(ev_bank, delta, off, nn, val, fZ, fA, T))
    bank_aZ = Bank(bank.b)
    print("[bank_test] banque : %d profils (evenements 0 a %d) ; reference : evenements %d a %d"
          % (len(bank.b), nb - 1, nb, n_ev - 1))
    zs, cnt = np.unique(bank.Z, return_counts=True)
    print("[bank_test] banque par Z : " + ", ".join("%d:%d" % (a, b) for a, b in zip(zs, cnt)))

    acfg = {"W_eV": W, "eps_ref": T[cfg["Z_list"][0]]["hdr"]["eps_ref"], "masquer_zeros_fin": 0,
            "n_folds": cfg["n_folds"]}
    names = adv.feature_names(0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    lines = ["# bank_test : reco %s, tables %s, banque = evenements [0, %d), reference = la suite"
             % (cfg["reco_file"], cfg["table_dir"], nb),
             "# AUC reco/genere (0.5 = indiscernable) : table = modele actuel ; banque = table + fluctuations d'un donneur ;",
             "#   banque_aZ = donneur d'un autre Z ; temoin = reco contre reco"]
    with PdfPages(cfg["output"] + ".pdf") as pdf:
        for z in cfg["Z_list"]:
            ref = [(i, k) for i, k in ev_ref if fZ[i, k] == z]
            if cfg["n_max"] > 0 and len(ref) > cfg["n_max"]:
                ref = [ref[j] for j in sorted(rng.choice(len(ref), cfg["n_max"], replace=False))]
            if len(ref) < 50:
                print("[bank_test] Z = %d : %d profils de reference, saute" % (z, len(ref)))
                continue
            tab = T[z]
            bank.reset()
            bank_aZ.reset()
            R, G = [], {"table": [], "banque": [], "banque_aZ": []}
            for i, k in ref:
                v = prof_values(i, k, off, nn, val)
                A = int(fA[i, k])
                KE = W * delta * (0.5 * v[0] + v[1:].sum()) * 1e-6
                R.append((A, v))
                G["table"].append((A, gen_table(tab, A, KE, rng)))
                G["banque"].append((A, gen_bank(tab, A, KE, bank, None, cfg["n_voisins"], rng)))
                G["banque_aZ"].append((A, gen_bank(tab, A, KE, bank_aZ, z, cfg["n_voisins"], rng)))
            XR = adv.build_matrix(R, delta, acfg)
            perm = rng.permutation(len(XR))
            hlf = len(XR) // 2
            auc_t, sauc_t, _, _, _ = adv.c2st(XR[perm[:hlf]], XR[perm[hlf:2 * hlf]], acfg, rng, False)
            res = {}
            for name in ("table", "banque", "banque_aZ"):
                XG = adv.build_matrix(G[name], delta, acfg)
                auc, sauc, imp, _, _ = adv.c2st(XR, XG, acfg, rng, True)
                res[name] = (auc, sauc, imp, XG)
            msg = ("[bank_test] Z = %d : %d profils ; AUC table %.3f +- %.3f, banque %.3f +- %.3f, banque_aZ %.3f +- %.3f ; temoin %.3f"
                   " ; donneurs reutilises %.1f %% / %.1f %%"
                   % (z, len(R), res["table"][0], res["table"][1], res["banque"][0], res["banque"][1],
                      res["banque_aZ"][0], res["banque_aZ"][1], auc_t,
                      100.0 * bank.n_reuse / max(bank.n_draw, 1), 100.0 * bank_aZ.n_reuse / max(bank_aZ.n_draw, 1)))
            print(msg)
            lines.append(msg)
            for name in ("table", "banque", "banque_aZ"):
                imp = res[name][2]
                order = np.argsort(-imp[0])
                lines.append("#   %-9s : " % name + ", ".join("%s %.3f" % (names[j], imp[0][j])
                                                            for j in order[:cfg["n_importance"]]))
            # figure : quelques variables, reco et trois generateurs
            fig, ax = plt.subplots(3, 3, figsize=(13, 10))
            show = ["zeros_fin", "chute_10", "chute_25", "vertex_q0_moy5", "vertex_q1_q2", "res_rho1", "res_rho3",
                    "res_rho7", "res_sigma"]
            for kk, nm in enumerate(show):
                a = ax[kk // 3, kk % 3]
                j = names.index(nm)
                allv = np.concatenate([XR[:, j]] + [res[n][3][:, j] for n in res])
                allv = allv[np.isfinite(allv)]
                lo, hi = np.percentile(allv, [0.5, 99.5])
                if hi <= lo:
                    lo, hi = lo - 0.5, hi + 0.5
                bins = 60 if nm != "zeros_fin" else np.arange(-0.5, 8.5, 1.0)
                rng_h = (lo, hi) if nm != "zeros_fin" else None
                for lab, X, col in (("reco", XR, "k"), ("table", res["table"][3], "C3"),
                                    ("banque", res["banque"][3], "C0"), ("banque_aZ", res["banque_aZ"][3], "C2")):
                    vv = X[:, j]
                    a.hist(vv[np.isfinite(vv)], bins=bins, range=rng_h, histtype="step", color=col, density=True,
                           label=lab)
                a.set_xlabel(nm)
                if kk == 0:
                    a.set_title("Z = %d : AUC table %.3f, banque %.3f, autre Z %.3f (temoin %.3f)"
                                % (z, res["table"][0], res["banque"][0], res["banque_aZ"][0], auc_t), fontsize=9)
                a.legend(fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    with open(cfg["output"] + ".txt", "w") as g:
        g.write("\n".join(lines) + "\n")
    print("[bank_test] rapport : %s.txt, figures : %s.pdf" % (cfg["output"], cfg["output"]))


if __name__ == "__main__":
    main()
