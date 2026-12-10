#!/usr/bin/env python3
"""
adv_test.py : test a deux echantillons par classifieur (C2ST, "adversarial validation") entre les profils
reconstruits et les profils generes depuis les tables (gen_from_table.py, meme population Z, A, KE).

Pour chaque Z, un classifieur (gradient boosting, scikit-learn) apprend a distinguer reco et genere a partir de
variables resumees calculees de la meme facon sur les deux. L'AUC sur des echantillons de test (validation croisee)
mesure la difference : 0.5 = indiscernable. Temoin : meme test entre deux moities tirees au hasard de la reco (niveau
0.5 reel avec la statistique disponible). Les variables qui trahissent la generation sont classees par importance
(perte d'AUC quand la variable est melangee).

Usage (depuis le dossier table_profil) :
    python3 py/adv_test.py py/adv_test.cfg

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    reco_file      =                 fichier h5 de reco_profil (obligatoire)
    gen_file       =                 fichier h5 de gen_from_table.py, genere depuis reco_file (obligatoire)
    Z_list         =                 Z a tester, separes par des virgules (obligatoire)
    W_eV           = 26.0
    eps_ref        = 0.2             ancrage (MeV/u), comme table_profil
    masquer_zeros_fin = 0            1 : noeuds nuls en fin de profil retires des deux cotes avant le calcul des
                                     variables, et variables de zeros en fin retirees (difference deja connue)
    n_folds        = 5               validation croisee
    n_max          = 20000           profils au plus par cote et par Z (tirage aleatoire) ; 0 = tous
    n_importance   = 12              variables affichees par ordre d'importance
    seed           = 12345
    output         = adv_test        prefixe des sorties : <output>.txt (rapport), <output>.pdf (figures)
    aberrants_dir  =                 dossier des listes aberrants_Z<Z>.txt (noise_check avec one_fragment = 0) :
                                     ces profils sont retires de la reco ; vide = aucun

Selection : fragments etiquetes, contenus, du Z, avec au moins 3 noeuds (memes fragments que gen_from_table.py).

Variables par profil (q_m aux noeuds, m = 0 au vertex, pas delta) :
  - conditionnement : A, KE/A apparent (meme distribution des deux cotes) ;
  - longueur : noeuds, zeros en fin de profil, noeuds nuls dans la trace ;
  - vertex : q_0 / q_2, q_1 / q_2, q_0 / moyenne(q_0..q_4) ;
  - chute : distance a la fin (en noeuds) des franchissements de 10, 25, 50, 75, 90 % du niveau de reference
    (moyenne glissante maximale sur les 15 derniers noeuds) ; ce niveau / KE ;
  - profil ancre : q (e-/cm) aux abscisses x - x_ancrage = -0.015 .. 0.02 cm/u (x = r/A, ancrage ou l'integrale
    depuis la fin vaut eps_ref / W, comme table_profil) ;
  - bruit : residu relatif au lissage (moyenne glissante sur 5 noeuds) dans le corps de la trace (q lisse
    > 0.5 max, a 3 noeuds au moins des extremites) : ecart-type, asymetrie, aplatissement, fraction > 2 sigma,
    autocorrelations aux ecarts 1 .. 15 noeuds, et ecart-type des differences premieres.

Necessite numpy, h5py, scikit-learn, matplotlib.
"""
import os
import sys

import h5py
import numpy as np

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
except ImportError:
    sys.exit("[adv_test] scikit-learn absent : conda install scikit-learn (ou pip install scikit-learn)")

CFG_KEYS = {"reco_file": None, "gen_file": None, "Z_list": None, "W_eV": "26.0", "eps_ref": "0.2",
            "masquer_zeros_fin": "0", "n_folds": "5", "n_max": "20000", "n_importance": "12", "seed": "12345",
            "output": "adv_test", "aberrants_dir": ""}
X_ANCRE = [-0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015, 0.020]
MAX_LAG = 15


def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[adv_test] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[adv_test] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[adv_test] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[adv_test] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[adv_test] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        cfg["Z_list"] = [int(s) for s in cfg["Z_list"].split(",") if s.strip()]
        for k in ("W_eV", "eps_ref"):
            cfg[k] = float(cfg[k])
        for k in ("masquer_zeros_fin", "n_folds", "n_max", "n_importance", "seed"):
            cfg[k] = int(cfg[k])
    except ValueError as err:
        sys.exit("[adv_test] valeur illisible dans %s : %s" % (path, err))
    if not cfg["Z_list"]:
        sys.exit("[adv_test] Z_list vide")
    if cfg["n_folds"] < 2:
        sys.exit("[adv_test] n_folds doit etre >= 2")
    return cfg


def load(path, zs, exclude=None):
    """profils etiquetes, contenus, des Z demandes, >= 3 noeuds : {Z: [(A, valeurs), ...]}, delta ;
    exclude : indices plats (2 x evenement + fragment) a retirer"""
    if not os.path.isfile(path):
        sys.exit("[adv_test] fichier introuvable : %s" % path)
    with h5py.File(path, "r") as f:
        delta = float(f.attrs["delta"])
        off = np.array(f["prof_off"], dtype=np.int64)
        nn = np.array(f["n_nodes"], dtype=np.int64)
        val = np.array(f["prof_val"], dtype=float)
        fZ = np.array(f["frag_Z"], dtype=np.int64).ravel()
        fA = np.array(f["frag_A"], dtype=np.int64).ravel()
        notc = np.array(f["not_contained"], dtype=np.int64).ravel()
    start = np.stack([off[:-1], off[:-1] + nn[:, 0]], axis=1).ravel()
    nflat = nn.ravel()
    out = {}
    for z in zs:
        idx = np.nonzero((fZ == z) & (fA > 0) & (notc == 0) & (nflat >= 3))[0]
        if exclude:
            idx = np.array([i for i in idx if int(i) not in exclude], dtype=np.int64)
        out[z] = [(int(fA[i]), val[start[i]:start[i] + nflat[i]].copy()) for i in idx]
    return out, delta


def read_aberrants(d):
    """profils ecartes par le garde-fou (fichiers aberrants_Z<Z>.txt de table_profil) : ensemble des indices
    plats 2 x evenement + fragment ; d vide : ensemble vide"""
    out = set()
    if not d:
        return out
    if not os.path.isdir(d):
        sys.exit("dossier des profils aberrants introuvable : %s" % d)
    names = [n for n in os.listdir(d) if n.startswith("aberrants_Z") and n.endswith(".txt")]
    if not names:
        sys.exit("aucun fichier aberrants_Z<Z>.txt dans %s" % d)
    for n in names:
        with open(os.path.join(d, n)) as g:
            for line in g:
                if line.startswith("#") or not line.strip():
                    continue
                t = line.split()
                out.add(2 * int(t[0]) + int(t[1]))
    return out


def moving_avg(v, w):
    k = np.ones(w) / w
    return np.convolve(np.pad(v, (w // 2, w // 2), mode="edge"), k, mode="valid")


def autocorr(r, lag):
    if len(r) <= lag + 2:
        return np.nan
    a, b = r[:-lag], r[lag:]
    sa, sb = a.std(), b.std()
    if sa <= 0 or sb <= 0:
        return np.nan
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def feature_names(masquer):
    n = ["A", "KE_sur_A", "noeuds"]
    if not masquer:
        n += ["zeros_fin"]
    n += ["noeuds_nuls_trace", "vertex_q0_q2", "vertex_q1_q2", "vertex_q0_moy5"]
    n += ["chute_%d" % p for p in (10, 25, 50, 75, 90)] + ["niveau_sur_KE"]
    n += ["q_ancre_%+.3f" % xa for xa in X_ANCRE]
    n += ["res_sigma", "res_asym", "res_aplat", "res_frac_2sigma", "res_diff_sigma"]
    n += ["res_rho%d" % k for k in range(1, MAX_LAG + 1)]
    return n


def features(A, v, delta, W, eps_ref, masquer):
    """vecteur de variables d'un profil (meme calcul pour reco et genere)"""
    v = np.asarray(v, dtype=float)
    tz = 0
    while tz < len(v) and v[len(v) - 1 - tz] == 0.0:
        tz += 1
    if masquer and tz > 0:
        v = v[:len(v) - tz]
    n = len(v)
    nanv = [np.nan] * len(feature_names(masquer))
    if n < 3:
        return nanv
    Q = delta * (0.5 * v[0] + v[1:].sum())                     # e-
    KEsA = W * Q * 1e-6 / A                                     # MeV/u
    f = [A, KEsA, n]
    if not masquer:
        f.append(tz)
    f.append(int(np.sum(v[:max(n - tz, 0)] == 0.0)))
    # vertex
    q2 = v[2] if v[2] > 0 else np.nan
    f += [v[0] / q2, v[1] / q2, v[0] / max(v[:5].mean(), 1e-30)]
    # chute : depuis la fin ; u = profil vu depuis la fin, u[0] = dernier noeud, a 1 noeud de la fin (r = delta)
    u = v[::-1]
    ref = moving_avg(u[:min(15, n)], 3).max() if n >= 3 else np.nan
    for p in (0.10, 0.25, 0.50, 0.75, 0.90):
        lev = p * ref
        j = int(np.argmax(u >= lev)) if np.any(u >= lev) else -1
        if j < 0:
            f.append(np.nan)
        elif j == 0:
            f.append(1.0 * u[0] / lev if lev > 0 else np.nan)   # deja au-dessus au dernier noeud
        else:
            f.append(j + (lev - u[j - 1]) / (u[j] - u[j - 1]))   # en noeuds depuis le dernier noeud
    f.append(ref / max(Q, 1e-30))
    # profil ancre : r = 0 a la fin, r_j = j delta (j = 1 .. n) pour u[j-1] ; integrale depuis la fin, en x = r/A
    r = delta * np.arange(0, n + 1)
    qq = np.concatenate([[0.0], u])
    xx = r / A
    I = np.concatenate([[0.0], np.cumsum(0.5 * (qq[1:] + qq[:-1]) * np.diff(xx))])
    Q_ref = eps_ref * 1e6 / W
    if I[-1] >= Q_ref:
        j = int(np.searchsorted(I, Q_ref))
        hseg, qa, qb, R = xx[j] - xx[j - 1], qq[j - 1], qq[j], Q_ref - I[j - 1]
        a2 = 0.5 * (qb - qa) / hseg
        disc = qa * qa + 4 * a2 * R
        t = 2 * R / (qa + np.sqrt(max(disc, 0.0))) if (qa + np.sqrt(max(disc, 0.0))) > 0 else 0.0
        xa0 = xx[j - 1] + min(max(t, 0.0), hseg)
        for xa in X_ANCRE:
            xv = xa0 + xa
            f.append(float(np.interp(xv, xx, qq)) if xv <= xx[-1] else np.nan)
    else:
        f += [np.nan] * len(X_ANCRE)
    # bruit dans le corps de la trace
    s = moving_avg(v, 5)
    body = np.nonzero(s > 0.5 * s.max())[0]
    body = body[(body >= 3) & (body <= n - 4)]
    if len(body) >= 8:
        res = (v[body] - s[body]) / s[body]
        sd = res.std()
        m = res - res.mean()
        f += [sd, float(np.mean(m ** 3) / sd ** 3) if sd > 0 else np.nan,
              float(np.mean(m ** 4) / sd ** 4) if sd > 0 else np.nan,
              float(np.mean(np.abs(m) > 2 * sd)) if sd > 0 else np.nan,
              float(np.std(np.diff(v[body]) / s[body][1:]))]
        f += [autocorr(res, k) for k in range(1, MAX_LAG + 1)]
    else:
        f += [np.nan] * (5 + MAX_LAG)
    return f


def build_matrix(profs, delta, cfg):
    return np.array([features(A, v, delta, cfg["W_eV"], cfg["eps_ref"], cfg["masquer_zeros_fin"])
                     for A, v in profs], dtype=float)


def c2st(X0, X1, cfg, rng, want_importance):
    """AUC (moyenne, ecart-type sur les plis) ; importances (perte d'AUC par melange) sur le premier pli"""
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(len(X0)), np.ones(len(X1))])
    skf = StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=int(rng.integers(1 << 30)))
    aucs, imp, proba = [], None, np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(skf.split(X, y)):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=k)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        proba[te] = p
        aucs.append(roc_auc_score(y[te], p))
        if want_importance and k == 0:
            pi = permutation_importance(clf, X[te], y[te], scoring="roc_auc", n_repeats=5,
                                        random_state=0, n_jobs=1)
            imp = (pi.importances_mean, pi.importances_std)
    return float(np.mean(aucs)), float(np.std(aucs)), imp, proba, y


def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "adv_test.cfg")
    rng = np.random.default_rng(cfg["seed"])
    excl = read_aberrants(cfg["aberrants_dir"])
    reco, d_r = load(cfg["reco_file"], cfg["Z_list"], excl)
    gen, d_g = load(cfg["gen_file"], cfg["Z_list"])
    if abs(d_r - d_g) > 1e-9:
        sys.exit("[adv_test] delta different entre les deux fichiers : %g / %g" % (d_r, d_g))
    names = feature_names(cfg["masquer_zeros_fin"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lines = ["# adv_test : reco %s contre genere %s" % (cfg["reco_file"], cfg["gen_file"]),
             "# profils aberrants retires de la reco : %d (liste %s)" % (len(excl), cfg["aberrants_dir"] or "aucune"),
             "# masquer_zeros_fin = %d, n_folds = %d, n_max = %d, eps_ref = %g, W = %g" %
             (cfg["masquer_zeros_fin"], cfg["n_folds"], cfg["n_max"], cfg["eps_ref"], cfg["W_eV"]),
             "# AUC : 0.5 = indiscernable ; temoin = reco contre reco (deux moities au hasard)",
             "# importance : perte d'AUC quand la variable est melangee (premier pli)"]
    with PdfPages(cfg["output"] + ".pdf") as pdf:
        for z in cfg["Z_list"]:
            R, G = reco[z], gen[z]
            if len(R) < 50 or len(G) < 50:
                print("[adv_test] Z = %d : trop peu de profils (reco %d, genere %d), saute" % (z, len(R), len(G)))
                continue
            for lst in (R, G):
                if cfg["n_max"] > 0 and len(lst) > cfg["n_max"]:
                    keep = rng.choice(len(lst), cfg["n_max"], replace=False)
                    lst[:] = [lst[i] for i in sorted(keep)]
            XR, XG = build_matrix(R, d_r, cfg), build_matrix(G, d_g, cfg)
            auc, sauc, imp, proba, y = c2st(XR, XG, cfg, rng, True)
            perm = rng.permutation(len(XR))
            h = len(XR) // 2
            auc_t, sauc_t, _, _, _ = c2st(XR[perm[:h]], XR[perm[h:2 * h]], cfg, rng, False)
            order = np.argsort(-imp[0])
            msg = ("[adv_test] Z = %d : reco %d, genere %d ; AUC reco/genere = %.3f +- %.3f ; temoin reco/reco = %.3f +- %.3f"
                   % (z, len(XR), len(XG), auc, sauc, auc_t, sauc_t))
            print(msg)
            lines.append(msg)
            lines.append("#   variables les plus discriminantes (perte d'AUC +- dispersion ; mediane reco / genere) :")
            for i in order[:cfg["n_importance"]]:
                lines.append("#     %-18s %.4f +- %.4f   %.4g / %.4g" % (names[i], imp[0][i], imp[1][i],
                             np.nanmedian(XR[:, i]), np.nanmedian(XG[:, i])))
                print("    %-18s perte d'AUC %.4f +- %.4f   mediane reco %.4g, genere %.4g"
                      % (names[i], imp[0][i], imp[1][i], np.nanmedian(XR[:, i]), np.nanmedian(XG[:, i])))
            # figure : importances, sortie du classifieur, 6 variables les plus discriminantes
            fig, ax = plt.subplots(3, 3, figsize=(13, 10))
            a = ax[0, 0]
            top = order[:cfg["n_importance"]][::-1]
            a.barh(range(len(top)), imp[0][top], xerr=imp[1][top], color="C0")
            a.set_yticks(range(len(top)))
            a.set_yticklabels([names[i] for i in top], fontsize=7)
            a.set_xlabel("perte d'AUC (melange)")
            a.set_title("Z = %d : AUC %.3f +- %.3f (temoin %.3f)" % (z, auc, sauc, auc_t), fontsize=10)
            a = ax[0, 1]
            ok = np.isfinite(proba)
            a.hist(proba[ok & (y == 0)], bins=50, range=(0, 1), histtype="step", color="k", label="reco")
            a.hist(proba[ok & (y == 1)], bins=50, range=(0, 1), histtype="step", color="C3", label="genere")
            a.set_xlabel("probabilite 'genere' (echantillons de test)")
            a.legend(fontsize=8)
            ax[0, 2].axis("off")
            ax[0, 2].text(0.0, 0.9, "reco : %s\ngenere : %s\nmasquer_zeros_fin = %d"
                          % (os.path.basename(cfg["reco_file"]), os.path.basename(cfg["gen_file"]),
                             cfg["masquer_zeros_fin"]), fontsize=8, va="top")
            for k, i in enumerate(order[:6]):
                a = ax[1 + k // 3, k % 3]
                vr, vg = XR[:, i], XG[:, i]
                vr, vg = vr[np.isfinite(vr)], vg[np.isfinite(vg)]
                if len(vr) == 0 or len(vg) == 0:
                    continue
                lo, hi = np.percentile(np.concatenate([vr, vg]), [0.5, 99.5])
                if hi <= lo:
                    lo, hi = lo - 0.5, hi + 0.5
                a.hist(vr, bins=60, range=(lo, hi), histtype="step", color="k", density=True, label="reco")
                a.hist(vg, bins=60, range=(lo, hi), histtype="step", color="C3", density=True, label="genere")
                a.set_xlabel(names[i])
                a.legend(fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    with open(cfg["output"] + ".txt", "w") as g:
        g.write("\n".join(lines) + "\n")
    print("[adv_test] rapport : %s.txt, figures : %s.pdf" % (cfg["output"], cfg["output"]))


if __name__ == "__main__":
    main()
