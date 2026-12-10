#!/usr/bin/env python3
# etude_adverse.py : test adversarial des profils generes de l'etape 5 de etude_residu
# (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_adverse.py etude_residu.cfg
#
# Lit output_dir, exclure_rallonges, incl_bornes et seed dans le .cfg, puis les fichiers profils.txt de
# output_dir/etape5[_sans_rallonges]/{reel_pair, genere_*} (une ligne par profil :
# cible Z A incl Q n rallonge q_0 .. q_{n-1}, noeud 0 au vertex).
#
# Pour chaque variante generee : un classifieur (gradient boosting sur arbres, scikit-learn) recoit UN profil a la
# fois et doit dire s'il est reel ou genere. Jeu equilibre : chaque cible reelle et son jumeau genere (meme Z, A,
# inclinaison, charge). Separation apprentissage / test PAR CIBLE : une cible et son jumeau sont toujours du meme
# cote. Le classifieur ne sait jamais qu'un jumeau existe.
# Entrees du classifieur :
#   - profil normalise par sa charge (q / Q, en 1/cm), aligne sur la fin : noeud dernier, avant-dernier, ...
#     (absent au-dela de n : valeur manquante, geree par le classifieur) ;
#   - les N_VERTEX premiers noeuds cote vertex (q / Q) ;
#   - n, log Q, inclinaison, Z, A, statut de rallonge.
# Controle : deux moities de reel_pair tirees au hasard l'une contre l'autre (AUC attendue 0.5).
# AUC par Z et, si le cfg a z_caches (test B), par bord (Z caches bas / haut) avec importances par bord.
# Variantes avec un flags.txt (py/gen_profil.py, py/valide_reserve.py) : groupes vertex prolonge, Z extrapole, repli.
# Resultats (dossier output_dir/etape5[_sans_rallonges]/adverse) :
#   resultats.txt : AUC (intervalle a 95 % par reechantillonnage des cibles), precision, AUC par tranche
#                   d'inclinaison, importances par permutation ;
#   etude_adverse.pdf : AUC par variante, distributions des scores, importances par noeud, AUC par tranche.
# Test des jonctions (variantes qui ont un jonctions.txt, variante seg) : le classifieur recoit une fenetre de
# 2 W_JONC noeuds (q / Q) centree sur une jonction (b - W_JONC .. b + W_JONC - 1) du profil genere, ou la fenetre
# du profil reel de la cible a la meme distance de sa propre fin (br = n_reel - (n_genere - b) ; memes noeuds si
# les n sont egaux) ; plus la position de la jonction depuis la fin, n, log Q,
# inclinaison, Z. Jonction la plus proche de la fin et jonctions du corps testees a part ; reference : fenetres
# centrees au milieu de deux jonctions (meme test, loin des raccords). Separation par cible.

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

FRAC_TEST = 0.3        # fraction des cibles mises en test
N_VERTEX = 5           # noeuds cote vertex ajoutes aux entrees
N_BOOT = 200           # reechantillonnages pour l'intervalle de l'AUC
N_IMP = 20             # noeuds (depuis la fin) dont on mesure l'importance
N_REP = 2              # repetitions des permutations
N_MIN_Z = 100          # profils en test minimum pour une AUC par Z ou par groupe
W_JONC = 4             # demi-largeur de la fenetre autour d'une jonction (noeuds)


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


def lire_profils(path):
    """renvoie (meta (N, 7) : cible Z A incl Q n rallonge, liste des profils q)"""
    meta, qs = [], []
    with open(path) as f:
        for ligne in f:
            if ligne.startswith("#"):
                continue
            v = ligne.split()
            if not v:
                continue
            n = int(v[5])
            meta.append([float(x) for x in v[:7]])
            qs.append(np.array(v[7:7 + n], dtype=float))
    return np.array(meta), qs


def entrees(meta, qs, nmax):
    """matrice des entrees du classifieur et noms des colonnes"""
    N = len(qs)
    X = np.full((N, nmax + N_VERTEX + 6), np.nan)
    for i, q in enumerate(qs):
        Q = meta[i, 4]
        s = q / Q
        n = len(s)
        X[i, :n] = s[::-1]                         # aligne sur la fin
        k = min(N_VERTEX, n)
        X[i, nmax:nmax + k] = s[:k]                # cote vertex
    X[:, nmax + N_VERTEX + 0] = meta[:, 5]         # n
    X[:, nmax + N_VERTEX + 1] = np.log(meta[:, 4]) # log Q
    X[:, nmax + N_VERTEX + 2] = meta[:, 3]         # inclinaison
    X[:, nmax + N_VERTEX + 3] = meta[:, 1]         # Z
    X[:, nmax + N_VERTEX + 4] = meta[:, 2]         # A
    X[:, nmax + N_VERTEX + 5] = meta[:, 6]         # rallonge
    noms = ["fin-%d" % j for j in range(nmax)] + ["vertex+%d" % j for j in range(N_VERTEX)] + \
           ["n", "logQ", "incl", "Z", "A", "rallonge"]
    return X, noms


def auc_boot(y, p, g, rng):
    """AUC et intervalle a 95 % par reechantillonnage des cibles (groupes)"""
    auc = roc_auc_score(y, p)
    ug, inv = np.unique(g, return_inverse=True)
    idx_par_g = [[] for _ in range(len(ug))]
    for i, k in enumerate(inv):
        idx_par_g[k].append(i)
    idx_par_g = [np.array(v) for v in idx_par_g]
    vals = []
    for _ in range(N_BOOT):
        tir = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([idx_par_g[k] for k in tir])
        if len(np.unique(y[ii])) < 2:
            continue
        vals.append(roc_auc_score(y[ii], p[ii]))
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)
    return auc, lo, hi


def lire_jonctions(path):
    """cible -> liste des jonctions (premier noeud du cote deja construit ; la premiere est la plus proche de la fin)"""
    jo = {}
    with open(path) as f:
        for ligne in f:
            if ligne.startswith("#"):
                continue
            v = ligne.split()
            if v:
                jo[int(v[0])] = [int(x) for x in v[2:2 + int(v[1])]]
    return jo


def test_jonctions(nom, m_g, q_g, m_reel, q_reel, idx_reel, jo, seed):
    """test adversarial sur des fenetres centrees sur les jonctions ; renvoie {fin, corps} -> resultat"""
    W = W_JONC
    out = {}
    for cat in ("fin", "corps", "milieu"):
        X, y, g = [], [], []
        for i in range(len(q_g)):
            c = int(m_g[i, 0])
            if c not in idx_reel or c not in jo:
                continue
            ir = idx_reel[c]
            qr, qg = q_reel[ir], q_g[i]
            js = jo[c]
            if cat == "milieu":                    # reference : milieu entre deux jonctions, loin des raccords
                pos = [(js[k] + js[k + 1]) // 2 for k in range(len(js) - 1)]
            else:
                pos = [b for k, b in enumerate(js) if (cat == "fin") == (k == 0)]
            for b in pos:
                br = len(qr) - (len(qg) - b)           # meme distance de la fin dans le profil reel
                if b - W < 0 or b + W > len(qg) or br - W < 0 or br + W > len(qr):
                    continue
                for lab, q, mm, bb in ((0, qr, m_reel[ir], br), (1, qg, m_g[i], b)):
                    v = list(q[bb - W:bb + W] / mm[4]) + [len(q) - bb, mm[5], np.log(mm[4]), mm[3], mm[1]]
                    X.append(v)
                    y.append(lab)
                    g.append(c)
        if len(X) < 1000:
            print("[adverse] jonctions %-5s %s : trop peu de fenetres (%d)" % (cat, nom, len(X)))
            continue
        X, y, g = np.array(X), np.array(y), np.array(g)
        rng = np.random.default_rng(seed + 7)
        ug = np.unique(g)
        test_g = set(rng.choice(ug, int(FRAC_TEST * len(ug)), replace=False).tolist())
        te = np.array([gg in test_g for gg in g])
        clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, early_stopping=True,
                                             validation_fraction=0.1, n_iter_no_change=20, random_state=seed)
        clf.fit(X[~te], y[~te])
        p = clf.predict_proba(X[te])[:, 1]
        auc, lo, hi = auc_boot(y[te], p, g[te], rng)
        acc = float(np.mean((p > 0.5) == (y[te] == 1)))
        print("[adverse] jonctions %-5s %s : AUC %.4f [%.4f, %.4f] ; precision %.4f ; %d fenetres en test"
              % (cat, nom, auc, lo, hi, acc, int(te.sum())), flush=True)
        out[cat] = {"auc": auc, "lo": lo, "hi": hi, "acc": acc, "n_test": int(te.sum())}
    return out


def importances(clf, Xt, yt, cols, noms, rng, auc):
    """importances par permutation (baisse de l'AUC) sur le jeu de test (Xt, yt)"""
    imp = {}
    for c in cols:
        d = []
        for _ in range(N_REP):
            sauve = Xt[:, c].copy()
            Xt[:, c] = rng.permutation(sauve)
            d.append(auc - roc_auc_score(yt, clf.predict_proba(Xt)[:, 1]))
            Xt[:, c] = sauve
        imp[noms[c]] = float(np.mean(d))
    return imp


def un_test(nom, X, y, g, incl, bornes, seed, noms, nmax, Zv=None, groupes=None, meta=None):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    test_g = set(rng.choice(ug, int(FRAC_TEST * len(ug)), replace=False).tolist())
    te = np.array([gg in test_g for gg in g])
    tr = ~te
    clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=20, random_state=seed)
    clf.fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    auc, lo, hi = auc_boot(y[te], p, g[te], rng)
    acc = float(np.mean((p > 0.5) == (y[te] == 1)))
    # AUC par tranche d'inclinaison
    par_t = []
    for a, b in zip(bornes[:-1], bornes[1:]):
        s = (incl[te] >= a) & ((incl[te] < b) | ((b == bornes[-1]) & (incl[te] == b)))
        if s.sum() > 50 and len(np.unique(y[te][s])) == 2:
            par_t.append(roc_auc_score(y[te][s], p[s]))
        else:
            par_t.append(np.nan)
    # importances par permutation (baisse de l'AUC)
    Xt = X[te].copy()
    yt = y[te]
    cols = list(range(min(N_IMP, nmax))) + list(range(nmax, nmax + N_VERTEX + 6))
    imp = importances(clf, Xt, yt, cols, noms, rng, auc)
    print("[adverse] %-16s : AUC %.4f [%.4f, %.4f] ; precision %.4f ; %d profils en test, %d iterations"
          % (nom, auc, lo, hi, acc, int(te.sum()), clf.n_iter_), flush=True)
    # AUC par Z (au moins N_MIN_Z profils en test) et par groupe de Z (groupes : nom -> liste de Z), avec importances
    par_z, par_g = {}, {}
    if Zv is not None:
        zt = Zv[te]
        for z in np.unique(zt):
            s = zt == z
            if s.sum() >= N_MIN_Z and len(np.unique(yt[s])) == 2:
                a, l, h = auc_boot(yt[s], p[s], g[te][s], rng)
                par_z[int(z)] = (a, l, h, int(s.sum()))
        for gn, fm in (groupes or {}).items():
            s = fm(meta)[te]
            if s.sum() >= N_MIN_Z and len(np.unique(yt[s])) == 2:
                a, l, h = auc_boot(yt[s], p[s], g[te][s], rng)
                Xs = Xt[s].copy()
                ims = importances(clf, Xs, yt[s], cols, noms, rng, a)
                par_g[gn] = (a, l, h, int(s.sum()), ims)
                print("[adverse]   %-20s : AUC %.4f [%.4f, %.4f] ; %d profils en test ; importances : %s" %
                      (gn, a, l, h, int(s.sum()), " ; ".join("%s %.4f" % kv for kv in
                                                             sorted(ims.items(), key=lambda kv: -kv[1])[:6])),
                      flush=True)
    return {"auc": auc, "lo": lo, "hi": hi, "acc": acc, "par_t": par_t, "imp": imp,
            "p_reel": p[yt == 0], "p_gen": p[yt == 1], "n_test": int(te.sum()), "par_z": par_z, "par_g": par_g}


def main():
    if len(sys.argv) != 2:
        print("usage : python3 etude_adverse.py etude_residu.cfg")
        sys.exit(1)
    cfg = lire_cfg(sys.argv[1])
    sans_ral = int(cfg.get("exclure_rallonges", "0").split()[0]) == 1
    base = os.path.join(cfg["output_dir"], "etape5_sans_rallonges" if sans_ral else "etape5")
    bornes = [float(v) for v in cfg["incl_bornes"].split(",") if v.strip()]
    seed = int(cfg.get("seed", "12345").split()[0])
    sortie = os.path.join(base, "adverse")
    if not os.path.isdir(sortie):
        os.makedirs(sortie)

    pr = os.path.join(base, "reel_pair", "profils.txt")
    if not os.path.exists(pr):
        sys.exit("absent : " + pr + " (relancer l'etape 5 avec la version qui ecrit profils.txt)")
    m_reel, q_reel = lire_profils(pr)
    gens = sorted(d for d in os.listdir(base) if d.startswith("genere_")
                  and os.path.exists(os.path.join(base, d, "profils.txt")))
    if not gens:
        sys.exit("aucun genere_*/profils.txt dans " + base)
    donnees = {}
    nmax = max(len(q) for q in q_reel)
    for g in gens:
        m, q = lire_profils(os.path.join(base, g, "profils.txt"))
        donnees[g] = (m, q)
        nmax = max(nmax, max(len(x) for x in q))
    print("[adverse] %d profils reels, variantes : %s ; nmax = %d" % (len(q_reel), ", ".join(gens), nmax))
    idx_reel = dict((int(c), i) for i, c in enumerate(m_reel[:, 0]))

    # groupes de Z (test B : z_caches du cfg, separes en bord bas et bord haut)
    # et, si le fichier d'ingredients est lisible, cibles dont le vertex est dans le prolongement de mu (KE/A = W Q / A
    # au-dela de eps_max defini, lignes "E" du fichier) ou non ; groupes : nom -> fonction (meta -> masque)
    groupes = {}
    zc = [int(round(float(v))) for v in cfg.get("z_caches", "").split(",") if v.strip()]
    if zc:
        mil = 0.5 * (min(zc) + max(zc))
        zb, zh = [z for z in zc if z < mil], [z for z in zc if z >= mil]
        groupes = {"Z caches bas": lambda m, l=zb: np.isin(m[:, 1], l),
                   "Z caches haut": lambda m, l=zh: np.isin(m[:, 1], l)}
        pi = cfg.get("ingredients_caches", "").split()
        emax = {}
        if pi and os.path.exists(pi[0]):
            with open(pi[0]) as fi:
                for li in fi:
                    t = li.split()
                    if len(t) == 3 and t[0] == "E":
                        emax[int(t[1])] = float(t[2])
        if emax and "W_eV" in cfg:
            W = float(cfg["W_eV"].split()[0])

            def dans_prol(m):
                e = np.array([emax.get(int(z), np.inf) for z in m[:, 1]])
                return W * m[:, 4] / m[:, 2] * 1e-6 > e
            for nb, l in (("bas", zb), ("haut", zh)):
                groupes["%s, prolonge" % nb] = lambda m, l=l: np.isin(m[:, 1], l) & dans_prol(m)
                groupes["%s, non prolonge" % nb] = lambda m, l=l: np.isin(m[:, 1], l) & ~dans_prol(m)
            print("[adverse] prolongement de mu lu dans %s (eps_max par Z : %s)" %
                  (pi[0], ", ".join("%d:%.3f" % kv for kv in sorted(emax.items()))))
    res = {}
    # controle : deux moities de reel_pair
    X, noms = entrees(m_reel, q_reel, nmax)
    rng = np.random.default_rng(seed + 1)
    y = (rng.random(len(q_reel)) < 0.5).astype(int)
    g = m_reel[:, 0].astype(int)
    res["controle reel/reel"] = un_test("controle reel/reel", X, y, g, m_reel[:, 3], bornes, seed, noms, nmax,
                                        m_reel[:, 1], groupes, m_reel)
    # variantes
    for gv in gens:
        m_g, q_g = donnees[gv]
        garde = [i for i, c in enumerate(m_g[:, 0]) if int(c) in idx_reel]
        ir = [idx_reel[int(m_g[i, 0])] for i in garde]
        meta = np.vstack([m_reel[ir], m_g[garde]])
        qs = [q_reel[i] for i in ir] + [q_g[i] for i in garde]
        X, noms = entrees(meta, qs, nmax)
        y = np.concatenate([np.zeros(len(ir), dtype=int), np.ones(len(garde), dtype=int)])
        g = meta[:, 0].astype(int)
        # profils generes avec un repli (replis.txt de etude_residu) : groupes "repli" / "sans repli"
        gr = dict(groupes)
        prp = os.path.join(base, gv, "replis.txt")
        if os.path.exists(prp):
            a = np.atleast_2d(np.genfromtxt(prp, comments="#"))
            ids = set(int(v) for v in a[:, 0]) if a.size else set()
            gr["repli"] = lambda m, ids=ids: np.isin(m[:, 0].astype(int), list(ids))
            gr["sans repli"] = lambda m, ids=ids: ~np.isin(m[:, 0].astype(int), list(ids))
            print("[adverse] %s : %d cibles generees avec un repli (%s)" % (gv, len(ids), prp))
        # profils generes par py/gen_profil.py (flags.txt : id code flags) : groupes par flag
        pfl = os.path.join(base, gv, "flags.txt")
        if os.path.exists(pfl):
            a = np.atleast_2d(np.genfromtxt(pfl, comments="#"))
            fl = dict((int(r[0]), int(r[2])) for r in a if int(r[1]) == 0) if a.size else {}
            for bit, nom in ((4, "vertex prolonge"), (8, "Z extrapole"), (3, "repli")):
                ids = [i for i, v in fl.items() if v & bit]
                gr[nom] = lambda m, ids=ids: np.isin(m[:, 0].astype(int), ids)
                gr["sans " + nom] = lambda m, ids=ids: ~np.isin(m[:, 0].astype(int), ids)
            print("[adverse] %s : flags (%s) : vertex prolonge %d, Z extrapole %d, repli %d" %
                  (gv, pfl, sum(1 for v in fl.values() if v & 4), sum(1 for v in fl.values() if v & 8),
                   sum(1 for v in fl.values() if v & 3)))
        res[gv] = un_test(gv, X, y, g, meta[:, 3], bornes, seed, noms, nmax, meta[:, 1], gr, meta)
    # jonctions (variante seg)
    res_j = {}
    for gv in gens:
        pj = os.path.join(base, gv, "jonctions.txt")
        if os.path.exists(pj):
            m_g, q_g = donnees[gv]
            res_j[gv] = test_jonctions(gv, m_g, q_g, m_reel, q_reel, idx_reel, lire_jonctions(pj), seed)

    # --- resultats.txt
    tn = ["%.0f-%.0f" % (a, b) for a, b in zip(bornes[:-1], bornes[1:])]
    with open(os.path.join(sortie, "resultats.txt"), "w") as f:
        f.write("# test adversarial : un profil a la fois, reel (0) contre genere (1) ; AUC 0.5 = indiscernable\n")
        f.write("# variante  AUC  [95 %%]  precision  n_test  AUC par tranche (%s)\n" % ", ".join(tn))
        for k in res:
            r = res[k]
            f.write("%-20s %.4f [%.4f, %.4f] %.4f %7d  %s\n" % (k, r["auc"], r["lo"], r["hi"], r["acc"], r["n_test"],
                    " ".join("%.4f" % v for v in r["par_t"])))
        f.write("\n# importances par permutation (baisse de l'AUC), entrees les plus utiles\n")
        for k in res:
            it = sorted(res[k]["imp"].items(), key=lambda kv: -kv[1])[:10]
            f.write("%-20s %s\n" % (k, " ; ".join("%s %.4f" % kv for kv in it)))
        f.write("\n# AUC par groupe (z_caches du cfg ; prolongement de mu si ingredients_caches lisible) : variante groupe "
                "AUC [95 %] n_test ; importances\n")
        for k in res:
            for gn, (a, l, h, n, ims) in res[k]["par_g"].items():
                f.write("%-20s %-20s %.4f [%.4f, %.4f] %6d ; %s\n" % (k, gn, a, l, h, n, " ; ".join(
                    "%s %.4f" % kv for kv in sorted(ims.items(), key=lambda kv: -kv[1])[:10])))
        f.write("\n# AUC par Z (au moins %d profils en test) : variante Z AUC [95 %%] n_test\n" % N_MIN_Z)
        for k in res:
            for z, (a, l, h, n) in sorted(res[k]["par_z"].items()):
                f.write("%-20s %3d %.4f [%.4f, %.4f] %6d\n" % (k, z, a, l, h, n))
        if res_j:
            f.write("\n# jonctions : fenetre de %d noeuds centree sur la jonction, genere contre reel aux memes noeuds\n"
                    % (2 * W_JONC))
            f.write("# variante  jonction  AUC  [95 %]  precision  n_test\n")
            for k in res_j:
                for cat in res_j[k]:
                    r = res_j[k][cat]
                    f.write("%-20s %-6s %.4f [%.4f, %.4f] %.4f %7d\n" % (k, cat, r["auc"], r["lo"], r["hi"], r["acc"],
                                                                         r["n_test"]))
    print("[adverse] resultats : %s" % os.path.join(sortie, "resultats.txt"))

    # --- graphes
    cles = list(res.keys())
    with PdfPages(os.path.join(sortie, "etude_adverse.pdf")) as pdf:
        fig, axs = plt.subplots(1, 2, figsize=(14, 5))
        x = np.arange(len(cles))
        a = np.array([res[k]["auc"] for k in cles])
        lo = np.array([res[k]["lo"] for k in cles])
        hi = np.array([res[k]["hi"] for k in cles])
        axs[0].errorbar(x, a, yerr=[a - lo, hi - a], fmt="o", capsize=4)
        axs[0].axhline(0.5, color="k", lw=0.8)
        axs[0].set_xticks(x)
        axs[0].set_xticklabels(cles, rotation=20, fontsize=8)
        axs[0].set_ylabel("AUC (test)")
        axs[0].set_title("reel contre genere : 0.5 = indiscernable")
        axs[0].grid(alpha=0.3)
        hb = np.linspace(0, 1, 51)
        for i, k in enumerate(cles):
            if k.startswith("controle"):
                continue
            axs[1].hist(res[k]["p_gen"] - res[k]["p_reel"].mean(), bins=np.linspace(-0.5, 0.5, 51), histtype="step",
                        density=True, color="C%d" % i, label="%s : genere" % k)
        axs[1].set_xlabel("score des profils generes - score moyen des reels")
        axs[1].set_ylabel("densite")
        axs[1].set_title("decalage des scores")
        axs[1].legend(fontsize=7)
        axs[1].grid(alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(14, 5))
        for i, k in enumerate(cles):
            imp = res[k]["imp"]
            j = [jj for jj in range(N_IMP) if ("fin-%d" % jj) in imp]
            axs[0].plot(j, [imp["fin-%d" % jj] for jj in j], "o-", color="C%d" % i, ms=3, label=k)
            sc = ["vertex+%d" % jj for jj in range(N_VERTEX)] + ["n", "logQ", "incl", "Z", "A", "rallonge"]
            axs[1].plot(range(len(sc)), [imp.get(s, np.nan) for s in sc], "o-", color="C%d" % i, ms=3, label=k)
        axs[0].set_xlabel("noeud depuis la fin (0 = dernier)")
        axs[0].set_ylabel("baisse de l'AUC quand on melange cette entree")
        axs[0].set_title("ou le classifieur trouve la difference : noeuds de fin")
        axs[1].set_xticks(range(len(sc)))
        axs[1].set_xticklabels(sc, rotation=30, fontsize=8)
        axs[1].set_title("autres entrees")
        for ax in axs:
            ax.axhline(0, color="k", lw=0.6)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        for i, k in enumerate(cles):
            ax.plot(range(len(tn)), res[k]["par_t"], "o-", color="C%d" % i, label=k)
        ax.axhline(0.5, color="k", lw=0.8)
        ax.set_xticks(range(len(tn)))
        ax.set_xticklabels(["incl " + t for t in tn])
        ax.set_ylabel("AUC (test)")
        ax.set_title("AUC par tranche d'inclinaison")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("[adverse] graphes : %s" % os.path.join(sortie, "etude_adverse.pdf"))


if __name__ == "__main__":
    main()
