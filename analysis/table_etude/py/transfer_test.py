#!/usr/bin/env python3
"""
transfer_test.py : test de transfert du generateur de profils (tables) pour l'identification de Z et A.

Question posee : un modele entraine sur les profils GENERES identifie-t-il Z et A sur les profils RECONSTRUITS aussi
bien qu'un modele entraine sur les profils reconstruits ? Le modele (gradient boosting, scikit-learn) ne voit que le
profil, comme le reseau final : aucune etiquette, aucune grandeur en r/A dans ses entrees.

Deux etapes (cle etape) :
  selection : ecrit les listes de fragments
      sources_train : evenements [0, ev_coupure), UN fragment par evenement tire au hasard (comme l'evenement
                      etiquete par coincidence gamma-gamma), etiquete, contenu, >= 3 noeuds, Z dans [Z_min, Z_max] ;
                      c'est la liste a donner a gen_from_table.py (cle source_list) ;
      sources_test  : evenements [ev_coupure, fin), les DEUX fragments (comme sur donnees reelles), memes criteres.
  test : entrainements et mesures. Modeles (cle modeles) :
      reco          : entraine sur la reco des sources_train ;
      base          : idem, mais le modele ne recoit que E_profil et le nombre de noeuds (pas la forme) : l'ecart a
                      reco mesure ce que la forme apporte, donc la sensibilite du test a la forme generee ;
      temoin        : deux modeles sur deux moities disjointes (par evenement) de sources_train : variabilite due a
                      l'echantillon d'entrainement ;
      gen           : entraine sur le genere de chaque version (gen_train) ;
      reco+gen      : reco + genere ;
      mix50         : reco d'une moitie des evenements + genere de l'autre moitie (meme taille que reco) ;
      gen-gen       : le modele gen teste aussi sur le genere du lot de test (gen_test), s'il est donne.
    Tous les modeles sont testes sur la meme reco (sources_test). Pour chacun : un classifieur pour Z, une regression
    pour A (masse apres emission des neutrons, frag_A).

Entrees du modele (profil q_m aux noeuds m = 0 .. n-1 depuis le vertex, pas delta) :
  - q_0 .. q_{N-1} vus depuis le vertex (N = n_noeuds_max), NaN au-dela de la fin ;
  - les memes vus depuis la fin (dernier noeud en premier), NaN au-dela du vertex ;
  - nombre de noeuds, E_profil = W x integrale (MeV).
  Le NaN (absence de noeud) est distinct de 0 (noeud nul, fin de trace) ; le gradient boosting traite les NaN.

Mesures, sur la reco de test, avec erreurs par bootstrap PAR EVENEMENT (les deux fragments ensemble ; memes tirages
pour tous les modeles, donc ecarts entre modeles apparies) :
  - Z : exactitude, biais <Z_pred - Z>, fraction |dZ| = 1 ; matrice de confusion ;
  - A : biais <A_pred - A> et resolution (ecart-type de A_pred - A) ;
  - par Z vrai (Z avec au moins n_min_test fragments de test), par tranche d'inclinaison et par tranche de E_profil
    (tranches : quantiles de la reco de test, tous Z confondus) ;
  - global avec et sans les profils aberrants (si aberrants_dir est donne) ;
  - importance (perte d'exactitude pour Z, d'opposee de l'erreur quadratique pour A, quand la colonne est melangee)
    pour les modeles reco et gen.

Usage (depuis le dossier table_profil) :
    python3 py/transfer_test.py py/transfer_selection.cfg
    python3 py/transfer_test.py py/transfer_test.cfg

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    etape          =              selection ou test (obligatoire)
    reco_file      =              fichier h5 de reco_profil (obligatoire)
    ev_coupure     = 100000       evenements [0, ev_coupure) : entrainement ; la suite : test
    Z_min          = 0            0 = pas de borne
    Z_max          = 0            0 = pas de borne
    seed           = 12345
    sources_train  = sources_train.txt
    sources_test   = sources_test.txt
    aberrants_dir  =              listes aberrants_Z<Z>.txt (table_profil) ; vide = aucune
    exclure_aberrants_train = 0   1 : les aberrants ne sont pas tires dans sources_train (etape selection) ;
                                  le test n'est jamais filtre (mesures globales donnees aussi sans eux)
    gen_train      =              versions et fichiers generes depuis sources_train : nom:fichier, nom:fichier, ...
    gen_test       =              idem depuis sources_test (modele gen-gen) ; vide = pas de gen-gen
    modeles        = reco, base, temoin, gen, reco+gen, mix50, gen-gen
    n_noeuds_max   = 56           noeuds gardes de chaque cote (au-dela : profil tronque, compte affiche)
    W_eV           = 26.0
    max_iter       = 300          gradient boosting : iterations au plus
    learning_rate  = 0.1
    early_stopping = 1            1 : arret sur 10 % de l'ENTRAINEMENT mis de cote (jamais sur le test) ; le
                                  rapport donne l'exactitude (Z) et la RMSE (A) sur cette partie et sur l'entrainement
    n_min_train    = 10           Z ayant moins de fragments dans un lot d'entrainement : retires de ce lot (liste dans
                                  le journal) ; ils restent dans le test, ou ils comptent comme erreurs
    n_bootstrap    = 200
    n_min_test     = 100          fragments de test minimum pour afficher un Z
    n_tranches_incl = 6
    n_tranches_E   = 8
    importance     = 1            0 : non ; 1 : Z ; 2 : Z et A
    n_importance   = 10000        fragments de test pour l'importance
    n_repeats      = 2            melanges par colonne
    output         = transfer_test   <output>.txt, <output>.pdf, <output>_parZ.csv, <output>_incl.csv, <output>_E.csv

Necessite numpy, h5py, scikit-learn, matplotlib.
"""
import os
import sys

import h5py
import numpy as np

try:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance
except ImportError:
    sys.exit("[transfer_test] scikit-learn absent : conda install scikit-learn (ou pip install scikit-learn)")

CFG_KEYS = {"etape": None, "reco_file": None, "ev_coupure": "100000", "Z_min": "0", "Z_max": "0", "seed": "12345",
            "sources_train": "sources_train.txt", "sources_test": "sources_test.txt", "aberrants_dir": "",
            "exclure_aberrants_train": "0", "gen_train": "", "gen_test": "",
            "modeles": "reco, base, temoin, gen, reco+gen, mix50, gen-gen", "n_noeuds_max": "56", "W_eV": "26.0",
            "max_iter": "300", "learning_rate": "0.1", "early_stopping": "1", "n_min_train": "10", "n_bootstrap": "200",
            "n_min_test": "100", "n_tranches_incl": "6", "n_tranches_E": "8", "importance": "1",
            "n_importance": "10000", "n_repeats": "2", "output": "transfer_test"}
MIN_VAL = 20                                           # valeurs minimum dans une colonne d'entree
MODELES = ("reco", "base", "temoin", "gen", "reco+gen", "mix50", "gen-gen")


# ------------------------------------------------------------------ configuration
def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[transfer_test] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[transfer_test] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[transfer_test] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[transfer_test] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[transfer_test] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        for k in ("ev_coupure", "Z_min", "Z_max", "seed", "exclure_aberrants_train", "n_noeuds_max", "max_iter",
                  "early_stopping", "n_min_train", "n_bootstrap", "n_min_test", "n_tranches_incl", "n_tranches_E", "importance",
                  "n_importance", "n_repeats"):
            cfg[k] = int(cfg[k])
        for k in ("W_eV", "learning_rate"):
            cfg[k] = float(cfg[k])
    except ValueError as err:
        sys.exit("[transfer_test] valeur illisible dans %s : %s" % (path, err))
    if cfg["etape"] not in ("selection", "test"):
        sys.exit("[transfer_test] etape = selection ou test")
    if cfg["n_min_train"] < 2:
        sys.exit("[transfer_test] n_min_train doit etre >= 2 (l'arret anticipe garde au moins un fragment par Z de "
                 "chaque cote)")
    cfg["modeles"] = [s.strip() for s in cfg["modeles"].split(",") if s.strip()]
    for m in cfg["modeles"]:
        if m not in MODELES:
            sys.exit("[transfer_test] modele inconnu : %s (admis : %s)" % (m, ", ".join(MODELES)))
    cfg["gen_train"] = parse_pairs(cfg["gen_train"], "gen_train")
    cfg["gen_test"] = parse_pairs(cfg["gen_test"], "gen_test")
    for nom in cfg["gen_test"]:
        if nom not in cfg["gen_train"]:
            sys.exit("[transfer_test] gen_test : version %s absente de gen_train" % nom)
    return cfg


def parse_pairs(s, key):
    """'nom:fichier, nom:fichier' -> dictionnaire ordonne {nom: fichier}"""
    out = {}
    for item in [t.strip() for t in s.split(",") if t.strip()]:
        if ":" not in item:
            sys.exit("[transfer_test] %s : 'nom:fichier' attendu : %s" % (key, item))
        nom, path = item.split(":", 1)
        nom, path = nom.strip(), path.strip()
        if nom in out:
            sys.exit("[transfer_test] %s : version en double : %s" % (key, nom))
        out[nom] = path
    return out


def read_aberrants(d):
    """ensemble des indices plats 2 x evenement + fragment des listes aberrants_Z<Z>.txt ; d vide : ensemble vide"""
    out = set()
    if not d:
        return out
    if not os.path.isdir(d):
        sys.exit("[transfer_test] dossier des profils aberrants introuvable : %s" % d)
    names = [n for n in os.listdir(d) if n.startswith("aberrants_Z") and n.endswith(".txt")]
    if not names:
        sys.exit("[transfer_test] aucun fichier aberrants_Z<Z>.txt dans %s" % d)
    for n in names:
        with open(os.path.join(d, n)) as g:
            for line in g:
                if line.startswith("#") or not line.strip():
                    continue
                t = line.split()
                out.add(2 * int(t[0]) + int(t[1]))
    return out


def read_sources(path):
    """liste de sources (evenement fragment ...) -> tableaux evenement, fragment"""
    if not os.path.isfile(path):
        sys.exit("[transfer_test] liste de sources introuvable : %s (lancer d'abord l'etape selection)" % path)
    ev, fr = [], []
    with open(path) as g:
        for line in g:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            t = line.split()
            ev.append(int(t[0]))
            fr.append(int(t[1]))
    return np.array(ev, dtype=np.int64), np.array(fr, dtype=np.int64)


# ------------------------------------------------------------------ fichiers h5
def load_h5(path, need_src=False):
    if not os.path.isfile(path):
        sys.exit("[transfer_test] fichier introuvable : %s" % path)
    d = {}
    with h5py.File(path, "r") as f:
        d["delta"] = float(f.attrs["delta"])
        d["off"] = np.array(f["prof_off"], dtype=np.int64)
        d["nn"] = np.array(f["n_nodes"], dtype=np.int64)
        d["val"] = np.array(f["prof_val"], dtype=float)
        d["Z"] = np.array(f["frag_Z"], dtype=np.int64)
        d["A"] = np.array(f["frag_A"], dtype=np.int64)
        d["notc"] = np.array(f["not_contained"], dtype=np.int64)
        d["U"] = np.stack([np.array(f["u0"], dtype=float), np.array(f["u1"], dtype=float)], axis=1)   # (N, 2, 3)
        if need_src:
            if "src_event" not in f:
                sys.exit("[transfer_test] %s : pas de src_event (generer avec gen_from_table.py et source_list)" % path)
            d["src_event"] = np.array(f["src_event"], dtype=np.int64)
            d["src_frag"] = np.array(f["src_frag"], dtype=np.int64)
    return d


def prof(d, i, k):
    s = d["off"][i] + (d["nn"][i, 0] if k == 1 else 0)
    return d["val"][s:s + d["nn"][i, k]]


def inclinaison(u):
    """inclinaison sur le plan des pads (degres), meme definition que gen_from_table.py"""
    uxy = np.hypot(u[..., 0], u[..., 1])
    return np.degrees(np.arctan2(np.abs(u[..., 2]), uxy))


def feature_names(N):
    return (["v%02d" % m for m in range(N)] + ["f%02d" % m for m in range(N)] + ["n_noeuds", "E_profil"])


def features(v, N, delta, W):
    """profil vu depuis le vertex, vu depuis la fin, nombre de noeuds, E_profil (MeV) ; tronque : 1 si n > N"""
    n = len(v)
    x = np.full(2 * N + 2, np.nan)
    m = min(n, N)
    x[:m] = v[:m]
    x[N:N + m] = v[::-1][:m]
    x[2 * N] = n
    x[2 * N + 1] = W * delta * (0.5 * v[0] + v[1:].sum()) * 1e-6
    return x, int(n > N)


def build_set(d, ev, fr, cfg):
    """matrice des entrees et etiquettes pour les fragments (ev, fr) d'un fichier ; evenement de reference = ev"""
    N = cfg["n_noeuds_max"]
    X = np.empty((len(ev), 2 * N + 2))
    ntr = 0
    for j in range(len(ev)):
        X[j], t = features(prof(d, ev[j], fr[j]), N, d["delta"], cfg["W_eV"])
        ntr += t
    s = {"X": X, "Z": d["Z"][ev, fr], "A": d["A"][ev, fr].astype(float), "ev": ev,
         "incl": inclinaison(d["U"][ev, fr]), "E": X[:, 2 * N + 1]}
    return s, ntr


def gen_set(path, cfg, delta_ref):
    """tous les profils d'un fichier genere ; evenement de reference = evenement source"""
    d = load_h5(path, need_src=True)
    if abs(d["delta"] - delta_ref) > 1e-9:
        sys.exit("[transfer_test] %s : delta %g different de la reco %g" % (path, d["delta"], delta_ref))
    i, k = np.nonzero((d["src_event"] >= 0) & (d["A"] > 0))
    s, ntr = build_set(d, i, k, cfg)
    s["ev"] = d["src_event"][i, k]                 # evenement source (pour mix50 et le bootstrap)
    return s, ntr


def subset(s, sel):
    return {k: v[sel] for k, v in s.items()}


def concat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


# ------------------------------------------------------------------ etape selection
def selection(cfg):
    d = load_h5(cfg["reco_file"])
    n_ev = len(d["nn"])
    cut = cfg["ev_coupure"]
    if not (0 < cut < n_ev):
        sys.exit("[transfer_test] ev_coupure doit etre dans ]0, %d[" % n_ev)
    rng = np.random.default_rng(cfg["seed"])
    excl = read_aberrants(cfg["aberrants_dir"]) if cfg["exclure_aberrants_train"] else set()
    if cfg["exclure_aberrants_train"] and not cfg["aberrants_dir"]:
        sys.exit("[transfer_test] exclure_aberrants_train = 1 sans aberrants_dir")

    def ok(i, k):
        z = d["Z"][i, k]
        if cfg["Z_min"] > 0 and z < cfg["Z_min"]:
            return False
        if cfg["Z_max"] > 0 and z > cfg["Z_max"]:
            return False
        return d["A"][i, k] > 0 and d["notc"][i, k] == 0 and d["nn"][i, k] >= 3

    train, test = [], []
    n_ab = 0
    for i in range(cut):
        k = int(rng.integers(2))                    # le fragment tire est garde ou l'evenement est perdu (pas de repli)
        if not ok(i, k):
            continue
        if 2 * i + k in excl:
            n_ab += 1
            continue
        train.append((i, k))
    for i in range(cut, n_ev):
        for k in (0, 1):
            if ok(i, k):
                test.append((i, k))
    for path, lst, quoi in ((cfg["sources_train"], train, "entrainement : evenements [0, %d), un fragment tire au "
                             "hasard par evenement (seed %d)" % (cut, cfg["seed"])),
                            (cfg["sources_test"], test, "test : evenements [%d, %d), les deux fragments" % (cut, n_ev))):
        with open(path, "w") as g:
            g.write("# transfer_test.py, etape selection, reco %s\n" % cfg["reco_file"])
            g.write("# %s\n" % quoi)
            g.write("# Z dans [%d, %d] (0 = pas de borne), etiquete, contenu, >= 3 noeuds\n" % (cfg["Z_min"], cfg["Z_max"]))
            g.write("# evenement fragment Z A\n")
            for i, k in lst:
                g.write("%d %d %d %d\n" % (i, k, d["Z"][i, k], d["A"][i, k]))
    print("[transfer_test] %s : %d fragments ; %s : %d fragments ; aberrants exclus de l'entrainement : %d"
          % (cfg["sources_train"], len(train), cfg["sources_test"], len(test), n_ab))
    for nom, lst in (("entrainement", train), ("test", test)):
        zz, cnt = np.unique([d["Z"][i, k] for i, k in lst], return_counts=True)
        print("[transfer_test] %s par Z : %s" % (nom, " ".join("%d:%d" % t for t in zip(zz, cnt))))


# ------------------------------------------------------------------ modeles
def fit_models(s, cfg, faire_A, base=False):
    """classifieur Z et regression A.
    - les Z ayant moins de n_min_train fragments dans le lot sont retires (l'arret anticipe met de cote une partie de
      chaque Z) ;
    - seules les colonnes ayant au moins MIN_VAL valeurs et deux valeurs distinctes dans l'entrainement sont gardees
      (une colonne vide ou constante fait echouer scikit-learn) ; base : colonnes n_noeuds et E_profil seulement.
    Renvoie clf, reg, colonnes, diagnostic."""
    zz, cnt = np.unique(s["Z"], return_counts=True)
    rares = zz[cnt < cfg["n_min_train"]]
    if len(rares):
        s = subset(s, ~np.isin(s["Z"], rares))
    N = cfg["n_noeuds_max"]
    cand = [2 * N, 2 * N + 1] if base else range(s["X"].shape[1])
    cols = []
    for j in cand:
        x = s["X"][:, j]
        x = x[np.isfinite(x)]
        if len(x) >= MIN_VAL and x.min() < x.max():
            cols.append(j)
    cols = np.array(cols, dtype=np.int64)
    X = s["X"][:, cols]
    es = bool(cfg["early_stopping"])
    clf = HistGradientBoostingClassifier(max_iter=cfg["max_iter"], learning_rate=cfg["learning_rate"],
                                         early_stopping=es, scoring="accuracy", validation_fraction=0.1,
                                         n_iter_no_change=10, random_state=cfg["seed"])
    clf.fit(X, s["Z"])
    dg = {"n": len(s["Z"]), "rares": rares, "itZ": clf.n_iter_, "itA": 0,
          "accZ_entr": last(clf.train_score_), "accZ_val": last(clf.validation_score_),
          "rmseA_entr": np.nan, "rmseA_val": np.nan}
    reg = None
    if faire_A:
        reg = HistGradientBoostingRegressor(max_iter=cfg["max_iter"], learning_rate=cfg["learning_rate"],
                                            early_stopping=es, scoring="neg_root_mean_squared_error",
                                            validation_fraction=0.1, n_iter_no_change=10, random_state=cfg["seed"])
        reg.fit(X, s["A"])
        dg["itA"] = reg.n_iter_
        dg["rmseA_entr"] = -last(reg.train_score_)
        dg["rmseA_val"] = -last(reg.validation_score_)
    return clf, reg, cols, dg


def last(a):
    """derniere valeur d'un historique de score (NaN s'il est vide : pas d'arret anticipe)"""
    a = np.asarray(a, dtype=float)
    return float(a[-1]) if a.size else np.nan


def full_imp(pi, cols, n):
    """importances remises sur toutes les colonnes (NaN pour les colonnes absentes de l'entrainement)"""
    mu, sd = np.full(n, np.nan), np.full(n, np.nan)
    mu[cols], sd[cols] = pi.importances_mean, pi.importances_std
    return mu, sd


# ------------------------------------------------------------------ mesures
STATS = ("n", "acc", "biaisZ", "frac1", "biaisA", "sigA")


def group_stats(g, G, w, ok_z, dz, da):
    """statistiques ponderees par groupe (bincount)"""
    n = np.bincount(g, w, minlength=G)
    nn = np.where(n > 0, n, np.nan)
    acc = np.bincount(g, w * ok_z, minlength=G) / nn
    bz = np.bincount(g, w * dz, minlength=G) / nn
    f1 = np.bincount(g, w * (np.abs(dz) == 1), minlength=G) / nn
    ba = np.bincount(g, w * da, minlength=G) / nn
    m2 = np.bincount(g, w * da * da, minlength=G) / nn
    sa = np.sqrt(np.clip(m2 - ba * ba, 0.0, None))
    return {"n": n, "acc": acc, "biaisZ": bz, "frac1": f1, "biaisA": ba, "sigA": sa}


def measure(t, Zp, Ap, groupings, cfg, mask=None):
    """groupings : {nom: (indices de groupe, nombre de groupes)} ; renvoie {nom: (valeurs, erreurs, repliques)} ;
    bootstrap par evenement, tirages identiques pour tous les modeles (meme graine, memes evenements)"""
    ok_z = (Zp == t["Z"]).astype(float)
    dz = (Zp - t["Z"]).astype(float)
    da = (Ap - t["A"]) if Ap is not None else np.zeros(len(Zp))
    w0 = np.ones(len(Zp)) if mask is None else mask.astype(float)
    uev, inv = np.unique(t["ev"], return_inverse=True)
    out = {}
    nom_val = {nom: group_stats(g, G, w0, ok_z, dz, da) for nom, (g, G) in groupings.items()}
    reps = {nom: {k: [] for k in STATS} for nom in groupings}
    rng = np.random.default_rng(cfg["seed"] + 1)
    for b in range(cfg["n_bootstrap"]):
        cnt = np.bincount(rng.integers(len(uev), size=len(uev)), minlength=len(uev))
        w = w0 * cnt[inv]
        for nom, (g, G) in groupings.items():
            st = group_stats(g, G, w, ok_z, dz, da)
            for k in STATS:
                reps[nom][k].append(st[k])
    for nom in groupings:
        r = {k: np.array(reps[nom][k]) for k in STATS}
        err = {k: np.nanstd(r[k], axis=0) if len(r[k]) > 1 else np.full_like(nom_val[nom][k], np.nan) for k in STATS}
        out[nom] = (nom_val[nom], err, r)
    return out


def quantile_bins(x, n):
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n + 1)))
    g = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    return edges, g


# ------------------------------------------------------------------ etape test
def test(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import LogNorm

    rng = np.random.default_rng(cfg["seed"])
    N = cfg["n_noeuds_max"]
    names = feature_names(N)
    faire_A = True
    d = load_h5(cfg["reco_file"])
    e_tr, f_tr = read_sources(cfg["sources_train"])
    e_te, f_te = read_sources(cfg["sources_test"])
    if len(np.intersect1d(e_tr, e_te)):
        sys.exit("[transfer_test] des evenements sont a la fois dans sources_train et sources_test")
    R, ntr1 = build_set(d, e_tr, f_tr, cfg)
    T, ntr2 = build_set(d, e_te, f_te, cfg)
    print("[transfer_test] reco : entrainement %d fragments, test %d fragments (%d evenements) ; tronques a %d noeuds : "
          "%d / %d" % (len(R["Z"]), len(T["Z"]), len(np.unique(T["ev"])), N, ntr1, ntr2))
    excl = read_aberrants(cfg["aberrants_dir"])
    T_ab = np.array([(2 * e + k) in excl for e, k in zip(e_te, f_te)], dtype=bool)
    if excl:
        print("[transfer_test] aberrants dans le test : %d (%.2f %%)" % (T_ab.sum(), 100.0 * T_ab.mean()))

    G, GT = {}, {}
    for nom, path in cfg["gen_train"].items():
        G[nom], nt = gen_set(path, cfg, d["delta"])
        print("[transfer_test] genere %s : %d profils (%s), tronques %d" % (nom, len(G[nom]["Z"]), path, nt))
        miss = np.setdiff1d(np.unique(e_tr), np.unique(G[nom]["ev"]))
        if len(miss):
            print("[transfer_test] ATTENTION : %d evenements de sources_train sans profil genere dans %s" % (len(miss), path))
        extra = np.setdiff1d(np.unique(G[nom]["ev"]), np.unique(e_tr))
        if len(extra):
            sys.exit("[transfer_test] %s contient %d evenements hors de sources_train" % (path, len(extra)))
    for nom, path in cfg["gen_test"].items():
        GT[nom], nt = gen_set(path, cfg, d["delta"])
        print("[transfer_test] genere (test) %s : %d profils (%s)" % (nom, len(GT[nom]["Z"]), path))

    # groupes de mesure sur la reco de test
    zs = np.unique(T["Z"])
    gZ = np.searchsorted(zs, T["Z"])
    e_incl, gI = quantile_bins(T["incl"], cfg["n_tranches_incl"])
    e_E, gE = quantile_bins(T["E"], cfg["n_tranches_E"])
    groupings = {"global": (np.zeros(len(gZ), dtype=np.int64), 1), "Z": (gZ, len(zs)),
                 "incl": (gI, len(e_incl) - 1), "E": (gE, len(e_E) - 1)}

    # ensembles d'entrainement
    ev_u = np.unique(R["ev"])
    perm = rng.permutation(ev_u)
    half1 = np.sort(perm[:len(perm) // 2])
    half2 = np.sort(perm[len(perm) // 2:])
    plan = []                                          # (nom du modele, ensemble, version)
    if "reco" in cfg["modeles"]:
        plan.append(("reco", R, None, False))
    if "base" in cfg["modeles"]:
        plan.append(("base", R, None, True))
    if "temoin" in cfg["modeles"]:
        plan.append(("reco_moitie1", subset(R, np.isin(R["ev"], half1)), None, False))
        plan.append(("reco_moitie2", subset(R, np.isin(R["ev"], half2)), None, False))
    for v in G:
        if "gen" in cfg["modeles"] or "gen-gen" in cfg["modeles"]:
            plan.append(("gen_" + v, G[v], v, False))
        if "reco+gen" in cfg["modeles"]:
            plan.append(("reco+gen_" + v, concat(R, G[v]), v, False))
        if "mix50" in cfg["modeles"]:
            plan.append(("mix50_" + v, concat(subset(R, np.isin(R["ev"], half1)),
                                              subset(G[v], np.isin(G[v]["ev"], half2))), v, False))

    res, res_ab, res_gg, conf, imp, niter = {}, {}, {}, {}, {}, {}
    for nom, s, v, base in plan:
        print("[transfer_test] %s : entrainement sur %d profils ..." % (nom, len(s["Z"])))
        sys.stdout.flush()
        clf, reg, cols, dg = fit_models(s, cfg, faire_A, base)
        XT = T["X"][:, cols]
        niter[nom] = dg
        if len(dg["rares"]):
            print("[transfer_test] %s : Z retires de l'entrainement (< %d fragments) : %s"
                  % (nom, cfg["n_min_train"], " ".join("%d" % z for z in dg["rares"])))
        for cible, it in (("Z", dg["itZ"]), ("A", dg["itA"])):
            if cfg["early_stopping"] and it >= cfg["max_iter"]:
                print("[transfer_test] ATTENTION : %s, modele %s : max_iter = %d atteint (non converge)"
                      % (nom, cible, cfg["max_iter"]))
        Zp = clf.predict(XT)
        Ap = reg.predict(XT) if reg is not None else None
        res[nom] = measure(T, Zp, Ap, groupings, cfg)
        if excl:
            res_ab[nom] = measure(T, Zp, Ap, {"global": groupings["global"]}, cfg, mask=~T_ab)["global"]
        conf[nom] = (T["Z"], Zp)
        g = res[nom]["global"][0]
        print("[transfer_test] %s : Z exactitude %.4f, |dZ| = 1 %.4f ; A biais %+.3f, resolution %.3f (iterations %d, %d ;"
              " exactitude Z entr./valid. %.4f / %.4f)" % (nom, g["acc"][0], g["frac1"][0], g["biaisA"][0], g["sigA"][0],
                                                            dg["itZ"], dg["itA"], dg["accZ_entr"], dg["accZ_val"]))
        if v is not None and nom == "gen_" + v and v in GT and "gen-gen" in cfg["modeles"]:
            U = GT[v]
            gz2 = np.searchsorted(zs, U["Z"])
            keep = (gz2 < len(zs)) & (zs[np.minimum(gz2, len(zs) - 1)] == U["Z"])
            U = subset(U, keep)
            XU = U["X"][:, cols]
            res_gg[v] = measure(U, clf.predict(XU), reg.predict(XU) if reg is not None else None,
                                {"global": (np.zeros(len(U["Z"]), dtype=np.int64), 1),
                                 "Z": (np.searchsorted(zs, U["Z"]), len(zs))}, cfg)
        if cfg["importance"] > 0 and (nom == "reco" or (v is not None and nom == "gen_" + v)):
            sel = rng.choice(len(T["Z"]), min(cfg["n_importance"], len(T["Z"])), replace=False)
            pi = permutation_importance(clf, XT[sel], T["Z"][sel], scoring="accuracy",
                                        n_repeats=cfg["n_repeats"], random_state=cfg["seed"], n_jobs=1)
            imp[(nom, "Z")] = full_imp(pi, cols, len(names))
            if cfg["importance"] > 1 and reg is not None:
                pa = permutation_importance(reg, XT[sel], T["A"][sel], scoring="neg_root_mean_squared_error",
                                            n_repeats=cfg["n_repeats"], random_state=cfg["seed"], n_jobs=1)
                imp[(nom, "A")] = full_imp(pa, cols, len(names))

    write_outputs(cfg, res, res_ab, res_gg, conf, imp, niter, zs, e_incl, e_E, names, T, plt, PdfPages, LogNorm)


# ------------------------------------------------------------------ sorties
def fmt(v, e, p="%.4f"):
    return (p + " +- " + p) % (v, e)


def write_outputs(cfg, res, res_ab, res_gg, conf, imp, niter, zs, e_incl, e_E, names, T, plt, PdfPages, LogNorm):
    out = cfg["output"]
    mods = list(res.keys())
    nmin = cfg["n_min_test"]
    L = ["# transfer_test : reco %s" % cfg["reco_file"],
         "# entrainement : %s ; test : %s (reco, deux fragments par evenement)" % (cfg["sources_train"], cfg["sources_test"]),
         "# genere : %s" % ", ".join("%s:%s" % t for t in cfg["gen_train"].items()),
         "# erreurs : bootstrap par evenement (%d tirages), memes tirages pour tous les modeles" % cfg["n_bootstrap"],
         "# A : masse apres emission des neutrons (frag_A) ; resolution = ecart-type de A_pred - A", "",
         "## Resultats globaux sur la reco de test"]
    hdr = "%-18s %-20s %-20s %-20s %-20s %-20s" % ("modele", "exactitude Z", "|dZ| = 1", "biais Z", "biais A",
                                                    "resolution A")
    if res_ab:
        hdr += " %-20s %-14s" % ("exact. sans aberr.", "resol. A s.a.")
    L.append(hdr)
    for m in mods:
        g, e, _ = res[m]["global"]
        line = "%-18s %-20s %-20s %-20s %-20s %-20s" % (m, fmt(g["acc"][0], e["acc"][0]), fmt(g["frac1"][0], e["frac1"][0]),
                                                        fmt(g["biaisZ"][0], e["biaisZ"][0]),
                                                        fmt(g["biaisA"][0], e["biaisA"][0], "%.3f"),
                                                        fmt(g["sigA"][0], e["sigA"][0], "%.3f"))
        if res_ab:
            ga, ea, _ = res_ab[m]
            line += " %-20s %-14s" % (fmt(ga["acc"][0], ea["acc"][0]), "%.3f" % ga["sigA"][0])
        L.append(line)

    # ecarts apparies au modele reco (erreur : bootstrap du test seulement) et temoin (variabilite d'entrainement)
    if "reco" in res:
        L += ["", "## Ecarts au modele reco (meme test ; erreur = bootstrap du test, apparie)",
              "%-18s %-22s %-22s %-22s" % ("modele", "d exactitude Z", "d biais A", "d resolution A")]
        r0 = res["reco"]["global"]
        for m in mods:
            if m == "reco":
                continue
            r1 = res[m]["global"]
            cells = []
            for k, p in (("acc", "%+.4f"), ("biaisA", "%+.3f"), ("sigA", "%+.3f")):
                dv = r1[0][k][0] - r0[0][k][0]
                de = np.nanstd(r1[2][k][:, 0] - r0[2][k][:, 0])
                cells.append((p + " +- %.4f") % (dv, de))
            L.append("%-18s %-22s %-22s %-22s" % (m, cells[0], cells[1], cells[2]))
        if "reco_moitie1" in res and "reco_moitie2" in res:
            a, b = res["reco_moitie1"]["global"][0], res["reco_moitie2"]["global"][0]
            L.append("# temoin (variabilite d'entrainement, a 50 %% de la statistique) : |d exactitude| = %.4f, "
                     "|d biais A| = %.3f, |d resolution A| = %.3f"
                     % (abs(a["acc"][0] - b["acc"][0]), abs(a["biaisA"][0] - b["biaisA"][0]), abs(a["sigA"][0] - b["sigA"][0])))

    L += ["", "## Diagnostic des modeles (entr. : partie de l'entrainement ; valid. : 10 %% mis de cote pour l'arret "
          "anticipe ; max_iter = %d)" % cfg["max_iter"],
          "%-18s %-8s %-9s %-11s %-11s %-9s %-11s %-11s  %s" % ("modele", "n entr.", "iter. Z", "exact. entr", "exact. val.",
                                                             "iter. A", "RMSE A entr", "RMSE A val.", "Z retires")]
    for m in mods:
        dg = niter[m]
        es = cfg["early_stopping"]
        L.append("%-18s %-8d %-9s %-11.4f %-11.4f %-9s %-11.3f %-11.3f  %s"
                 % (m, dg["n"], "%d%s" % (dg["itZ"], "*" if es and dg["itZ"] >= cfg["max_iter"] else ""), dg["accZ_entr"],
                    dg["accZ_val"], "%d%s" % (dg["itA"], "*" if es and dg["itA"] >= cfg["max_iter"] else ""),
                    dg["rmseA_entr"], dg["rmseA_val"], " ".join("%d" % z for z in dg["rares"]) or "-"))
    L.append("# * : max_iter atteint (non converge) ; NaN : pas d'arret anticipe (early_stopping = 0)")

    if res_gg:
        L += ["", "## Modele gen teste sur le genere (gen-gen)"]
        for v, r in res_gg.items():
            g, e, _ = r["global"]
            L.append("gen_%-14s exactitude Z %s ; biais A %s ; resolution A %s"
                     % (v, fmt(g["acc"][0], e["acc"][0]), fmt(g["biaisA"][0], e["biaisA"][0], "%.3f"),
                        fmt(g["sigA"][0], e["sigA"][0], "%.3f")))

    # par Z : exactitude et resolution A, modeles principaux
    main = [m for m in mods if m == "reco" or m.startswith("gen_")]
    L += ["", "## Par Z (fragments de test >= %d) : exactitude Z / resolution A" % nmin,
          "%-4s %-7s " % ("Z", "n") + " ".join("%-24s" % m for m in main)]
    nZ = res[mods[0]]["Z"][0]["n"]
    for j, z in enumerate(zs):
        if nZ[j] < nmin:
            continue
        cells = []
        for m in main:
            v, e, _ = res[m]["Z"]
            cells.append("%.3f+-%.3f / %.2f" % (v["acc"][j], e["acc"][j], v["sigA"][j]))
        L.append("%-4d %-7d " % (z, nZ[j]) + " ".join("%-24s" % c for c in cells))
    with open(out + ".txt", "w") as g:
        g.write("\n".join(L) + "\n")

    # fichiers csv
    for grp, labels in (("Z", ["%d" % z for z in zs]),
                        ("incl", ["%.2f_%.2f" % (e_incl[j], e_incl[j + 1]) for j in range(len(e_incl) - 1)]),
                        ("E", ["%.2f_%.2f" % (e_E[j], e_E[j + 1]) for j in range(len(e_E) - 1)])):
        with open("%s_%s.csv" % (out, "parZ" if grp == "Z" else grp), "w") as g:
            g.write("modele,%s,%s\n" % (grp, ",".join("%s,%s_err" % (k, k) for k in STATS if k != "n") + ",n"))
            for m in mods:
                v, e, _ = res[m][grp]
                for j, lab in enumerate(labels):
                    g.write("%s,%s,%s,%d\n" % (m, lab, ",".join("%.6g,%.6g" % (v[k][j], e[k][j])
                                                                 for k in STATS if k != "n"), v["n"][j]))

    # figures
    with PdfPages(out + ".pdf") as pdf:
        versions = list(cfg["gen_train"].keys())
        pages = [("reco, base, temoin et generes", [m for m in mods if m.startswith("reco_moitie") or m == "reco"
                                                     or m == "base" or m.startswith("gen_")])]
        for v in versions:
            pages.append(("version " + v, [m for m in mods if m == "reco" or m.endswith("_" + v)]))
        cZ = zs
        cI = 0.5 * (e_incl[1:] + e_incl[:-1])
        cE = 0.5 * (e_E[1:] + e_E[:-1])
        okZ = nZ >= nmin
        for titre, sel in pages:
            fig, ax = plt.subplots(4, 3, figsize=(14, 15))
            panels = [(0, 0, "Z", "acc", "exactitude Z"), (0, 1, "Z", "biaisZ", "biais Z"),
                      (0, 2, "Z", "frac1", "fraction |dZ| = 1"), (1, 0, "Z", "biaisA", "biais A"),
                      (1, 1, "Z", "sigA", "resolution A"), (2, 0, "incl", "acc", "exactitude Z"),
                      (2, 1, "incl", "biaisA", "biais A"), (2, 2, "incl", "sigA", "resolution A"),
                      (3, 0, "E", "acc", "exactitude Z"), (3, 1, "E", "biaisA", "biais A"), (3, 2, "E", "sigA", "resolution A")]
            for r, c, grp, k, lab in panels:
                a = ax[r, c]
                for im, m in enumerate(sel):
                    v, e, _ = res[m][grp]
                    if grp == "Z":
                        x, y, ye = cZ[okZ], v[k][okZ], e[k][okZ]
                    else:
                        x, y, ye = (cI if grp == "incl" else cE), v[k], e[k]
                    a.errorbar(x + 0.08 * (im - len(sel) / 2.0) * (1 if grp == "Z" else 0), y, yerr=ye, fmt="o-",
                               ms=3, lw=0.8, label=m)
                a.set_xlabel({"Z": "Z", "incl": "inclinaison (degres)", "E": "E_profil (MeV)"}[grp])
                a.set_ylabel(lab)
                if r == 0 and c == 0:
                    a.legend(fontsize=7)
            a = ax[1, 2]
            a.axis("off")
            txt = [titre, ""]
            for m in sel:
                g, e, _ = res[m]["global"]
                txt.append("%s : Z %.4f +- %.4f ; A %+.3f, sigma %.3f" % (m, g["acc"][0], e["acc"][0], g["biaisA"][0],
                                                                         g["sigA"][0]))
            a.text(0.0, 1.0, "\n".join(txt), fontsize=8, va="top", family="monospace")
            fig.suptitle("Test de transfert : %s (test = reco)" % titre)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # matrices de confusion (lignes normalisees) : reco et generes
        cm_mods = [m for m in mods if m == "reco" or m.startswith("gen_")]
        if cm_mods:
            fig, ax = plt.subplots(1, len(cm_mods), figsize=(5 * len(cm_mods), 4.6), squeeze=False)
            for j, m in enumerate(cm_mods):
                zt, zp = conf[m]
                M = np.zeros((len(zs), len(zs)))
                ip = np.searchsorted(zs, zp)
                good = (ip < len(zs)) & (zs[np.minimum(ip, len(zs) - 1)] == zp)
                np.add.at(M, (np.searchsorted(zs, zt[good]), ip[good]), 1.0)
                M = M / np.maximum(M.sum(axis=1, keepdims=True), 1.0)
                a = ax[0, j]
                h = a.imshow(np.where(M > 0, M, np.nan), origin="lower", norm=LogNorm(vmin=1e-3, vmax=1.0),
                             extent=(zs[0] - 0.5, zs[-1] + 0.5, zs[0] - 0.5, zs[-1] + 0.5), cmap="viridis")
                a.set_xlabel("Z predit")
                a.set_ylabel("Z vrai")
                a.set_title(m, fontsize=9)
                fig.colorbar(h, ax=a, fraction=0.046)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # importances par colonne : reco et chaque version generee
        N = cfg["n_noeuds_max"]
        for cible in ("Z", "A"):
            keys = [k for k in imp if k[1] == cible]
            if not keys:
                continue
            fig, ax = plt.subplots(3, 1, figsize=(13, 11))
            for (m, _) in keys:
                mu, sd = imp[(m, cible)]
                ax[0].errorbar(np.arange(N), mu[:N], yerr=sd[:N], fmt="o-", ms=2, lw=0.7, label=m)
                ax[1].errorbar(np.arange(N), mu[N:2 * N], yerr=sd[N:2 * N], fmt="o-", ms=2, lw=0.7, label=m)
            ax[0].set_xlabel("noeud depuis le vertex")
            ax[1].set_xlabel("noeud depuis la fin")
            for a in ax[:2]:
                a.set_ylabel("perte (%s)" % ("exactitude Z" if cible == "Z" else "RMSE A"))
                a.legend(fontsize=7)
            ax[2].axis("off")
            txt = ["importances (%s), colonnes n_noeuds et E_profil :" % cible]
            for (m, _) in keys:
                mu, sd = imp[(m, cible)]
                order = np.argsort(-np.nan_to_num(mu, nan=-1e30))[:10]
                txt.append("%-12s n_noeuds %.4f, E_profil %.4f ; 10 premieres : %s"
                           % (m, mu[2 * N], mu[2 * N + 1], ", ".join("%s %.3f" % (names[i], mu[i]) for i in order)))
            ax[2].text(0.0, 1.0, "\n".join(txt), fontsize=7, va="top", family="monospace")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print("[transfer_test] rapport : %s.txt ; figures : %s.pdf ; tableaux : %s_parZ.csv, %s_incl.csv, %s_E.csv"
          % (out, out, out, out, out))


def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "transfer_test.cfg")
    if cfg["etape"] == "selection":
        selection(cfg)
    else:
        test(cfg)


if __name__ == "__main__":
    main()
