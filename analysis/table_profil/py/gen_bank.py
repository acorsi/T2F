#!/usr/bin/env python3
"""
gen_bank.py : generation "table + banque de fluctuations" pour le test de transfert (transfer_test.py).

Chaque profil cible est construit sur le profil moyen de la table de son Z, avec les fluctuations d'un profil reco
DONNEUR : decalage de la chute et echelle (en unites reduites par les dispersions mesurees sur la reco), ecart du
vertex et de la fin de trace, et residus reduits noeud par noeud. Les fluctuations sont donc des fluctuations REELLES
de la reco : c'est la limite de ce qu'un modele de fluctuations (filtre, chaine de Markov, ...) peut atteindre.
Algorithme de la banque : celui de bank_test.py (fonctions importees), avec :
  - cibles et donneurs pris dans des listes de fragments (sources_train.txt de transfer_test.py) : les evenements
    de test ne servent jamais ;
  - un fragment n'est jamais son propre donneur ; chaque donneur sert une seule fois tant que c'est possible
    (reutilisations comptees) ;
  - donneur = meme_Z (meme Z que la cible : limite du gain possible) ou autre_Z (Z different : mise en commun
    des fluctuations entre Z) ; meme_Z sans donneur disponible (Z rare) : repli sur autre_Z (compte) ;
  - longueur attendue de la cible : longueur du modele sans fluctuation (du depart donne par la table pour son
    energie jusqu'a x_fin) + ecart median, sur les donneurs de son Z, entre leur longueur reelle et leur longueur du
    modele (au format 4, x_fin est le debut du support de q_moy, pas la fin des profils, coupes au seuil) ;
  - choix du donneur sur la longueur du MODELE (sans fluctuation, donnee par l'energie et la table) : la longueur
    generee vaut environ la longueur reelle du donneur + (longueur du modele de la cible - celle du donneur) ; il suffit
    donc que la longueur du modele du donneur soit >= celle de la cible + marge_noeuds ; parmi ces donneurs, les MOINS
    UTILISES d'abord (une
    reutilisation n'arrive qu'apres que tous les candidats ont servi autant de fois : pas de grappes), puis tirage
    parmi les n_voisins de longueur la plus proche ; si n_tranches_incl > 0, dans la meme tranche d'inclinaison que la
    cible (tranches : quantiles des donneurs ; tranche vide : toutes inclinaisons, compte) ;
  - garder_zeros = 1 : les noeuds exactement nuls du donneur (fin de trace, trous) restent nuls dans le profil
    genere, puis l'integrale est imposee a nouveau.
Placement des residus (comme bank_test.py) : noeuds 0 a 2 = vertex du donneur ; les suivants = fin de la sequence du
donneur, calee sur la fin de trace (les noeuds du milieu du donneur, en trop, sont sautes).
L'energie (integrale imposee KE / W) est celle du profil reco de la cible, comme gen_from_table.py.

Usage (depuis le dossier table_profil) :
    python3 py/gen_bank.py py/gen_bank_memeZ.cfg

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    reco_file      =              fichier h5 de reco_profil (obligatoire)
    table_dir      =              tables completes (profil_Z<Z>.dat avec ligne mesure_reco) (obligatoire)
    source_list    =              fragments cibles (evenement fragment ...) (obligatoire)
    donneurs       =              fragments donneurs (meme format) (obligatoire)
    donneur        = meme_Z       meme_Z ou autre_Z
    n_voisins      = 50
    n_tranches_incl = 0           > 0 : donneur dans la meme tranche d'inclinaison que la cible ; a n'utiliser
                                  qu'avec donneur = autre_Z (avec meme_Z, ce serait decouper en Z et en angle a la fois)
    marge_noeuds   = 0            longueur du modele du donneur >= celle de la cible + marge_noeuds ; plus grand :
                                  moins de noeuds sans residu (donneur plus court que le profil genere, comptes), mais
                                  plus de reutilisations
    garder_zeros   = 1
    seed           = 12345
    output         = gen_bank.h5  fichier h5 au format de gen_from_table.py (src_event, src_frag, et don_event,
                                  don_frag : donneur de chaque profil)

Necessite numpy, h5py, bank_test.py et adv_test.py (meme dossier).
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank_test as bt  # noqa: E402

CFG_KEYS = {"reco_file": None, "table_dir": None, "source_list": None, "donneurs": None, "donneur": "meme_Z",
            "n_voisins": "50", "n_tranches_incl": "0", "marge_noeuds": "0", "garder_zeros": "1", "seed": "12345",
            "output": "gen_bank.h5"}
N_VERTEX = 3


def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[gen_bank] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[gen_bank] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[gen_bank] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[gen_bank] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[gen_bank] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        for k in ("n_voisins", "n_tranches_incl", "marge_noeuds", "garder_zeros", "seed"):
            cfg[k] = int(cfg[k])
    except ValueError as err:
        sys.exit("[gen_bank] valeur illisible dans %s : %s" % (path, err))
    if cfg["donneur"] not in ("meme_Z", "autre_Z"):
        sys.exit("[gen_bank] donneur = meme_Z ou autre_Z")
    if cfg["n_voisins"] < 1:
        sys.exit("[gen_bank] n_voisins doit etre >= 1")
    if cfg["donneur"] == "meme_Z" and cfg["n_tranches_incl"] > 0:
        sys.exit("[gen_bank] donneur = meme_Z avec n_tranches_incl > 0 : decoupage en Z et en angle a la fois (interdit)")
    return cfg


def read_list(path):
    """liste de fragments (evenement fragment ...) -> tableaux evenement, fragment"""
    if not os.path.isfile(path):
        sys.exit("[gen_bank] liste introuvable : %s" % path)
    ev, fr = [], []
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            t = line.split()
            if len(t) < 2:
                sys.exit("[gen_bank] %s, ligne %d : 'evenement fragment' attendu" % (path, num))
            ev.append(int(t[0]))
            fr.append(int(t[1]))
    if not ev:
        sys.exit("[gen_bank] liste vide : %s" % path)
    return np.array(ev, dtype=np.int64), np.array(fr, dtype=np.int64)


def inclinaison(u):
    """inclinaison sur le plan des pads (degres), meme definition que gen_from_table.py"""
    return float(np.degrees(np.arctan2(abs(u[2]), np.hypot(u[0], u[1]))))


def build_donors(ev, fr, delta, off, nn, val, fZ, fA, U, T):
    """banque (algorithme de bank_test.build_bank) avec, en plus, identite, inclinaison et noeuds nuls du donneur"""
    bank = []
    n_skip = 0
    for i, k in zip(ev, fr):
        z = int(fZ[i, k])
        if z not in T or fA[i, k] <= 0:
            n_skip += 1
            continue
        tab = T[z]
        A = int(fA[i, k])
        v = bt.prof_values(i, k, off, nn, val)
        r = bt.anchor_x(v, A, delta, tab["hdr"]["Q_ref"])
        if r is None:
            n_skip += 1
            continue
        xn, x_end = r
        sh, g = bt.fit_shift_scale(xn, v, tab, A)
        if not (np.isfinite(sh) and np.isfinite(g)):
            n_skip += 1
            continue
        mean = g * np.interp(xn - sh, tab["x"], tab["q"], left=0.0, right=tab["q"][-1])
        sig = bt.sig_eff(tab, xn)
        e = (v - mean) / sig
        c_d = delta * (0.5 * v[0] + v[1:].sum()) / A
        dxd_mm = 10.0 * A * (xn[0] - bt.x_start(tab, g, sh, c_d))
        m_mod = (bt.x_start(tab, 1.0, 0.0, c_d) - tab["hdr"]["x_fin"]) / (delta / A)   # longueur du modele
        bank.append({"key": 2 * int(i) + int(k), "Z": z, "n": len(v), "incl": inclinaison(U[i, k]),
                     "doff": len(v) - m_mod, "m_mod": m_mod,
                     "dxd_mm": dxd_mm,
                     "zd": 10.0 * A * sh / tab["sd_reco"] if tab["sd_reco"] > 0 else 0.0,
                     "zg": (g - 1.0) / tab["sg_reco"] if tab["sg_reco"] > 0 else 0.0,
                     "eps_mm": 10.0 * A * (x_end - tab["hdr"]["x_fin"] - sh), "e": e, "zero": (v == 0.0)})
    return bank, n_skip


class Donors:
    """tirage des donneurs : longueur suffisante, n_voisins les plus proches inutilises, meme Z ou autre Z, jamais
    la cible elle-meme, meme tranche d'inclinaison si demande"""
    def __init__(self, bank, edges):
        self.b = bank
        self.n = np.array([d["n"] for d in bank])
        self.m = np.array([d["m_mod"] for d in bank])         # longueur du modele (critere de choix)
        self.Z = np.array([d["Z"] for d in bank])
        self.key = np.array([d["key"] for d in bank])
        self.edges = edges
        if edges is not None:
            self.tr = self.tranche(np.array([d["incl"] for d in bank]))
        self.order = np.argsort(self.m, kind="stable")
        self.used = np.zeros(len(bank), dtype=np.int64)       # nombre d'utilisations
        self.cnt = {"tirages": 0, "reutilises": 0, "repli_autre_Z": 0, "repli_inclinaison": 0, "trop_courts": 0}

    def tranche(self, x):
        return np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, len(self.edges) - 2)

    def draw(self, m_need, z, key, incl, mode, n_vois, rng):
        """m_need : longueur du modele minimale du donneur"""
        self.cnt["tirages"] += 1
        ms = self.m[self.order]
        base = self.order[int(np.searchsorted(ms, m_need)):]
        base = base[self.key[base] != key]                   # jamais la cible elle-meme
        if len(base) == 0:                                   # aucun donneur assez long : les plus longs
            base = self.order[::-1]
            base = base[self.key[base] != key]
            self.cnt["trop_courts"] += 1
        sel = base[self.Z[base] == z] if mode == "meme_Z" else base[self.Z[base] != z]
        if len(sel) == 0:
            sel = base[self.Z[base] != z]
            self.cnt["repli_autre_Z"] += 1
        if len(sel) == 0:                                    # autre_Z sans candidat d'un autre Z : tous
            sel = base
        if self.edges is not None:
            t = self.tranche(np.array([incl]))[0]
            s2 = sel[self.tr[sel] == t]
            if len(s2):
                sel = s2
            else:
                self.cnt["repli_inclinaison"] += 1
        u = self.used[sel]
        mn = u.min()
        cand = sel[u == mn]                                  # les moins utilises (trie par longueur croissante)
        if mn > 0:
            self.cnt["reutilises"] += 1
        j = int(cand[int(rng.integers(min(n_vois, len(cand))))])
        self.used[j] += 1
        return self.b[j]


def gen_one(tab, A, KE, d, garder_zeros):
    """profil genere (algorithme de bank_test.gen_bank, donneur d impose) ; noeuds nuls du donneur gardes nuls ;
    renvoie aussi le nombre de noeuds sans residu (donneur plus court que le profil genere)"""
    h = tab["hdr"]
    W, delta = h["W"], h["delta"]
    c = KE * 1e6 / (W * A)
    dxn = delta / A
    sh = d["zd"] * tab["sd_reco"] / (10.0 * A)
    g = 1.0 + d["zg"] * tab["sg_reco"]
    xd = bt.x_start(tab, g, sh, c) + d["dxd_mm"] / (10.0 * A)
    x_end = h["x_fin"] + sh + d["eps_mm"] / (10.0 * A)
    M = max(int(round((xd - x_end) / dxn)), N_VERTEX)
    xm = x_end + dxn * (M - np.arange(M))
    e, zd = d["e"], d["zero"]
    b = np.zeros(M)
    zz = np.zeros(M, dtype=bool)
    nv = min(N_VERTEX, M, len(e))
    b[:nv] = e[:nv]
    zz[:nv] = zd[:nv]
    take = min(M - nv, len(e) - nv)
    if take > 0:
        b[M - take:] = e[len(e) - take:]
        zz[M - take:] = zd[len(e) - take:]
    q = bt.finish(tab, g, sh, xm, b, KE, W, delta, floor=True)
    if garder_zeros and zz.any() and not zz.all():
        q[zz] = 0.0
        I_e = delta * (0.5 * q[0] + q[1:].sum())
        if I_e > 0:
            q = q * (KE * 1e6 / W) / I_e
    return q, M - nv - max(take, 0)


def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "gen_bank.cfg")
    rng = np.random.default_rng(cfg["seed"])
    T = bt.load_tables(cfg["table_dir"])
    delta, off, nn, val, fZ, fA, notc = bt.load_profiles(cfg["reco_file"])
    with h5py.File(cfg["reco_file"], "r") as f:
        U = np.stack([np.array(f["u0"], dtype=float), np.array(f["u1"], dtype=float)], axis=1)
        VTX = np.array(f["vertex"], dtype=float)
    for z in T:
        if abs(T[z]["hdr"]["delta"] - delta) > 1e-9:
            sys.exit("[gen_bank] Z = %d : delta de la table %g different de la reco %g" % (z, T[z]["hdr"]["delta"], delta))
    W = T[min(T)]["hdr"]["W"]

    de, dfr = read_list(cfg["donneurs"])
    bank, n_skip = build_donors(de, dfr, delta, off, nn, val, fZ, fA, U, T)
    if not bank:
        sys.exit("[gen_bank] banque vide")
    edges = None
    if cfg["n_tranches_incl"] > 0:
        inc = np.array([d["incl"] for d in bank])
        edges = np.unique(np.quantile(inc, np.linspace(0, 1, cfg["n_tranches_incl"] + 1)))
    D = Donors(bank, edges)
    # ecart median (longueur reelle - longueur du modele) des donneurs, par Z (moins de 20 donneurs : tous les Z)
    doff = np.array([d["doff"] for d in bank])
    zb = np.array([d["Z"] for d in bank])
    med = {}
    for z in T:
        m = zb == z
        med[z] = float(np.median(doff[m])) if m.sum() >= 20 else float(np.median(doff))
    print("[gen_bank] longueur reelle - longueur du modele (noeuds), mediane par Z : %.1f a %.1f"
          % (min(med.values()), max(med.values())))
    print("[gen_bank] banque : %d donneurs (%s), %d ecartes (sans table, ancrage ou ajustement impossible) ; "
          "donneur = %s ; tranches d'inclinaison : %s" % (len(bank), cfg["donneurs"], n_skip, cfg["donneur"],
                                                          "aucune" if edges is None else
                                                          " ".join("%.1f" % x for x in edges)))

    te, tfr = read_list(cfg["source_list"])
    order = rng.permutation(len(te))                         # ordre aleatoire : l'epuisement des donneurs ne
    profiles, info, src, don, dirs, vtx = [], [], [], [], [], []   # depend pas de l'ordre des evenements
    n_notab = 0
    n_sans_res, p_sans_res = 0, 0
    dn, dM = [], []
    for j in order:
        i, k = int(te[j]), int(tfr[j])
        z = int(fZ[i, k])
        if z not in T or fA[i, k] <= 0 or notc[i, k] != 0:
            n_notab += 1
            continue
        tab = T[z]
        A = int(fA[i, k])
        v = bt.prof_values(i, k, off, nn, val)
        KE = W * delta * (0.5 * v[0] + v[1:].sum()) * 1e-6
        m_mod = (bt.x_start(tab, 1.0, 0.0, KE * 1e6 / (W * A)) - tab["hdr"]["x_fin"]) / (delta / A)
        M0 = int(round(m_mod + med[z]))
        dM.append(len(v) - M0)
        d = D.draw(m_mod + cfg["marge_noeuds"], z, 2 * i + k, inclinaison(U[i, k]), cfg["donneur"], cfg["n_voisins"], rng)
        q, nsr = gen_one(tab, A, KE, d, cfg["garder_zeros"])
        n_sans_res += nsr
        p_sans_res += int(nsr > 0)
        profiles.append(q)
        info.append((z, A, KE))
        src.append(2 * i + k)
        don.append(d["key"])
        dirs.append(U[i, k])
        vtx.append(VTX[i])
        dn.append(d["n"] - len(q))
    c = D.cnt
    print("[gen_bank] %d profils generes (%d cibles sans table ou non utilisables) ; tirages %d : reutilises %d "
          "(%.1f %%), repli autre Z %d, repli inclinaison %d, aucun donneur assez long %d"
          % (len(profiles), n_notab, c["tirages"], c["reutilises"], 100.0 * c["reutilises"] / max(c["tirages"], 1),
             c["repli_autre_Z"], c["repli_inclinaison"], c["trop_courts"]))
    print("[gen_bank] noeuds sans residu (donneur trop court) : %d sur %d profils (%d noeuds)"
          % (p_sans_res, len(profiles), n_sans_res))
    dM = np.array(dM)
    print("[gen_bank] longueur reelle de la cible - longueur attendue (noeuds) : mediane %.1f, 5 %% / 95 %% : %.1f / %.1f"
          % (np.median(dM), np.percentile(dM, 5), np.percentile(dM, 95)))
    mult = D.used[D.used > 0]
    print("[gen_bank] donneurs utilises : %d ; multiplicite max %d ; profils dont le donneur sert > 1 fois : %.1f %%, "
          "> 5 fois : %.1f %%" % (len(mult), mult.max(), 100.0 * mult[mult > 1].sum() / mult.sum(),
                                  100.0 * mult[mult > 5].sum() / mult.sum()))
    dn = np.array(dn)
    print("[gen_bank] longueur donneur - longueur generee (noeuds) : mediane %.1f, 90 %% < %.1f"
          % (np.median(dn), np.percentile(dn, 90)))
    if not profiles:
        sys.exit("[gen_bank] rien a ecrire")
    if len(profiles) % 2:
        profiles.append(np.zeros(0))
        info.append((-1, -1, np.nan))
        src.append(-1)
        don.append(-1)
        dirs.append(np.array([1.0, 0.0, 0.0]))
        vtx.append(np.zeros(3))
    n = len(profiles) // 2
    nnod = np.array([[len(profiles[2 * e + k]) for k in range(2)] for e in range(n)], dtype="i4")
    with h5py.File(cfg["output"], "w") as f:
        f.attrs["delta"] = delta
        f.attrs["y_plane"] = 0.0
        f.attrs["version"] = "gen_bank"
        f.attrs["source"] = cfg["table_dir"]
        f.attrs["donneur"] = cfg["donneur"]
        f.attrs["convention"] = "profils generes par gen_bank.py (fragments ranges deux par deux)"
        f["event_index"] = np.arange(n, dtype="i8")
        f["event_id"] = np.arange(n, dtype="i8")
        dd = np.array(dirs)
        f["vertex"] = np.array(vtx)[0::2]
        f["u0"] = dd[0::2]
        f["u1"] = dd[1::2]
        f["params"] = np.zeros((n, 6))
        for nm in ("chi2_start", "chi2_geom", "chi2_prof"):
            f[nm] = np.ones(n)
        f["n_iter"] = np.ones(n, dtype="i4")
        f["n_nodes"] = nnod
        f["L_base"] = nnod * delta
        f["dL"] = np.zeros((n, 2))
        f["not_contained"] = np.zeros((n, 2), dtype="i1")
        f["tail_ratio"] = np.zeros((n, 2))
        f["tail_sigma"] = np.zeros((n, 2))
        f["frag_Z"] = np.array([[info[2 * e + k][0] for k in range(2)] for e in range(n)], dtype="i4")
        f["frag_A"] = np.array([[info[2 * e + k][1] for k in range(2)] for e in range(n)], dtype="i4")
        f["frag_KE_true"] = np.array([[info[2 * e + k][2] for k in range(2)] for e in range(n)])
        f["label_cos"] = np.ones((n, 2))
        f["prof_off"] = np.concatenate([[0], np.cumsum(nnod.sum(axis=1))]).astype("i8")
        allv = np.concatenate(profiles)
        f["prof_val"] = allv
        f["prof_sig"] = np.ones(len(allv))
        f["src_event"] = np.array([j // 2 if j >= 0 else -1 for j in src], dtype="i8").reshape(n, 2)
        f["src_frag"] = np.array([j % 2 if j >= 0 else -1 for j in src], dtype="i4").reshape(n, 2)
        f["don_event"] = np.array([j // 2 if j >= 0 else -1 for j in don], dtype="i8").reshape(n, 2)
        f["don_frag"] = np.array([j % 2 if j >= 0 else -1 for j in don], dtype="i4").reshape(n, 2)
    print("[gen_bank] %d profils -> %s" % (len(profiles), cfg["output"]))


if __name__ == "__main__":
    main()
