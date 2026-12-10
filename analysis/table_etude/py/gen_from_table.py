#!/usr/bin/env python3
"""
gen_from_table.py : generateur de REFERENCE pour les tables de profils aux formats 3 et 4 (modele local), et test
de bouclage. Pour chaque fragment etiquete et contenu d'un fichier de reco_profil (Z dans Z_list), genere un profil de
meme (Z, A, KE apparent) a partir de la table profil_Z<Z>.dat, et ecrit le tout dans un fichier h5 au format de
reco_profil. On peut alors passer ce fichier dans ./table_profil (noise_check, energy_check, build_table) et
comparer aux profils reconstruits.

Usage :
    python3 gen_from_table.py gen_from_table.cfg

Fichier de configuration (cle = valeur, '#' commence un commentaire, une cle inconnue est une erreur) :
    table_dir = tables          dossier des tables profil_Z<Z>.dat, format 3 ou 4 (obligatoire)
    commun_file =               partie commune (commun.dat de build_commun) : obligatoire pour des tables au
                                format 4, ignoree pour le format 3
    reco_file =                 fichier h5 de reco_profil : population (Z, A, KE apparent) a generer (obligatoire)
    output    = gen.h5          fichier h5 genere (format de reco_profil)
    Z_list    =                 Z a generer, separes par des virgules (obligatoire)
    seed      = 12345
    clip      = 1               1 : valeurs negatives mises a 0 (les profils reconstruits sont >= 0)
    aberrants_dir =             dossier des listes aberrants_Z<Z>.txt de table_profil : ces fragments ne sont pas
                                generes (meme population que la reco filtree) ; vide = aucun
    source_list =               fichier de fragments sources (une ligne par fragment : evenement fragment [...],
                                colonnes suivantes ignorees ; '#' commence un commentaire), par exemple
                                sources_train.txt de transfer_test.py : seuls ces fragments sont generes ; vide = tous
                                les fragments etiquetes et contenus des Z de Z_list ; exclusif avec aberrants_dir
    n_copies  = 1               profils generes par fragment source (bruit independant)

Sortie : en plus du format de reco_profil, src_event et src_frag (evenement, fragment) du fragment source de chaque
profil genere (-1 pour le fragment vide de completion).

Algorithme (en-tete de la table) :
  - KE apparent du fragment = W x integrale de son profil reconstruit (meme convention que table_profil) ;
  - delta_mm, g : tirage gaussien correle (delta_sigma_mm, g_moyenne, g_sigma, corr_delta_g) ;
  - profil moyen tire : g q_moy(x - delta_mm / (10 A)) ;
  - depart x_d : point ou l'integrale de ce profil moyen, depuis la fin, vaut KE / (A W) (e-/u) ;
  - noeuds m = 0, 1, ... en x_m = x_d - m delta / A, tant que x_m - decalage > x_fin (fin de profil calibree,
    en-tete de la table) ;
  - q_m = g q_moy(x_m - delta_mm / (10 A)) + sigma_loc(x_m) b_m, b = filtre h applique a un bruit N(0,1) par noeud ;
  - valeurs negatives mises a 0 (clip = 1), puis profil remis a l'echelle : son integrale vaut exactement KE / W.
Format 4 (en plus ; direction u du fragment lue dans reco_file, comme pour la reco) :
  - incl = atan(|u_z| / racine(u_x^2 + u_y^2)), psi = atan2(|u_x|, |u_y|) (degres), p = delta cos(incl) / pas ;
    q_thr = seuil_pad_e x p / delta ;
  - e_mm = fin_f(incl) + fin_g(psi) + sigma_fin_extra_mm N(0,1) ; kappa_p = seuil_coupe_facteur x exp(-e_mm /
    pente_fin_mm) (exposant borne a +- 1.5) ;
  - sigma_loc multiplie par racine(1 + sigma_f + sigma_g), et au noeud m = 0, 1, 2 par
    racine(vertex_facteur_variance_m x (1 + vertex_f + vertex_g)) ; filtre : rho_entree + rho_f + rho_g de la case
    (incl, psi) la plus proche ; bloc vertex : bruit filtre des noeuds 0 a 2 multiplie par Mx = L_t L_g^-1 (R_t =
    correlations du filtre + vertex_corr_ecart_01, _12, _02, bornees par vertex_corr_max ; voir vertex_transform) ;
  - noeuds generes tant que g q_moy(x_m - decalage) >= 0.25 kappa_p q_thr (et > x_fin) ;
  - apres l'integrale imposee : coupe apres le dernier noeud >= kappa_p q_thr, motif de fin tire dans la tranche
    d'inclinaison ('0' : noeud nul ; 'v' : valeur tiree en fraction de q_thr, quantiles 'contigu' ou 'apres zero'),
    puis integrale imposee a nouveau ;
  - le fichier ecrit recopie la direction (u0, u1) et le vertex du fragment source, pour angle_diag.py.

Necessite numpy et h5py.
"""
import os
import sys

import h5py
import numpy as np

CFG_KEYS = {"table_dir": None, "reco_file": None, "output": "gen.h5", "Z_list": None, "seed": "12345", "clip": "1",
            "aberrants_dir": "", "commun_file": "", "source_list": "", "n_copies": "1"}


def read_cfg(path):
    if not os.path.isfile(path):
        sys.exit("[gen_from_table] fichier de configuration introuvable : %s" % path)
    cfg = {}
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                sys.exit("[gen_from_table] %s, ligne %d : pas de '=' : %s" % (path, num, line))
            k, v = line.split("=", 1)
            k = k.strip()
            if k not in CFG_KEYS:
                sys.exit("[gen_from_table] cle inconnue dans %s : %s (cles admises : %s)" % (path, k, ", ".join(CFG_KEYS)))
            if k in cfg:
                sys.exit("[gen_from_table] cle en double dans %s : %s" % (path, k))
            cfg[k] = v.strip()
    for k, d in CFG_KEYS.items():
        if k not in cfg:
            if d is None:
                sys.exit("[gen_from_table] cle obligatoire absente de %s : %s" % (path, k))
            cfg[k] = d
    try:
        cfg["Z_list"] = [int(s) for s in cfg["Z_list"].split(",") if s.strip()]
        cfg["seed"] = int(cfg["seed"])
        cfg["clip"] = int(cfg["clip"])
        cfg["n_copies"] = int(cfg["n_copies"])
    except ValueError as err:
        sys.exit("[gen_from_table] valeur illisible dans %s : %s" % (path, err))
    if not cfg["Z_list"]:
        sys.exit("[gen_from_table] Z_list vide")
    if cfg["n_copies"] < 1:
        sys.exit("[gen_from_table] n_copies doit etre >= 1")
    if cfg["source_list"] and cfg["aberrants_dir"]:
        sys.exit("[gen_from_table] source_list et aberrants_dir sont exclusifs : la liste de sources fixe deja la "
                 "population (filtrer les aberrants au moment de la selection)")
    return cfg


def read_source_list(path):
    """fichier de fragments sources (evenement fragment [...] par ligne) -> tableau trie des indices plats
    2 x evenement + fragment"""
    if not os.path.isfile(path):
        sys.exit("[gen_from_table] liste de sources introuvable : %s" % path)
    out = []
    with open(path) as g:
        for num, line in enumerate(g, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            t = line.split()
            if len(t) < 2:
                sys.exit("[gen_from_table] %s, ligne %d : 'evenement fragment' attendu" % (path, num))
            try:
                e, k = int(t[0]), int(t[1])
            except ValueError:
                sys.exit("[gen_from_table] %s, ligne %d : entiers attendus : %s" % (path, num, line))
            if k not in (0, 1) or e < 0:
                sys.exit("[gen_from_table] %s, ligne %d : evenement >= 0 et fragment 0 ou 1 attendus" % (path, num))
            out.append(2 * e + k)
    if not out:
        sys.exit("[gen_from_table] liste de sources vide : %s" % path)
    arr = np.unique(np.array(out, dtype=np.int64))
    if len(arr) != len(out):
        print("[gen_from_table] %s : %d doublons ignores" % (path, len(out) - len(arr)))
    return arr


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


def read_commun(path):
    """commun.dat (build_commun) -> dictionnaire"""
    if not os.path.isfile(path):
        sys.exit("[gen_from_table] fichier commun introuvable : %s" % path)
    C = {"motifs": [], "cum": [], "v_contigu": [], "v_apres_zero": []}
    with open(path) as g:
        for line in g:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            t = line.split()
            k = t[0]
            if k in ("format_commun", "max_lag"):
                C[k] = int(t[1])
            elif k in ("seuil_pad_e", "pad_pitch_cm", "delta"):
                C[k] = float(t[1])
            elif k == "tranche":
                C["motifs"].append([])
                C["cum"].append([])
            elif k == "motif":
                j = int(t[1])
                C["motifs"][j].append("" if t[2] == "-" else t[2])
                C["cum"][j].append(float(t[3]))
            elif k in ("v_contigu", "v_apres_zero"):
                n = int(t[2])
                C[k].append(np.array([float(x) for x in t[3:3 + n]]))
            else:
                n = int(t[1])
                C[k] = np.array([float(x) for x in t[2:2 + n]])
    if C.get("format_commun") != 1:
        sys.exit("[gen_from_table] %s : format_commun 1 attendu" % path)
    C["cum"] = [np.array(c) for c in C["cum"]]
    return C


def design_filter(rho, K):
    """meme algorithme que design_filter (table_local.cpp) : racine du spectre 1 + 2 somme rho_k cos(2 pi f k),
    mise a 0 la ou il est negatif ; filtre symetrique de 2K + 1 valeurs, somme des carres = 1 ; rho[0] = 1"""
    NF = 4096
    f = np.arange(NF) / NF
    k = np.arange(1, len(rho))
    S = 1.0 + 2.0 * (rho[1:][None, :] * np.cos(2 * np.pi * f[:, None] * k[None, :])).sum(axis=1)
    H = np.sqrt(np.clip(S, 0.0, None))
    hk = np.array([np.mean(H * np.cos(2 * np.pi * f * j)) for j in range(K + 1)])
    h = np.concatenate([hk[:0:-1], hk])
    return h / np.sqrt((h ** 2).sum())


def vertex_transform(h, D, cmax):
    """meme algorithme que vertex_transform (table_local.cpp) : matrice 3 x 3 Mx = L_t L_g^-1 appliquee au bruit
    filtre des noeuds 0, 1, 2 ; R_g : correlations du filtre (rho_h1, rho_h2) ; R_t = R_g + D (01, 12, 02), bornees a
    +- cmax (vertex_corr_max) ; si R_t n'est pas definie positive, c02 seule est ramenee a
    c01 c12 +- 0.95 racine((1 - c01^2)(1 - c12^2)) ; identite si R_g ou R_t n'est pas definie positive"""
    r1 = float(np.sum(h[:-1] * h[1:]))
    r2 = float(np.sum(h[:-2] * h[2:]))
    Rg = np.array([[1.0, r1, r2], [r1, 1.0, r1], [r2, r1, 1.0]])
    try:
        Lg = np.linalg.cholesky(Rg)
    except np.linalg.LinAlgError:
        return np.eye(3)
    c01 = float(np.clip(r1 + D[0], -cmax, cmax))
    c12 = float(np.clip(r1 + D[1], -cmax, cmax))
    c02 = float(np.clip(r2 + D[2], -cmax, cmax))
    mid = c01 * c12
    w = 0.95 * np.sqrt((1.0 - c01 * c01) * (1.0 - c12 * c12))
    c02 = min(max(c02, mid - w), mid + w)
    Rt = np.array([[1.0, c01, c02], [c01, 1.0, c12], [c02, c12, 1.0]])
    try:
        Lt = np.linalg.cholesky(Rt)
    except np.linalg.LinAlgError:
        return np.eye(3)
    return Lt @ np.linalg.inv(Lg)


def interp_c(c, y, x):
    return float(np.interp(x, c, y))


def angles(u, delta, pitch):
    ux, uy, uz = u
    uxy = np.hypot(ux, uy)
    nu = np.sqrt(uxy * uxy + uz * uz)
    if not nu > 0:
        return 0.0, 0.0, delta / pitch
    return (np.degrees(np.arctan2(abs(uz), uxy)), np.degrees(np.arctan2(abs(ux), abs(uy))), delta * uxy / nu / pitch)


def read_table(path):
    hdr, vec = {}, {}
    with open(path) as g:
        for line in g:
            if not line.startswith("#"):
                break
            body = line[1:].strip()
            for key in ("h", "rho_entree"):
                if body.startswith(key + " ="):
                    vec[key] = np.array([float(t) for t in body.split("=", 1)[1].split()])
            parts = body.split()
            for i in range(len(parts) - 2):
                if parts[i + 1] == "=":
                    try:
                        hdr[parts[i]] = float(parts[i + 2])
                    except ValueError:
                        pass
    if int(hdr.get("format", 0)) not in (3, 4):
        sys.exit("[gen_from_table] %s : format %s, format 3 ou 4 attendu" % (path, hdr.get("format")))
    d = np.loadtxt(path, comments="#", ndmin=2)
    return hdr, vec, d


def main():
    cfg = read_cfg(sys.argv[1] if len(sys.argv) > 1 else "gen_from_table.cfg")
    rng = np.random.default_rng(cfg["seed"])
    excl = read_aberrants(cfg["aberrants_dir"])
    src_sel = read_source_list(cfg["source_list"]) if cfg["source_list"] else None
    n_src_used = 0
    with h5py.File(cfg["reco_file"], "r") as f:
        delta = float(f.attrs["delta"])
        off = np.array(f["prof_off"], dtype=np.int64)
        nn = np.array(f["n_nodes"], dtype=np.int64)
        val = np.array(f["prof_val"], dtype=float)
        fZ = np.array(f["frag_Z"], dtype=np.int64)
        fA = np.array(f["frag_A"], dtype=np.int64)
        notc = np.array(f["not_contained"], dtype=np.int64)
        U = np.stack([np.array(f["u0"], dtype=float), np.array(f["u1"], dtype=float)], axis=1).reshape(-1, 3)
        VTX = np.repeat(np.array(f["vertex"], dtype=float), 2, axis=0)
    C = read_commun(cfg["commun_file"]) if cfg["commun_file"] else None
    # integrale de chaque profil reconstruit (poids delta/2 au noeud 0, delta ensuite : RecoFile::profile_integral)
    start = np.stack([off[:-1], off[:-1] + nn[:, 0]], axis=1).ravel()
    nflat, Zf, Af, nc = nn.ravel(), fZ.ravel(), fA.ravel(), notc.ravel()

    profiles, info, src = [], [], []
    for z in cfg["Z_list"]:
        path = os.path.join(cfg["table_dir"], "profil_Z%d.dat" % z)
        if not os.path.isfile(path):
            print("[gen_from_table] pas de table pour Z = %d (%s)" % (z, path))
            continue
        hdr, vec, d = read_table(path)
        v4 = int(hdr["format"]) == 4
        if v4 and C is None:
            sys.exit("[gen_from_table] %s : table au format 4, commun_file obligatoire" % path)
        W = hdr["W"]
        xt, qt, st = d[:, 0], d[:, 2], d[:, 3]
        h = vec["h"]
        K = (len(h) - 1) // 2
        sd, gm, sgm, cdg = hdr["delta_sigma_mm"], hdr["g_moyenne"], hdr["g_sigma"], hdr["corr_delta_g"]
        if "x_fin" not in hdr:
            sys.exit("[gen_from_table] %s : pas de x_fin dans l'en-tete (table anterieure a la fin de profil calibree)" % path)
        x_fin = hdr["x_fin"]
        if v4:
            for key in ("seuil_coupe_facteur", "pente_fin_mm", "sigma_fin_extra_mm"):
                if key not in hdr:
                    sys.exit("[gen_from_table] %s : %s absent de l'en-tete (format 4)" % (path, key))
            kappa, lam, sig_end = hdr["seuil_coupe_facteur"], hdr["pente_fin_mm"], hdr["sigma_fin_extra_mm"]
            # facteurs de variance des noeuds 0, 1, 2 (table ancienne : facteur unique pour les trois)
            v1 = hdr.get("vertex_facteur_variance", 1.0)
            vtx_fac = np.array([hdr.get("vertex_facteur_variance_%d" % k, v1) for k in range(3)])
            Dv = np.array([hdr.get("vertex_corr_ecart_%s" % k, 0.0) for k in ("01", "12", "02")])
            vcmax = hdr.get("vertex_corr_max", 0.95)
            rho_in = np.concatenate([[1.0], vec["rho_entree"]])
            Lc = C["max_lag"]
            cells = {}                                   # filtres par case (incl, psi), calcules a la demande
            ni, npsi = len(C["incl_centres"]), len(C["psi_centres"])
        idx = np.nonzero((Zf == z) & (Af > 0) & (nc == 0))[0]
        if excl:
            idx = np.array([i for i in idx if int(i) not in excl], dtype=np.int64)
        if src_sel is not None:
            idx = idx[np.isin(idx, src_sel)]
            n_src_used += len(idx)
        n_over = 0
        integ_rel = []
        for i in idx:
            v = val[start[i]:start[i] + nflat[i]]
            if len(v) == 0:
                continue
            Q = delta * (0.5 * v[0] + v[1:].sum())          # e-
            A = int(Af[i])
            c = Q / A                                       # e-/u : KE apparent / (A W)
            for icop in range(cfg["n_copies"]):
                z1, z2 = rng.normal(), rng.normal()
                if v4:
                    incl, psi, pp = angles(U[i], delta, C["pad_pitch_cm"])
                    q_thr = C["seuil_pad_e"] * pp / delta
                    z3 = rng.normal()
                    e_mm = (interp_c(C["incl_centres"], C["fin_f"], incl) + interp_c(C["psi_centres"], C["fin_g"], psi)
                            + sig_end * z3)
                    kap = kappa * np.exp(np.clip(-e_mm / lam, -1.5, 1.5))
                    fs = max(0.1, 1.0 + interp_c(C["incl_centres"], C["sigma_f"], incl)
                             + interp_c(C["psi_centres"], C["sigma_g"], psi))
                    fv = max(0.1, 1.0 + interp_c(C["incl_centres"], C["vertex_f"], incl)
                             + interp_c(C["psi_centres"], C["vertex_g"], psi))
                    ci = int(np.argmin(np.abs(C["incl_centres"] - incl)))
                    cj = int(np.argmin(np.abs(C["psi_centres"] - psi)))
                    if (ci, cj) not in cells:
                        rr = rho_in.copy()
                        for k in range(1, min(Lc, len(rr) - 1) + 1):
                            rr[k] += C["rho_f_%d" % k][ci] + C["rho_g_%d" % k][cj]
                        hc = design_filter(rr, K)
                        cells[(ci, cj)] = (hc, vertex_transform(hc, Dv, vcmax))
                    hh, Mx = cells[(ci, cj)]
                else:
                    hh = h
                dmm = sd * z1
                g = gm + sgm * (cdg * z1 + np.sqrt(max(0.0, 1.0 - cdg ** 2)) * z2)
                sh = dmm / (10.0 * A)
                # profil moyen tire sur une grille fine, integrale cumulee depuis la fin de la table
                xf = np.linspace(xt[0], xt[-1], 20 * len(xt))
                qf = g * np.interp(xf - sh, xt, qt, left=0.0, right=qt[-1])
                cum = np.concatenate([[0.0], np.cumsum(0.5 * (qf[1:] + qf[:-1]) * np.diff(xf))])
                if c > cum[-1]:
                    n_over += 1
                    xd = xt[-1]
                else:
                    xd = float(np.interp(c, cum, xf))
                # noeuds tant que x_m - decalage > x_fin (fin de profil calibree)
                M = int(np.floor((xd - (xt[0] + sh)) / (delta / A))) + 1
                xm = xd - delta / A * np.arange(M)
                keep = xm - sh > x_fin
                if v4:
                    # format 4 : pas de noeud quand le profil moyen passe sous le quart du seuil de coupe (sauf le noeud 0)
                    mtest = g * np.interp(xm - sh, xt, qt, left=0.0, right=qt[-1])
                    low = mtest < 0.25 * kap * q_thr
                    low[0] = False
                    keep = keep & ~low
                M = int(np.argmin(keep)) if not keep.all() else M
                xm = xm[:M]
                mean = g * np.interp(xm - sh, xt, qt, left=0.0, right=qt[-1])
                sig = np.interp(xm, xt, st, left=0.0, right=st[-1])
                w = rng.normal(size=M + 2 * K)
                b = np.convolve(w, hh, mode="valid")            # longueur M
                if v4 and M >= 3:
                    b[:3] = Mx @ b[:3]                          # bloc vertex
                if v4:
                    sig = sig * np.sqrt(fs)
                    nv = min(3, len(sig))
                    sig[:nv] *= np.sqrt(fv * vtx_fac[:nv])
                q = mean + sig * b
                if cfg["clip"]:
                    q = np.clip(q, 0.0, None)
                # integrale imposee : l'integrale du profil genere vaut exactement l'energie d'entree
                Qg0 = delta * (0.5 * q[0] + q[1:].sum()) if len(q) else 0.0
                if Qg0 > 0:
                    q = q * (Q / Qg0)
                if v4 and len(q):
                    lit = np.nonzero(q >= kap * q_thr)[0]
                    if len(lit):
                        q = q[:lit[-1] + 1]
                        jb = int(np.searchsorted(C["motifs_bornes"][1:-1], incl, side="right"))
                        mo = C["motifs"][jb][min(int(np.searchsorted(C["cum"][jb], rng.random())), len(C["motifs"][jb]) - 1)]
                        tail = []
                        for kk, ch in enumerate(mo):
                            if ch == "0":
                                tail.append(0.0)
                            else:
                                qv = C["v_apres_zero"][jb] if (kk > 0 and mo[kk - 1] == "0") else C["v_contigu"][jb]
                                tail.append(np.interp(rng.random(), C["quantiles_niveaux"], qv) * q_thr)
                        q = np.concatenate([q, tail])
                        Qg1 = delta * (0.5 * q[0] + q[1:].sum())
                        if Qg1 > 0:
                            q = q * (Q / Qg1)
                profiles.append(q)
                src.append(i)
                info.append((z, A, Q * W * 1.0e-6))
                Qg = delta * (0.5 * q[0] + q[1:].sum()) if len(q) else 0.0
                integ_rel.append(Qg / Q - 1.0)
        ir = np.array(integ_rel)
        print("[gen_from_table] Z = %d : %d profils generes (%d au-dela de la table) ; integrale generee / cible - 1 : "
              "moyenne %.2e, ecart-type %.3g" % (z, len(ir), n_over, ir.mean() if len(ir) else np.nan,
                                                 ir.std() if len(ir) else np.nan))
    if src_sel is not None:
        print("[gen_from_table] liste de sources %s : %d fragments, %d generes (x %d copies)"
              % (cfg["source_list"], len(src_sel), n_src_used, cfg["n_copies"]))
        if n_src_used < len(src_sel):
            print("[gen_from_table] ATTENTION : %d fragments de la liste non generes (Z hors Z_list ou sans table, "
                  "non etiquete ou non contenu)" % (len(src_sel) - n_src_used))
    if not profiles:
        sys.exit("[gen_from_table] rien a ecrire")
    if len(profiles) % 2:
        profiles.append(np.zeros(0))
        info.append((-1, -1, np.nan))
        src.append(-1)
    n = len(profiles) // 2
    nnod = np.array([[len(profiles[2 * e + k]) for k in range(2)] for e in range(n)], dtype="i4")
    with h5py.File(cfg["output"], "w") as f:
        f.attrs["delta"] = delta
        f.attrs["y_plane"] = 0.0
        f.attrs["version"] = "gen_from_table"
        f.attrs["source"] = cfg["table_dir"]
        f.attrs["convention"] = "profils generes par gen_from_table.py (fragments ranges deux par deux)"
        f["event_index"] = np.arange(n, dtype="i8")
        f["event_id"] = np.arange(n, dtype="i8")
        # direction et vertex du fragment source (angle_diag.py) ; fragment vide : direction (1, 0, 0)
        uu = np.array([U[j] if j >= 0 else [1.0, 0.0, 0.0] for j in src])
        vv = np.array([VTX[j] if j >= 0 else [0.0, 0.0, 0.0] for j in src])
        f["vertex"] = vv[0::2]
        f["u0"] = uu[0::2]
        f["u1"] = uu[1::2]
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
        f.attrs["n_copies"] = cfg["n_copies"]
        f.attrs["source_list"] = cfg["source_list"]
    print("[gen_from_table] %d profils -> %s (frag_KE_true = KE apparent cible)" % (len(profiles), cfg["output"]))


if __name__ == "__main__":
    main()
