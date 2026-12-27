"""
end_fit.py : fin de profil "en marche" (option --end_fit 1). Necessite le serveur profile_basis_end (format "#fast 2").

Modele : pour chaque fragment k, le profil vaut l'interpolation lineaire des chapeaux pour l < R_k et 0 au-dela.
R_k (cm, le long de la trace 3D depuis le vertex) est ajuste ; le serveur coupe la charge en R_k (voxels au-dela
retires, voxel coupe garde au prorata), donc la reponse varie continument avec R_k. Les chapeaux de la grille vont
de 0 a m_R = ceil(R / delta) : la requete porte L = R (le dernier noeud est le premier au-dela de R).
La penalite de courbure ne porte que sur ces noeuds : elle ne traverse jamais la marche. Lissage uniforme : le
relachement de fin (--lam_end_fac) n'est pas applique dans ce mode.

Residu minimise (meme forme que refine_geom.py) : donnees blanchies (vraies lignes + pseudo-donnees nulles des
couronnes), puis lignes de penalite de chaque fragment COMPLETEES PAR DES ZEROS jusqu'a une longueur fixe (celle de
R_max), puis les lignes de bord au vertex (--vtx_bc). La longueur du residu ne change donc pas quand R franchit un noeud.

Phase de fin (end_chunk, a la place de refine_geom.extend_chunk, geometrie fixee) :
  1. profil sans coupure sur la grille de base Lb (longueur recalculee avec la geometrie affinee, comme avant) :
     alpha2 (fige ensuite) et valeur de depart de R = derniere descente sous 10 % du maximum, avant le premier
     noeud nul qui suit le maximum (voir start_R) ; a defaut Lb - lmargin ;
  1b. (--end_scan 1, defaut) balayage de R_depart - 0.5 a + 0.5 cm par pas de --end_scan_step (0.25 cm), fragment 0 puis 1
     (l'autre fragment garde, via le masque) ; on part du meilleur point (le chi2 en R n'est pas convexe) ;
  zone de fin (--end_mono, 1 cm par defaut) : profil decroissant impose sur les noeuds a l >= R - end_mono
     (une remontee juste avant la chute est interdite : la charge de fin ne peut plus etre "tassee" avant R) ;
     dans cette zone, la penalite de courbure est multipliee par --end_lam_fac (1 par defaut : inchangee ; < 1 :
     la contrainte de decroissance prend le relais de la regularisation, chutes plus nettes) ;
  2. Levenberg-Marquardt sur (R_0, R_1), jacobien par differences finies (--end_fd ; une difference en R_0 ne
     recalcule que le fragment 0), pas maximal --end_maxstep, R dans [2 delta, Lb + ext_max] (Lb si --ext 0) ;
  3. profil final = derniere evaluation acceptee (meme geometrie, meme R, meme lissage).
Rapidite (--end_tail 1, defaut) : la geometrie est fixe pendant cette phase et seuls les derniers chapeaux dependent de R.
  Les chapeaux m < m0 (m0 = un peu avant la zone balayee) sont pris une fois dans l'evaluation sans coupure de l'etape 1 ;
  les evaluations suivantes ne demandent au serveur que les chapeaux m >= m0 (format "#fast 3"). Resultat identique bit a
  bit (memes voxels, meme ordre) ; si un essai place R sous m0 delta, le fragment est recalcule en entier.
  (--end_gram 1, defaut) G0 = Aw Aw^T est assemble par blocs : le bloc des chapeaux de tete est calcule une fois par
  evenement ; resultat identique aux arrondis pres (pas bit a bit).
Pose dans S : R, R_sig (ecart-type tire de (J^T J)^-1, le profil etant re-ajuste a chaque evaluation), R0 (depart),
nit_R, Lb, dL (= max(0, R - Lb)), notc (R a atteint sa borne haute), M0, alpha2_f, fin = (r, c, sig, mh, ml),
c1 = (c, mh, ml) ; tailr, tails = nan (le test de queue n'a plus de sens : le profil s'arrete en R par construction).

Rien n'est modifie ailleurs : refine_geom.evaluate, extend_chunk, jac_fast restent inchanges et servent en mode d'origine.
"""
import struct
import time

import numpy as np

import fit_profile

_warned = {"lef": False}
TIMES = {"serveur": 0.0, "python": 0.0, "evaluations": 0, "requetes": 0}   # temps de la phase de fin (diagnostic)
SCAN_HALF = 0.5      # balayage de R (--end_scan 1) : R_depart +- SCAN_HALF (cm)
SCAN_STEP = 0.25     # pas du balayage (cm) par defaut (--end_scan_step)
START_FRAC = 0.10    # depart de R : derniere descente sous START_FRAC x maximum, avant le premier zero


def n_nodes(L, delta):
    """meme formule que profile_basis : M = ceil(L / delta) + 1"""
    M = int(np.ceil(L / delta - 1.0e-9)) + 1
    return max(M, 1)


def write_request_v2(path, step_eff, delta, recs):
    """format "#fast 2" ; "#fast 3" (premier chapeau m0 par fragment) si un enregistrement a m0 non nul"""
    v3 = any(max(r.get("m0", [0, 0])) > 0 for r in recs)
    with open(path, "w") as g:
        g.write("#fast 3\n" if v3 else "#fast 2\n")
        g.write("%.10g %.10g %d\n" % (step_eff, delta, len(recs)))
        for r in recs:
            g.write("%d %d\n" % (r["tag"], r["phase"]))
            g.write("%.10g %.10g %.10g\n" % tuple(r["v"]))
            g.write("%d\n" % r["mask"])
            for k in range(2):
                if v3:
                    g.write("%.12g %.12g %.12g %.12g %.12g %d\n"
                            % (r["u"][k][0], r["u"][k][1], r["u"][k][2], r["L"][k], r["R"][k], r.get("m0", [0, 0])[k]))
                else:
                    g.write("%.12g %.12g %.12g %.12g %.12g\n"
                            % (r["u"][k][0], r["u"][k][1], r["u"][k][2], r["L"][k], r["R"][k]))
            g.write("%d\n" % len(r["pads"]))
            for (pid, j0, nt) in r["pads"]:
                g.write("%d %d %d\n" % (pid, j0, nt))


def read_response_v2(path, masks, m0s=None):
    """produit (tag, mh, ml, A, mask) ; A n'a que les lignes des fragments demandes (fragment 0 d'abord), et pour
    chacun seulement les chapeaux m >= m0 (m0s[tag], format "#fast 3")"""
    with open(path, "rb") as g:
        while True:
            h = g.read(16)
            if len(h) < 16:
                return
            tag, mh, ml, nr = struct.unpack("<4i", h)
            mask = masks[tag]
            m0 = m0s[tag] if m0s is not None else (0, 0)
            nc = (mh - m0[0] if mask & 1 else 0) + (ml - m0[1] if mask & 2 else 0)
            n = nc * nr
            A = np.frombuffer(g.read(8 * n), dtype="<f8", count=n).reshape(nc, nr)
            yield tag, mh, ml, A, mask


def evaluate_end(ctx, items, lam, want_G=False, rg=None):
    """items : liste de dict  {"S", "p", "alpha2", "L" (2), "R" (2, <= 0 : pas de coupure), "mask" (1, 2, 3),
    "pad" (None ou (P0, P1) : longueur fixe des lignes de penalite de chaque fragment),
    "m0" (facultatif, (m0_0, m0_1)) : seuls les chapeaux m >= m0 sont calcules ; les colonnes blanchies des chapeaux
    m < m0 viennent de S["AwHead"] (calculees une fois, elles ne dependent pas de R tant que R >= m0 delta ; si R < m0 delta,
    le fragment est recalcule en entier)}.
    mask 1 ou 2 : seul ce fragment est calcule ; les colonnes blanchies de l'autre viennent de S["AwB"] (point courant).
    Renvoie une liste de (r, c, sig, alpha2, mh, ml, AwB) dans l'ordre des items, avec AwB = [Aw fragment 0, Aw fragment 1]
    (want_G : (r, c, sig, alpha2, mh, ml, AwB, G0, G)). r = residu complet (penalite completee a pad)."""
    import refine_geom
    rg = rg or refine_geom
    vtx = int(getattr(ctx.a, "vtx_bc", 0))
    recs, masks, m0s = [], {}, {}
    for n, it in enumerate(items):
        S = it["S"]
        geo = rg.geo_from_params(it["p"], ctx.y_plane)
        masks[n] = it["mask"]
        m0 = list(it.get("m0", (0, 0)))
        for k in range(2):
            if m0[k] > 0 and not (it["R"][k] >= m0[k] * ctx.delta):
                m0[k] = 0                         # R sous la zone preparee : fragment recalcule en entier
        m0s[n] = tuple(m0)
        recs.append({"tag": n, "phase": S["phase"], "v": geo["v"], "u": geo["u"], "L": it["L"], "R": it["R"],
                     "pads": S["rows"], "mask": it["mask"], "m0": m0})
    req, rsp = ctx.tmp + "_req.txt", ctx.tmp + "_rsp.bin"
    t0 = time.time()
    write_request_v2(req, ctx.step, ctx.delta, recs)
    ctx.server.run(req, rsp)
    t1 = time.time()
    out = [None] * len(items)
    for tag, mh, ml, A, mask in read_response_v2(rsp, masks, m0s):
        it = items[tag]
        S = it["S"]
        m0 = m0s[tag]
        Aw, yw = ctx.wh.apply(S["pids"], S["nts"], A, S["y"])
        if S["wcol"] is not None:                 # couronne 1 : contrainte faible (--ring1_k)
            Aw = Aw * S["wcol"][None, :]
            yw = yw * S["wcol"]
        # colonnes calculees de chaque fragment demande (chapeaux m >= m0), puis tete en cache devant
        AwB, pos = [None, None], 0
        for k, Mk in ((0, mh), (1, ml)):
            if mask & (1 << k):
                tail = Aw[pos:pos + Mk - m0[k]]
                pos += Mk - m0[k]
                AwB[k] = np.vstack([S["AwHead"][k][:m0[k]], tail]) if m0[k] > 0 else tail
            else:
                AwB[k] = S["AwB"][k]
        if AwB[0].shape[0] != mh or AwB[1].shape[0] != ml:
            raise RuntimeError("end_fit : colonnes incoherentes (%d, %d) contre (%d, %d)"
                               % (AwB[0].shape[0], AwB[1].shape[0], mh, ml))
        # G0 = Aw Aw^T par blocs si des colonnes de tete sont en cache (--end_gram 1) : le bloc tete x tete ne change pas
        if getattr(ctx.a, "end_gram", 1) and (m0[0] > 0 or m0[1] > 0):
            gram, Awf = gram_blocks(S, AwB, yw, m0, mh, ml), None
        else:
            gram, Awf = None, np.vstack(AwB)
        # zone de fin decroissante (--end_mono, cm avant R), seulement pour un fragment coupe en R
        emono = float(getattr(ctx.a, "end_mono", 0.0))
        elam = float(getattr(ctx.a, "end_lam_fac", 1.0))
        mono, endw = None, None
        if emono > 0.0 and (it["R"][0] > 0.0 or it["R"][1] > 0.0):
            j0 = [(max(int(np.ceil((it["R"][k] - emono) / ctx.delta - 1.0e-9)), 0) if it["R"][k] > 0.0 else None)
                  for k in range(2)]
            mono = tuple(j0)
            # penalite de courbure multipliee par end_lam_fac dans la zone de fin (lignes centrees sur un noeud >= j0)
            if elam != 1.0:
                endw = (elam, j0[0] if j0[0] is not None else mh + 1, j0[1] if j0[1] is not None else ml + 1)
        res = fit_profile.solve_profile_r(Awf, yw, mh, ml, ctx.delta, lam, it["alpha2"], want_G=want_G,
                                          endw=endw, vtx=vtx, mono=mono, gram=gram)
        c, sig, r, al = res[0], res[1], res[2], res[3]
        if it["pad"] is not None:
            nr = len(yw)
            p0, p1 = max(mh - 2, 0), max(ml - 2, 0)
            P0, P1 = it["pad"]
            if p0 > P0 or p1 > P1:
                raise RuntimeError("end_fit : grille plus longue que la longueur de residu prevue")
            r = np.concatenate([r[:nr], r[nr:nr + p0], np.zeros(P0 - p0),
                                r[nr + p0:nr + p0 + p1], np.zeros(P1 - p1), r[nr + p0 + p1:]])
        if want_G:
            out[tag] = (r, c, sig, al, mh, ml, AwB, res[4], res[5])
        else:
            out[tag] = (r, c, sig, al, mh, ml, AwB)
    TIMES["serveur"] += t1 - t0
    TIMES["python"] += time.time() - t1
    TIMES["evaluations"] += len(items)
    TIMES["requetes"] += 1
    return out


def times_line():
    """resume des temps de la phase de fin (serveur : ecriture de la requete + C++ ; python : lecture, blanchiment,
    resolution)"""
    T = TIMES
    return ("[end_fit] phase de fin : %d evaluations en %d requetes ; serveur %.1f s, python %.1f s"
            % (T["evaluations"], T["requetes"], T["serveur"], T["python"]))


def gram_blocks(S, AwB, yw, m0, mh, ml):
    """(G0, rhs, atc) de Aw = [fragment 0 ; fragment 1] (colonnes blanchies, une ligne par chapeau) sans former Aw :
    tete H = chapeaux m < m0 des deux fragments (identiques a chaque evaluation de la phase de fin, Gram H H^T et H yw
    gardes dans S["_gram"]), queue T = les autres. G0 = [[H H^T, H T^T], [T H^T, T T^T]] remis dans l'ordre des chapeaux.
    Meme resultat que Aw Aw^T aux arrondis pres ; environ M / (nombre de chapeaux de queue) fois moins de calcul."""
    nb = mh + ml
    hidx = np.concatenate([np.arange(m0[0]), mh + np.arange(m0[1])]).astype(int)
    tidx = np.concatenate([m0[0] + np.arange(mh - m0[0]), mh + m0[1] + np.arange(ml - m0[1])]).astype(int)
    g = S.get("_gram")
    if g is None or g["m0"] != tuple(m0):
        H = np.vstack([AwB[0][:m0[0]], AwB[1][:m0[1]]])
        g = {"m0": tuple(m0), "H": H, "HH": H @ H.T, "Hy": H @ yw}
        S["_gram"] = g
    H = g["H"]
    T = np.vstack([AwB[0][m0[0]:], AwB[1][m0[1]:]])
    TH = T @ H.T
    G0 = np.empty((nb, nb))
    G0[np.ix_(hidx, hidx)] = g["HH"]
    G0[np.ix_(tidx, hidx)] = TH
    G0[np.ix_(hidx, tidx)] = TH.T
    G0[np.ix_(tidx, tidx)] = T @ T.T
    rhs = np.empty(nb)
    rhs[hidx] = g["Hy"]
    rhs[tidx] = T @ yw

    def atc(cv):
        return H.T @ cv[hidx] + T.T @ cv[tidx]
    return G0, rhs, atc


def start_R(c, delta, fallback):
    """valeur de depart de R, sur le profil ajuste sans coupure (c >= 0, donc zeros exacts) :
      1. on coupe au premier noeud nul apres le maximum : tout ce qui suit est une charge parasite ;
      2. sur ce qui reste, derniere descente sous START_FRAC x maximum : enleve la petite traine avant le zero, que le
         chi2 ne sait pas juger (il est presque plat quand R est trop long).
    fallback si la descente n'est pas mesurable."""
    import refine_geom
    c = np.asarray(c, dtype=float)
    if len(c) == 0 or c.max() <= 0.0:
        return fallback
    n_keep = refine_geom.end_cut(c)[0]
    r0 = refine_geom.end_pos(c[:n_keep + 1], delta, START_FRAC)      # + 1 : le noeud nul, s'il existe
    return r0 if np.isfinite(r0) else fallback


def end_chunk(ctx, chunk, lam, a):
    """phase de fin en marche (a la place de refine_geom.extend_chunk) ; voir l'en-tete du module"""
    delta = ctx.delta
    # 1. profil sans coupure sur la grille de base
    for S in chunk:
        S["dL"] = [0.0, 0.0]
        S["Lb"] = S["Lr"] if S.get("Lr") is not None else S["L"]
        S.pop("_gram", None)                      # Gram des colonnes de tete : recalcule pour cette phase
    # profil de depart sur la grille maximale (Lb + ext_max) : la chute y est visible meme si Lb est trop court
    for S in chunk:
        S["Rhi"] = [S["Lb"][k] + (a.ext_max if a.ext else 0.0) for k in range(2)]
    items = [{"S": S, "p": S["p"], "alpha2": None, "L": list(S["Rhi"]), "R": [-1.0, -1.0], "mask": 3, "pad": None}
             for S in chunk]
    res = evaluate_end(ctx, items, lam)
    for S, rr in zip(chunk, res):
        S["alpha2_f"] = rr[3]
        c, mh, ml = rr[1], rr[4], rr[5]
        S["M0"] = (n_nodes(S["Lb"][0], delta), n_nodes(S["Lb"][1], delta))
        cs = [c[:mh], c[mh:]]
        hi = S["Rhi"]
        S["Rlo"] = [2.0 * delta, 2.0 * delta]
        S["Rhi"] = hi
        S["Rpad"] = (max(n_nodes(hi[0] + delta, delta) - 2, 0), max(n_nodes(hi[1] + delta, delta) - 2, 0))
        R = []
        for k in range(2):
            r0 = start_R(cs[k], delta, S["Lb"][k] - a.lmargin)
            R.append(float(np.clip(r0, S["Rlo"][k], S["Rhi"][k])))
        S["R"] = np.array(R)
        S["R0"] = np.array(R)
        # --end_tail 1 : chapeaux m < m0 calcules une fois (colonnes de cette evaluation sans coupure, identiques bit a
        # bit) ; ensuite seuls les chapeaux de fin sont demandes au serveur
        if getattr(a, "end_tail", 1):
            S["m0"] = tuple(max(0, int(np.floor((R[k] - SCAN_HALF - a.end_maxstep) / delta)) - 1) for k in range(2))
            S["m0"] = tuple(min(S["m0"][k], (mh, ml)[k]) for k in range(2))
            S["AwHead"] = [rr[6][0][:S["m0"][0]].copy(), rr[6][1][:S["m0"][1]].copy()]
        else:
            S["m0"] = (0, 0)
            S["AwHead"] = [None, None]

    def base_items(lst, Rs):
        return [{"S": S, "p": S["p"], "alpha2": S["alpha2_f"], "L": list(R), "R": list(R), "mask": 3,
                 "pad": S["Rpad"], "m0": S["m0"]} for S, R in zip(lst, Rs)]

    def fd_items(lst):
        its, hs = [], []
        for S in lst:
            hk = []
            for k in range(2):
                h = a.end_fd if S["R"][k] + a.end_fd <= S["Rhi"][k] else -a.end_fd
                Rk = S["R"].copy()
                Rk[k] += h
                its.append({"S": S, "p": S["p"], "alpha2": S["alpha2_f"], "L": list(Rk), "R": list(Rk),
                            "mask": 1 << k, "pad": S["Rpad"], "m0": S["m0"]})
                hk.append(h)
            hs.append(hk)
        return its, hs

    def jacobians(lst):
        its, hs = fd_items(lst)
        rr = evaluate_end(ctx, its, lam)
        n = 0
        for S, hk in zip(lst, hs):
            J = np.zeros((len(S["rR"]), 2))
            for k in range(2):
                J[:, k] = (rr[n][0] - S["rR"]) / hk[k]
                n += 1
            S["JR"] = J

    # 2. point de depart evalue, puis balayage de R (un fragment a la fois, l'autre garde via le masque)
    res = evaluate_end(ctx, base_items(chunk, [S["R"] for S in chunk]), lam)
    for S, rr in zip(chunk, res):
        S["rR"], S["AwB"] = rr[0], rr[6]
        S["FR"] = float(rr[0] @ rr[0])
        S["finR"] = rr
        S["muR"], S["doneR"], S["nit_R"] = 1.0e-2, False, 0
    if getattr(a, "end_scan", 0):
        sstep = float(getattr(a, "end_scan_step", SCAN_STEP))
        offs = np.arange(-SCAN_HALF, SCAN_HALF + 1.0e-9, sstep)
        for k in range(2):
            its, owners = [], []
            for S in chunk:
                for o in offs:
                    Rk = S["R"].copy()
                    Rk[k] = float(np.clip(S["R"][k] + o, S["Rlo"][k], S["Rhi"][k]))
                    if abs(Rk[k] - S["R"][k]) < 1.0e-9:
                        continue
                    its.append({"S": S, "p": S["p"], "alpha2": S["alpha2_f"], "L": list(Rk), "R": list(Rk),
                                "mask": 1 << k, "pad": S["Rpad"], "m0": S["m0"]})
                    owners.append((S, Rk))
            if not its:
                continue
            rr_all = evaluate_end(ctx, its, lam)
            for (S, Rk), rr in zip(owners, rr_all):
                Fn = float(rr[0] @ rr[0])
                if Fn < S["FR"]:
                    S["R"], S["rR"], S["FR"], S["AwB"], S["finR"] = Rk, rr[0], Fn, rr[6], rr
        for S in chunk:
            S["Rscan"] = S["R"].copy()
    jacobians(chunk)
    for it in range(a.end_iter):
        act = [S for S in chunk if not S["doneR"]]
        if not act:
            break
        trials = []
        for S in act:
            J, r = S["JR"], S["rR"]
            H = J.T @ J
            g = J.T @ r
            d = np.maximum(np.diag(H).copy(), 1.0e-12 * max(np.diag(H).max(), 1.0e-300))
            try:
                st = -np.linalg.solve(H + S["muR"] * np.diag(d), g)
            except np.linalg.LinAlgError:
                st = np.zeros(2)
            st = np.clip(st, -a.end_maxstep, a.end_maxstep)
            trials.append(np.clip(S["R"] + st, S["Rlo"], S["Rhi"]))
        res = evaluate_end(ctx, base_items(act, trials), lam)
        need_J = []
        for S, Rt, rr in zip(act, trials, res):
            Fn = float(rr[0] @ rr[0])
            S["nit_R"] += 1
            if Fn < S["FR"]:
                rel = (S["FR"] - Fn) / S["FR"]
                moved = float(np.abs(Rt - S["R"]).max())
                S["R"], S["rR"], S["FR"], S["AwB"], S["finR"] = Rt, rr[0], Fn, rr[6], rr
                S["muR"] = max(S["muR"] / 3.0, 1.0e-4)
                if rel < a.tol or moved < 1.0e-4:
                    S["doneR"] = True
                else:
                    need_J.append(S)
            else:
                S["muR"] *= 5.0
                if S["muR"] > 1.0e6:
                    S["doneR"] = True
        if need_J:
            jacobians(need_J)

    # 3. resultats
    for S in chunk:
        rr = S["finR"]
        r, c, sg, mh, ml = rr[0], rr[1], rr[2], rr[4], rr[5]
        S["fin"] = (r, c, sg, mh, ml)
        S["c1"] = (c, mh, ml)
        try:
            cov = np.linalg.inv(S["JR"].T @ S["JR"])
            S["R_sig"] = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        except np.linalg.LinAlgError:
            S["R_sig"] = np.array([np.nan, np.nan])
        S["dL"] = [max(0.0, float(S["R"][k] - S["Lb"][k])) for k in range(2)]
        S["notc"] = [bool(S["R"][k] >= S["Rhi"][k] - 1.0e-6) for k in range(2)]
        S["tailr"], S["tails"] = [np.nan, np.nan], [np.nan, np.nan]
        for key in ("AwB", "JR", "rR", "finR"):
            S.pop(key, None)
    # final_eval peut encore servir (figures) : la tete reste en cache jusqu'a la fin de l'evenement


# ---------------------------------------------------------------------------
# fin equivalente R_eq (sans seuil d'amplitude) : conservation de la charge sur les pas entames
# ---------------------------------------------------------------------------
REQ_ZONE = 1.0      # cm : les pas entames sont cherches dans le dernier centimetre avant le dernier pas charge
REQ_NTR = 2         # nombre de pas entames (les moins charges de la zone)
REQ_NTREND = 3      # pas avant l_a pour la tendance (droite)
REQ_MARGIN = 1      # l_a recule de ce nombre de pas avant les pas les moins charges (formule exacte tant que l_a est
                    # avant la chute ; un pas entame aux 3/4 peut etre plus charge que les pas d'une traine)


def fitted_bins(c, delta, R=None):
    """charge du profil ajuste par pas [j delta, (j+1) delta] (q lineaire entre noeuds), coupee en R si R est donne
    (sinon jusqu'au dernier noeud). Meme unite que c x cm."""
    c = np.asarray(c, dtype=float)
    M = len(c)
    Lend = (M - 1) * delta if R is None else min(R, (M - 1) * delta)
    nb = int(np.ceil(Lend / delta - 1.0e-9))
    out = np.zeros(max(nb, 0))
    for j in range(nb):
        t = min(1.0, (Lend - j * delta) / delta)
        out[j] = delta * (c[j] * (t - 0.5 * t * t) + c[j + 1] * 0.5 * t * t)
    return out


def truth_bins(dE, step, delta):
    """dE des voxels (voxel i sur [i step, (i+1) step]) reparti par recouvrement sur les pas [j delta, (j+1) delta]"""
    dE = np.asarray(dE, dtype=float)
    n = len(dE)
    if n == 0:
        return np.zeros(0)
    nb = int(np.ceil(n * step / delta - 1.0e-9))
    out = np.zeros(nb)
    for i in range(n):
        if dE[i] == 0.0:
            continue
        lo, hi = i * step, (i + 1) * step
        j0, j1 = int(np.floor(lo / delta)), int(np.floor((hi - 1.0e-12) / delta))
        for j in range(j0, min(j1, nb - 1) + 1):
            ov = min(hi, (j + 1) * delta) - max(lo, j * delta)
            if ov > 0.0:
                out[j] += dE[i] * ov / step
    return out


def r_eq(Qb, delta, zone=None, ntr=None, ntrend=None, margin=None):
    """fin equivalente d'un profil donne par pas (charge par pas, pas de largeur delta depuis l = 0) :
      - jl = dernier pas de charge > 0 ; zone = pas qui commencent a moins de `zone` cm avant la fin de jl ;
      - pas entames = les `ntr` pas les moins charges de la zone ; l_a = debut du premier d'entre eux, recule de
        `margin` pas (marge : tout ce qui suit l_a entre dans Q_fin, la formule reste juste si l_a est avant la chute) ;
      - Q_fin = charge au-dela de l_a ; tendance = droite ajustee a la densite (charge / delta) des `ntrend` pas avant l_a ;
      - R_eq tel que l'integrale de la tendance de l_a a R_eq vaille Q_fin.
    Aucun seuil d'amplitude ; independant de l'echelle (gain, W). Renvoie (R_eq, l_a) ; nan si non calculable."""
    zone = REQ_ZONE if zone is None else zone
    ntr = REQ_NTR if ntr is None else ntr
    ntrend = REQ_NTREND if ntrend is None else ntrend
    margin = REQ_MARGIN if margin is None else margin
    Qb = np.asarray(Qb, dtype=float)
    pos = np.nonzero(Qb > 0.0)[0]
    if len(pos) == 0:
        return np.nan, np.nan
    jl = int(pos[-1])
    z0 = max(0, int(np.ceil(((jl + 1) * delta - zone) / delta - 1.0e-9)))
    zi = np.arange(z0, jl + 1)
    if len(zi) == 0:
        return np.nan, np.nan
    low = zi[np.argsort(Qb[zi], kind="stable")[:ntr]]
    ja = max(int(low.min()) - margin, 0)
    tr = np.arange(max(0, ja - ntrend), ja)
    if len(tr) == 0:
        return np.nan, np.nan
    la = ja * delta
    Qfin = float(Qb[ja:jl + 1].sum())
    qd = Qb[tr] / delta
    xc = (tr + 0.5) * delta
    if len(tr) >= 2:
        b, a0 = np.polyfit(xc, qd, 1)
    else:
        b, a0 = 0.0, float(qd[0])
    # integrale de (a0 + b l) de la a R = Qfin  :  (b/2) R^2 + a0 R - [(b/2) la^2 + a0 la + Qfin] = 0
    qa = a0 + b * la
    if qa <= 0.0:
        return np.nan, la
    if abs(b) < 1.0e-12 * abs(a0):
        return la + Qfin / qa, la
    A, B, C = 0.5 * b, a0, -(0.5 * b * la * la + a0 * la + Qfin)
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        return -a0 / b, la            # la tendance s'annule avant d'avoir epuise Q_fin : fin = zero de la droite
    rts = [(-B - np.sqrt(disc)) / (2.0 * A), (-B + np.sqrt(disc)) / (2.0 * A)]
    rts = [x for x in rts if x >= la - 1.0e-12]
    return (min(rts) if rts else np.nan), la


# ---------------------------------------------------------------------------
# e10 sur le profil ajuste (marche comprise) et fin combinee
# ---------------------------------------------------------------------------
E10_FRAC = 0.10     # e10 : derniere descente sous 10 % du maximum du profil (meme definition que end_pos)
E10_SIG = 0.045     # cm : dispersion de e10 (statistique es_300 : 68 % de |e10 - mediane| contre L_vrai = 0.048)


def end_pos_step(c, delta, R=None, frac=E10_FRAC):
    """position (cm) de la derniere descente sous frac x max du profil ajuste : q lineaire entre les noeuds et, si R
    est donne, coupe en R (valeur q(R-), puis chute verticale a 0). Sans R : identique a refine_geom.end_pos
    (nan si le profil ne redescend pas sous le seuil dans la grille)."""
    c = np.asarray(c, dtype=float)
    M = len(c)
    if M == 0:
        return np.nan
    if R is None or M < 2:
        xs, qs = list(delta * np.arange(M)), list(c)
    else:
        tR = min(max((R - (M - 2) * delta) / delta, 0.0), 1.0)
        qR = c[M - 2] + (c[M - 1] - c[M - 2]) * tR
        xs = list(delta * np.arange(M - 1)) + [R, R]
        qs = list(c[:M - 1]) + [qR, 0.0]
    xs, qs = np.array(xs), np.array(qs)
    top = float(qs.max())
    if top <= 0.0:
        return np.nan
    thr = frac * top
    idx = np.nonzero(qs >= thr)[0]
    j = int(idx[-1])
    if j >= len(qs) - 1:
        return np.nan
    q0, q1 = qs[j], qs[j + 1]
    if q0 == q1:
        return float(xs[j])
    return float(xs[j] + (q0 - thr) / (q0 - q1) * (xs[j + 1] - xs[j]))


def end_combined(R, R_sig, e10, e10_sig=E10_SIG):
    """fin combinee : moyenne de R (poids 1 / sigma_R^2) et de e10 (poids 1 / e10_sig^2) ; e10 seul si R ou sigma_R
    n'est pas fini. Renvoie (fin, ecart-type)."""
    if not np.isfinite(e10):
        return (R, R_sig) if np.isfinite(R) else (np.nan, np.nan)
    if not (np.isfinite(R) and np.isfinite(R_sig)):
        return e10, e10_sig
    wr = 1.0 / max(R_sig, 1.0e-3) ** 2
    we = 1.0 / e10_sig ** 2
    return (wr * R + we * e10) / (wr + we), 1.0 / np.sqrt(wr + we)


def final_eval(ctx, S, lam, want_G=False):
    """profil final au R ajuste (pour les figures et la matrice de covariance)"""
    R = list(S["R"])
    return evaluate_end(ctx, [{"S": S, "p": S["p"], "alpha2": S["alpha2_f"], "L": R, "R": R, "mask": 3,
                               "pad": None, "m0": S.get("m0", (0, 0))}], lam, want_G=want_G)[0]
