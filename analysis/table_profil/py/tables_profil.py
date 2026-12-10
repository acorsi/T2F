#!/usr/bin/env python3
# tables_profil.py : lecture des tables de generation et generateur de reference d'un profil (un noyau)
#
# Le generateur est decoupe en trois fonctions :
#   refus(e)              : None si le noyau est dans le domaine, sinon (code, motif)
#   tirage(e, rng)        : SEULE partie aleatoire ; renvoie les choix explicites (dictionnaire) ou un code de refus
#   assemblage(e, choix)  : partie deterministe ; renvoie le profil (q par noeud, noeud 0 au vertex) et ses flags
# e = Entree(Z, A, KE, u) : Z, A (apres emission des neutrons), KE (MeV), u (direction, repere du detecteur).
# generer(e, rng) enchaine les trois et retire un nouveau tirage (au plus "essais" fois) si un choix aleatoire
# echoue. Toutes les regles reproduisent etude_residu (etape 5, cible_complete = 1, methode figee) : les numeros
# entre crochets [..] renvoient aux paragraphes du README.
import gzip
import json
import math
import os

import numpy as np

# codes de refus : (code, motif, aleatoire)  -- aleatoire = un nouveau tirage peut reussir
REFUS = {
    1: ("Z hors domaine (pas de profil moyen)", False),
    2: ("theta > theta_cible_max", False),
    3: ("inclinaison hors des tranches", False),
    4: ("ancrage impossible (KE/A < eps_ref)", False),
    5: ("KE/A au-dela de la zone prolongee du profil moyen", False),
    6: ("fin non tiree", True),
    7: ("profil moyen non defini sur un noeud", True),
    8: ("pas assez de donneurs", True),
    9: ("pas de donneur convenable pour un segment", True),
    10: ("pas de cellule de covariance", True),
    11: ("decalage impossible", True),
    12: ("segment hors de la cellule", True),
    13: ("Cholesky (raccord)", True),
    14: ("case sans normalisation", True),
    15: ("profil trop court apres troncature", True),
}
# flags du profil genere (bits)
F_REPLI_CELLULE = 1      # cellule de covariance plus courte que la cible
F_REPLI_CORPS = 2        # segment intermediaire pris dans le corps d'un donneur
F_VERTEX_PROLONGE = 4    # KE/A au-dela de la zone ou le profil moyen est mesure (profil moyen prolonge)
F_Z_EXTRAPOLE = 8        # Z hors de l'ensemble etiquete : ingredients extrapoles


class Entree(object):
    def __init__(self, Z, A, KE, u):
        self.Z, self.A, self.KE = int(Z), int(A), float(KE)
        self.u = np.asarray(u, dtype=float)


def _ouvrir(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


class Tables(object):
    """tables de generation (dossier ecrit par etude_residu, etape 11)"""

    def __init__(self, dossier):
        self.dossier = dossier
        self._parametres(os.path.join(dossier, "parametres.txt"))
        self._profils(os.path.join(dossier, "profils_moyens.txt"))
        self._norm(os.path.join(dossier, "norm_vertex.txt"))
        self._cellules(os.path.join(dossier, "cellules.txt"))
        self._fin(os.path.join(dossier, "fin_groupes.txt"))
        pd = os.path.join(dossier, "donneurs.txt.gz")
        self._donneurs(pd if os.path.exists(pd) else os.path.join(dossier, "donneurs.txt"))
        self._cache_fin = {}

    # ------------------------------------------------------------------ lecture
    def _parametres(self, path):
        p = {}
        with open(path) as f:
            for l in f:
                s = l.split("#", 1)[0].strip()
                if "=" in s:
                    k, v = s.split("=", 1)
                    p[k.strip()] = v.strip()
        self.p = p
        lst = lambda k: [float(x) for x in p[k].split(",") if x.strip()]
        self.W = float(p["W_eV"])
        self.eps_ref = float(p["eps_ref"])
        self.Q_ref = float(p["Q_ref"])
        self.delta = float(p["delta_cm"])
        self.pitch = float(p["pad_pitch_cm"])
        self.incl_max = float(p["incl_max"])
        self.theta_max = float(p["theta_cible_max"])
        self.ei = lst("incl_bornes")
        self.NI = len(self.ei) - 1
        self.V = int(p["extrap_m0"])
        self.seg_min, self.seg_max = int(p["seg_min"]), int(p["seg_max"])
        self.W_rac = int(p["raccord_fen"])
        self.reg = float(p["raccord_reg"])
        self.raccord_min = int(p["raccord_min"])
        self.don_voisins = int(p["don_voisins"])
        self.moy_voisins = int(p["moy_voisins"])
        self.don_n_ecart = int(p["don_n_ecart"])
        self.don_n_sens = int(p["don_n_sens"])
        self.don_min = int(p["don_min"])
        self.don_k_max = int(p["don_k_max"])
        self.fin_rapport = int(p["fin_rapport"])
        self.fin_phase = float(p["fin_phase"])
        self.fin_k_min = int(p["fin_k_min"])
        self.don_dz = [int(x) for x in lst("don_dz_liste")]
        self.pas = 10.0 * self.delta          # pas de grille le long de la trace (mm)

    def _profils(self, path):
        self.M = {}
        F, C = {}, {}
        with open(path) as f:
            for l in f:
                t = l.split()
                if not t or t[0].startswith("#"):
                    continue
                if t[0] == "Z":
                    z = int(t[1])
                    self.M[z] = dict(statut=int(t[2]), A_moy=float(t[3]), xfin=float(t[4]), e_def=float(t[5]),
                                     e_max=float(t[6]), xf0=float(t[7]), dxf=float(t[8]), GF=int(t[9]),
                                     xg0=float(t[10]), dx=float(t[11]), G=int(t[12]))
                    F[z], C[z] = [], []
                elif t[0] == "F":
                    F[int(t[1])].append(float(t[4]))
                elif t[0] == "C":
                    C[int(t[1])].append([float(x) for x in t[4:8]])
        for z, m in self.M.items():
            m["muf"] = np.array(F[z])
            c = np.array(C[z])
            m["mres"], m["sres"], m["mb"], m["sb"] = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
            m["xf"] = m["xf0"] + np.arange(m["GF"]) * m["dxf"]
            # integrale cumulee du profil moyen depuis le debut de la grille fine (ancrage total) [2]
            mu = m["muf"]
            Cum = np.zeros(m["GF"])
            gl = 0
            for g in range(1, m["GF"]):
                if not (np.isfinite(mu[g]) and np.isfinite(mu[g - 1])):
                    break
                Cum[g] = Cum[g - 1] + 0.5 * (mu[g] + mu[g - 1]) * m["dxf"]
                gl = g
            m["C"], m["g_last"] = Cum, gl
            m["x_ref"] = self._x_integrale(m, self.Q_ref)

    @staticmethod
    def _x_integrale(m, T):
        Cum, gl, xf, dxf = m["C"], m["g_last"], m["xf"], m["dxf"]
        if T <= Cum[0]:
            return xf[0]
        g = int(np.searchsorted(Cum[1:gl + 1], T, side="left")) + 1
        if g <= gl:
            d = Cum[g] - Cum[g - 1]
            return xf[g - 1] + ((T - Cum[g - 1]) / d if d > 0 else 0.0) * dxf
        mu = m["muf"][gl]
        return xf[gl] + ((T - Cum[gl]) / mu if mu > 0 else 0.0)

    def _norm(self, path):
        self.g = np.ones((self.NI, self.V))
        self.h = np.zeros((self.NI, self.V))
        a = np.atleast_2d(np.loadtxt(path, comments="#"))
        for t, m, g, h in a:
            self.g[int(t), int(m)], self.h[int(t), int(m)] = g, h

    def _cellules(self, path):
        self.celN, self.celM, self.celC = {}, {}, {}
        rows = {}
        with open(path) as f:
            for l in f:
                t = l.split()
                if not t or t[0].startswith("#"):
                    continue
                k = (int(t[1]), int(t[2]))
                if t[0] == "N":
                    self.celN[k] = int(t[3])
                elif t[0] == "M":
                    self.celM[k] = np.array(t[3:], dtype=float)
                elif t[0] == "C":
                    rows.setdefault(k, {})[int(t[3])] = np.array(t[4:], dtype=float)
        for k, r in rows.items():
            self.celC[k] = np.vstack([r[i] for i in range(k[1])])

    def _fin(self, path):
        self.fin = {}
        a = np.atleast_2d(np.loadtxt(path, comments="#"))
        for r in a:
            self.fin[int(r[0])] = dict(dz=int(r[1]), med=r[2], b=r[3:7])

    def _donneurs(self, path):
        meta, ep = [], []
        with _ouvrir(path) as f:
            for l in f:
                if l.startswith("#"):
                    continue
                t = l.split()
                if not t:
                    continue
                meta.append([float(x) for x in t[:15]])
                ep.append(np.array(t[15:], dtype=float))
        a = np.array(meta)
        self.d_ev = a[:, 1].astype(np.int64)
        self.d_Z = a[:, 2].astype(int)
        self.d_A = a[:, 3].astype(int)
        self.d_incl = a[:, 4]
        self.d_keA = a[:, 5]
        self.d_n = a[:, 6].astype(int)
        self.d_ral = a[:, 7].astype(int)
        self.d_tr = a[:, 8].astype(int)
        self.d_dend = a[:, 9]
        self.d_comp = a[:, 10].astype(int)
        self.d_epok = a[:, 11].astype(int)
        self.d_lr = a[:, 12:15]                 # lr_1, lr_2, lr_3
        self.d_ep = ep
        # classes de donneurs (complets) par (tranche, Z, rallonge), triees par id [6]
        self.classes = {}
        for i in np.nonzero(self.d_comp == 1)[0]:
            self.classes.setdefault((self.d_tr[i], self.d_Z[i], self.d_ral[i]), []).append(i)
        for k in self.classes:
            self.classes[k] = np.array(self.classes[k], dtype=np.int64)

    # ------------------------------------------------------------------ outils
    def angles(self, u):
        """inclinaison (deg), psi (deg), |u_y| / |u| (comme etude_angles et la coupure theta de la selection)"""
        uxy = math.hypot(u[0], u[1])
        nu = math.sqrt(uxy * uxy + u[2] * u[2])
        incl = math.degrees(math.atan2(abs(u[2]), uxy))
        psi = math.degrees(math.atan2(abs(u[0]), abs(u[1])))
        return incl, psi, (abs(u[1]) / nu if nu > 0 else 0.0)

    def tranche(self, incl):
        ei = self.ei
        if incl < ei[0] or incl > ei[-1]:
            return -1
        ii = 0
        while ii < self.NI - 1 and incl >= ei[ii + 1]:
            ii += 1
        return ii

    def mu_et_case(self, m, x):
        """profil moyen en x (interpolation lineaire sur la grille fine) et case la plus proche ; None si non defini"""
        tf = (x - m["xf0"]) / m["dxf"]
        g0 = int(math.floor(tf))
        if g0 < 0 or g0 + 1 >= m["GF"]:
            return None
        a, bb = m["muf"][g0], m["muf"][g0 + 1]
        if not (np.isfinite(a) and np.isfinite(bb)):
            return None
        gb = int(math.floor((x - m["xg0"]) / m["dx"] + 0.5))
        if gb < 0 or gb >= m["G"] or not (np.isfinite(m["mres"][gb]) and np.isfinite(m["sres"][gb])):
            return None
        return a + (tf - g0) * (bb - a), gb

    def _groupe_fin(self, Z):
        """donneurs du groupe de fin du Z : ids, region en KE/A, tranche"""
        if Z in self._cache_fin:
            return self._cache_fin[Z]
        gr = self.fin[Z]
        ids = np.nonzero((self.d_Z >= Z - gr["dz"]) & (self.d_Z <= Z + gr["dz"]))[0]
        b = gr["b"]
        reg = np.zeros(ids.size, dtype=int)
        for r in range(1, 3):                    # region : nombre de bornes b1, b2 depassees
            reg += (self.d_keA[ids] >= b[r]).astype(int)
        self._cache_fin[Z] = (ids, reg, self.d_tr[ids])
        return self._cache_fin[Z]

    @staticmethod
    def decoupe(n, smin, smax, rng):
        """segments depuis la fin [5] : debuts deb[k], segment k = [deb[k], deb[k-1]) (deb[-1] = n), deb[-1] = 0"""
        deb, r = [], n
        while r > 0:
            if r <= smax:
                L = r
            elif r < smax + smin:
                L = int(rng.integers(smin, r - smin + 1))
            else:
                L = int(rng.integers(smin, smax + 1))
            r -= L
            deb.append(r)
        return deb

    def _convient(self, n, nd, deb, k):
        """donneurs (tableau nd) qui conviennent au segment k [6]"""
        K, V, W = len(deb), self.V, self.W_rac
        D = n - nd
        if K == 1:
            return D == 0
        s0 = deb[k]
        s1 = n if k == 0 else deb[k - 1]
        if k == K - 1 and s0 == 0:
            pe = min(n, s1 + W)
            return (pe <= nd) & ((D == 0) | (nd - s1 >= 11))
        return (D == 0) | (s0 - D >= V)

    def _convient_corps(self, n, nd, deb, k):
        K, V, W = len(deb), self.V, self.W_rac
        if K == 1 or k == 0 or (k == K - 1 and deb[k] == 0):
            return np.zeros(np.shape(nd), dtype=bool)
        s0, s1 = deb[k], deb[k - 1]
        pe = min(n, s1 + W)
        return (nd - 6) - pe >= V - s0

    # ------------------------------------------------------------------ generateur
    def refus(self, e):
        """None si le noyau est dans le domaine ; sinon (code, motif) [1]"""
        if e.Z not in self.M:
            return 1
        incl, psi, cy = self.angles(e.u)
        if self.theta_max < 90.0 and cy < math.cos(math.radians(self.theta_max)):
            return 2
        if incl > self.incl_max or self.tranche(incl) < 0:
            return 3
        if e.KE / e.A < self.eps_ref:
            return 4
        m = self.M[e.Z]
        Q = e.KE * 1.0e6 / self.W
        if Q / e.A > m["C"][m["g_last"]]:
            return 5
        return None

    def tirage(self, e, rng):
        """choix aleatoires (dictionnaire) ou code de refus (int) [3] a [6]"""
        m = self.M[e.Z]
        incl, psi, cy = self.angles(e.u)
        ii = self.tranche(incl)
        keA = e.KE / e.A
        Q = e.KE * 1.0e6 / self.W
        # [2] ancrage total : vertex la ou l'integrale du profil moyen vaut Q / A, origine a Q_ref
        x0 = self._x_integrale(m, Q / e.A) - m["x_ref"]
        # [3] tirage de la fin : donneur de fin de meme region en KE/A et meme tranche, phase de grille voisine
        if e.Z not in self.fin:
            return 6
        gr = self.fin[e.Z]
        ids, reg, tr = self._groupe_fin(e.Z)
        ir = 0
        while ir < 2 and keA >= gr["b"][ir + 1]:
            ir += 1
        don = ids[(reg == ir) & (tr == ii)]
        if don.size == 0:
            return 6
        Lt = 10.0 * e.A * (x0 - gr["med"])
        phi = Lt / self.pas - math.floor(Lt / self.pas)
        fd = self.d_dend[don] / self.pas
        fd = fd - np.floor(fd)
        dph = np.abs(fd - phi)
        dph = np.where(dph < 0.5, dph, 1.0 - dph)
        w = self.fin_phase
        while True:
            cand = don[dph <= w]
            if cand.size >= self.fin_k_min or w >= 0.5:
                break
            w *= 2.0
        if cand.size == 0:
            cand = don
        d_fin = int(cand[int(rng.integers(0, cand.size))])
        n = int(math.floor((Lt - self.d_dend[d_fin]) / self.pas + 0.5))
        dt = Lt - n * self.pas
        if n < 2:
            return 6
        ral = int(self.d_ral[d_fin])
        # [4] grille de la cible : le profil moyen doit etre defini sur tous les noeuds
        for k in range(n):
            if self.mu_et_case(m, x0 - k * self.delta / e.A) is None:
                return 7
        # [6] donneurs de residu : fenetre en Z elargie (don_dz_liste), toutes tailles, meme tranche et rallonge
        cand = np.zeros(0, dtype=np.int64)
        lu = len(self.don_dz)
        for l, dz in enumerate(self.don_dz):
            parts = [self.classes[(ii, z, ral)] for z in range(e.Z - dz, e.Z + dz + 1) if (ii, z, ral) in self.classes]
            cand = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
            nd = self.d_n[cand]
            if self.don_n_sens < 0:                  # plus courts seulement
                cand = cand[n - nd >= self.don_n_ecart]
            elif self.don_n_sens > 0:                # plus longs seulement
                cand = cand[nd - n >= self.don_n_ecart]
            else:
                cand = cand[np.abs(nd - n) >= self.don_n_ecart]
            lu = l
            if cand.size >= self.don_min:
                break
        if cand.size < self.don_k_max:
            lu = len(self.don_dz)
        cand = cand[self.d_epok[cand] == 1]
        if lu == len(self.don_dz) or cand.size < self.don_k_max:
            return 8
        # classe triee par ecart de position de fin |dend - dt|, puis par id
        o = np.lexsort((cand, np.abs(self.d_dend[cand] - dt)))
        pr = cand[o]
        vmoy = pr[:min(pr.size, self.moy_voisins)]
        # [5] segments, puis un donneur par segment parmi les don_voisins plus proches qui conviennent
        deb = self.decoupe(n, self.seg_min, self.seg_max, rng)
        K = len(deb)
        dk, repli = [], 0
        ndp = self.d_n[pr]
        for k in range(K):
            libre = ~np.isin(pr, dk)
            el = pr[libre & self._convient(n, ndp, deb, k)][:self.don_voisins]
            if el.size == 0:
                el = pr[libre & self._convient_corps(n, ndp, deb, k)][:self.don_voisins]
                if el.size:
                    repli |= F_REPLI_CORPS
            if el.size == 0:
                return 9
            dk.append(int(el[int(rng.integers(0, el.size))]))
        # [7] cellule de covariance (tranche, nd) : la plus proche de n, plus longue ou egale ; sinon plus courte
        sg = -1 if self.don_n_sens < 0 else 1
        nd = -1
        for dd in range(self.don_n_ecart, self.don_n_ecart + 21):
            nn = n + sg * dd
            if 2 <= nn < 1000 and self.celN.get((ii, nn), 0) >= self.raccord_min:
                nd = nn
                break
        if nd < 0 and sg > 0:
            for dd in range(1, 21):
                nn = n - dd
                if nn < 2:
                    break
                if self.celN.get((ii, nn), 0) >= self.raccord_min:
                    nd = nn
                    repli |= F_REPLI_CELLULE
                    break
        if nd < 0 or (ii, nd) not in self.celC:
            return 10
        # [8] decalage de chaque segment chez son donneur
        ndk = [int(self.d_n[d]) for d in dk]
        off = []
        for k in range(K):
            s0 = deb[k]
            s1 = n if k == 0 else deb[k - 1]
            pe = min(n, s1 + self.W_rac)
            Dk = n - ndk[k]
            if k == 0:
                o = -Dk
            elif k == K - 1 and s0 == 0:
                o = 0
            elif Dk == 0 or s0 - Dk >= self.V:
                o = -Dk
            else:
                ndc = min(nd, ndk[k])
                omin, omax = self.V - s0, (ndc - 6) - pe
                if omax < omin:
                    return 11
                o = int(rng.integers(omin, omax + 1))
            if s0 + o < 0 or pe + o > ndk[k]:
                return 11
            off.append(o)
        # [10] voisins valides pour le rapport de fin (hors donneurs tires), par rang depuis la fin
        nl = []
        for kf in range(1, self.fin_rapport + 1):
            c = 0
            for v in vmoy:
                if int(v) in dk:
                    continue
                if self.d_n[v] - kf >= 1 and np.isfinite(self.d_lr[v, kf - 1]):
                    c += 1
            nl.append(c)
        return dict(tranche=ii, x0=x0, n=n, dend=dt, rallonge=ral, donneur_fin=d_fin, cellule_n=nd, deb=deb,
                    donneurs=dk, decalages=off, voisins_rapport=nl, repli=repli)

    def assemblage(self, e, c):
        """profil deterministe a partir des choix c ; renvoie (q, flags) ou un code de refus [4], [7] a [11]"""
        m = self.M[e.Z]
        ii, n, nd, deb, dk, off = c["tranche"], c["n"], c["cellule_n"], c["deb"], c["donneurs"], c["decalages"]
        K, V, W = len(deb), self.V, self.W_rac
        Q = e.KE * 1.0e6 / self.W
        # [4] grille, profil moyen et cases
        mun = np.zeros(n)
        b = np.zeros(n, dtype=int)
        for k in range(n):
            r = self.mu_et_case(m, c["x0"] - k * self.delta / e.A)
            if r is None:
                return 7
            mun[k], b[k] = r
        # [8] residu normalise, segment par segment depuis la fin, raccord par la covariance de cellule
        Cd = self.celC[(ii, nd)]
        delta = n - nd                            # covariance de la cible : sous-matrice de la cellule
        ndk = [int(self.d_n[d]) for d in dk]
        cen = [self.d_ep[d] for d in dk]
        eg = np.zeros(n)
        eg[deb[0]:n] = cen[0][deb[0] + off[0]:n + off[0]]
        for k in range(1, K):
            s0, s1 = deb[k], deb[k - 1]
            nS, pe = s1 - s0, min(n, s1 + W)
            nP = pe - s1
            Dk = n - ndk[k]
            segv = (k == K - 1 and s0 == 0)
            dc = delta if delta > 0 else 0
            if dc > 0 and (pe > nd if segv else s0 - dc < 0):
                return 12
            lo = []
            for jj in range(pe, n):
                jd = jj - Dk
                if dc > 0 and jj - dc < (pe if segv else 0):
                    continue
                if V <= jd < ndk[k] and jd >= pe + off[k]:
                    lo.append(jj)
            idx = np.array(list(range(s0, s0 + nS + nP)) + lo, dtype=int)
            sp = pe if segv else 0
            r = np.where(idx < sp, idx, idx - delta)
            if r.min() < 0 or r.max() >= nd:
                return 12
            Cs = Cd[np.ix_(r, r)]
            Cpp, Cps = Cs[nS:, nS:], Cs[nS:, :nS]
            dmoy = float(np.mean(np.diag(Cpp)))
            B = None
            reg = self.reg
            for essai in range(3):
                Areg = Cpp + reg * dmoy * np.eye(Cpp.shape[0])
                try:
                    L = np.linalg.cholesky(Areg)
                    B = np.linalg.solve(L.T, np.linalg.solve(L, Cps)).T     # (nS, nP + nL)
                    break
                except np.linalg.LinAlgError:
                    reg *= 10.0
            if B is None:
                return 13
            ed, o = cen[k], off[k]
            dp = np.concatenate([eg[s1:s1 + nP] - ed[s1 + o:s1 + nP + o],
                                 eg[lo] - ed[np.array(lo, dtype=int) - Dk] if lo else np.zeros(0)])
            eg[s0:s1] = ed[s0 + o:s1 + o] + B.dot(dp)
        # [9] profil : q = mu + mb + sb z ; noeuds du vertex z = h + g z' ; valeurs negatives mises a 0
        mb, sb = m["mb"][b], m["sb"][b]
        if not (np.all(np.isfinite(mb)) and np.all(np.isfinite(sb))):
            return 14
        z = eg.copy()
        nv = min(V, n)
        z[:nv] = self.h[ii, :nv] + self.g[ii, :nv] * eg[:nv]
        q = np.maximum(mun + mb + sb * z, 0.0)
        # [10] derniers noeuds par le rapport du donneur du segment de fin
        for mm in range(n - self.fin_rapport, n):
            if mm < 1:
                continue
            kf = n - mm
            if c["voisins_rapport"][kf - 1] == 0:
                continue
            d0 = dk[0]
            if self.d_n[d0] - kf >= 1 and np.isfinite(self.d_lr[d0, kf - 1]):
                q[mm] = math.exp(self.d_lr[d0, kf - 1]) * q[mm - 1]
        # [11] troncature comme la reco, puis normalisation a la charge Q
        imax = int(np.argmax(q))
        nc = n
        for mm in range(imax + 1, n):
            if q[mm] <= 0.0:
                nc = mm
                break
        q = q[:nc]
        if nc < 2:
            return 15
        Qg = 0.5 * self.delta * q[0] + self.delta * q[1:].sum()
        if Qg > 0:
            q = q * (Q / Qg)
        flags = c["repli"]
        if e.KE / e.A > m["e_def"]:
            flags |= F_VERTEX_PROLONGE
        if m["statut"] == 1:
            flags |= F_Z_EXTRAPOLE
        return q, flags

    def generer(self, e, rng, essais=5):
        """(q, flags, choix, essais utilises) ou (None, code, None, essais) [12]"""
        r = self.refus(e)
        if r is not None:
            return None, r, None, 0
        code = None
        for k in range(1, essais + 1):
            c = self.tirage(e, rng)
            if isinstance(c, int):
                code = c
                continue
            a = self.assemblage(e, c)
            if isinstance(a, int):
                code = a
                continue
            return a[0], a[1], c, k
        return None, code, None, essais


def choix_json(c):
    """choix en types simples (cas de reference)"""
    return dict((k, (v.tolist() if isinstance(v, np.ndarray) else
                     ([int(x) for x in v] if isinstance(v, list) else
                      (float(v) if isinstance(v, (float, np.floating)) else int(v)))))
                for k, v in c.items())


def lire_entrees(path):
    """fichier d'entrees : une ligne par noyau, Z A KE(MeV) ux uy uz ; renvoie une liste d'Entree"""
    out = []
    with open(path) as f:
        for l in f:
            s = l.split("#", 1)[0].split()
            if len(s) >= 6:
                out.append(Entree(int(float(s[0])), int(float(s[1])), float(s[2]), [float(x) for x in s[3:6]]))
    return out
