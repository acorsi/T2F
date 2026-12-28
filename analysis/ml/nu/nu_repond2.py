"""
nu_repond2.py : si la nature differe de GEF, que mesure-t-on ?   (remplace nu_repond.py)
On fabrique une "nature" en gardant les evenements reconstruits avec une probabilite qui depend de leur vrai nu, puis on compare
a la verite quatre mesures de nu moyen :
  formule    : cinematique, sans GEF
  form.corr  : formule corrigee du biais de rangement (recul des neutrons), calcule sur le GEF pondere
  reseau     : reseau nu entraine sur GEF bruite
  pondere    : le meme, entraine sur GEF pondere
Difference avec nu_repond.py : on ne demande plus que le vrai nu moyen de GEF egale la formule mesuree (la formule a un biais de
rangement), mais que la FORMULE appliquee a GEF bruite redonne la formule mesuree (en moyenne, et selon la masse et l'energie totale) : le biais
est alors le meme des deux cotes. Pour cela, le A de GEF subit le meme traitement que le A mesure : bruit, puis moyenne de A sachant les mesures.
Le vrai nu ne sert qu'a fabriquer la nature et au score. Une partie des evenements de la nature sert d'etiquetes (un seul A connu
par evenement) pour re-etalonner A : en vrai, le reseau Z et A aurait ete entraine sur ces etiquetes.
Lecture seule. Lancement : python nu_repond2.py   (apres za_phd.py)
"""
import h5py
import numpy as np
import torch
import torch.nn as nn

T2F = "../../../simulation_output/T2F_gef_G4_native_yang_molecular_f1.25_P300_T20_s0.48.h5"
PRED = "za_phd_predictions.h5"
N_NU, N_STEPS, BATCH = 10, 6000, 4096
PENTE = 0.25                      # force du changement : probabilite de garder ~ exp(PENTE * ...)
PAS_A, PAS_E = 3.0, 6.0           # cases de la ponderation : masse mesuree (u), energie totale mesuree (MeV)
rng = np.random.default_rng(5)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# ── Lecture : fragment 1 = plus grande KE, partout ───────────────────────────
def lit(f, cle):
    return np.c_[f["L/" + cle][:], f["H/" + cle][:]].astype(float)

with h5py.File(T2F, "r") as f:
    At, Zt, Kt, nut = lit(f, "A"), lit(f, "Z"), lit(f, "KE"), lit(f, "nu")
with h5py.File(PRED, "r") as g:
    if "pZ" not in g:
        raise SystemExit(PRED + " vient d'un ancien za_phd.py : relancer za_phd.py")
    eid = g["event_id"][:].astype(int)
    Ap, Kp, Av, Zv, Kv = [g[k][:].astype(float) for k in ("A", "KE", "A_vrai", "Z_vrai", "KE_vrai")]
    pZ = g["pZ"][:]
c = np.where((np.abs(Kt[eid, 0] - Kv[:, 0]) < 1e-3) & (At[eid, 0] == Av[:, 0]), 0, 1)
ordre = np.c_[c, 1 - c]
if (np.take_along_axis(At[eid], ordre, 1) != Av).any():
    raise SystemExit("event_id et fichier T2F ne correspondent pas")
nuv = np.take_along_axis(nut[eid], ordre, 1)
gef = rng.permutation(np.setdiff1d(np.arange(len(At)), eid))[:400000]     # 400 000 suffisent, et le calcul reste court

def formule(A, K):
    v = np.sqrt(K / A)
    return 252 * v[:, ::-1] / v.sum(axis=1)[:, None] - A

def reseau(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, n_out)).to(DEVICE)

def ajuste(m, X, perte, n_steps):
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    for _ in range(n_steps):
        i = torch.randint(0, len(X), (BATCH,), device=DEVICE)
        l = perte(m(X[i]), i)
        opt.zero_grad(); l.backward(); opt.step(); sch.step()

def tenseur(x, t=torch.float32):
    return torch.tensor(x, dtype=t, device=DEVICE)

def entrees(A, K, v):
    return np.concatenate([(A - [107, 141]) / 7, (K - [103, 79]) / [6, 9], v], axis=1).astype(np.float32)

def etalonne(i_lab):
    """A moyen sachant (A predits, KE, vecteur Z), appris sur les etiquetes de la nature, un seul A connu par evenement"""
    torch.manual_seed(1)
    k = rng.integers(0, 2, len(i_lab))
    X = tenseur(entrees(Ap[i_lab], Kp[i_lab], pZ[i_lab]))
    y = tenseur((Av - Ap)[i_lab, k])
    kt = tenseur(k, torch.long)[:, None]
    m = reseau(X.shape[1], 2)
    ajuste(m, X, lambda p, i: ((p.gather(1, kt[i])[:, 0] - y[i]) ** 2).mean(), 1500)
    with torch.no_grad():
        return Ap + np.concatenate([m(tenseur(entrees(Ap[j:j + 50000], Kp[j:j + 50000], pZ[j:j + 50000]))).cpu().numpy()
                                    for j in range(0, len(Ap), 50000)])

def donneurs(cle_d, cle_g):
    tri = np.argsort(cle_d, kind="stable")
    a, b = np.searchsorted(cle_d[tri], cle_g, "left"), np.searchsorted(cle_d[tri], cle_g, "right")
    return np.where(b > a, tri[np.minimum(a + (rng.random(len(cle_g)) * (b - a)).astype(int), len(tri) - 1)], -1)

def base(A, K, v):
    """polynome de degre 3 en (A1, A2, KE1, KE2, Z moyen)"""
    x = [(A[:, 0] - 107) / 7, (A[:, 1] - 141) / 7, (K[:, 0] - 103) / 6, (K[:, 1] - 79) / 9, (v @ np.arange(v.shape[1]) - 22) / 3]
    c = [np.ones(len(A))]
    for i in range(5):
        c.append(x[i])
        for j in range(i, 5):
            c.append(x[i] * x[j])
            for k in range(j, 5):
                c.append(x[i] * x[j] * x[k])
    return np.array(c).T

def moyenne_A(Ar, K, v, Ag, w):
    """moyenne de A sachant (A bruite, KE, Z), pour GEF pondere par w"""
    B = base(Ar, K, v)
    M = (B * w[:, None]).T @ B
    return B @ np.linalg.solve(M + 1e-9 * np.trace(M) * np.eye(len(M)), (B * w[:, None]).T @ Ag)

class GefBruite:
    """GEF + resolution mesuree. A : bruit gaussien, puis moyenne de A sachant les mesures, comme le fait le reseau de masse ;
    l'amplitude du bruit est reglee pour retrouver la resolution mesuree sur les etiquetes."""
    def __init__(self, A, i_lab):
        n = len(gef)
        Kb = Kt[gef] + rng.normal(size=(n, 2)) * (Kp - Kv)[i_lab].std(axis=0)
        o = np.argsort(-Kb, axis=1)
        Kb, Ag, Zg, y = [np.take_along_axis(x, o, 1) for x in (Kb, At[gef], Zt[gef], nut[gef])]
        d = donneurs(Zv[i_lab, 0] * 1000 + Av[i_lab, 0], Zg[:, 0] * 1000 + Ag[:, 0])
        d = np.where(d >= 0, d, donneurs(Zv[i_lab, 0], Zg[:, 0]))
        ok = d >= 0
        self.K, self.Ag, self.v, self.nu = Kb[ok], Ag[ok], pZ[i_lab[d[ok]]], y[ok]
        self.bruit = rng.normal(size=self.Ag.shape)
        self.but = (A - Av)[i_lab].std(axis=0)
        self.sig = 1.5 * self.but
        self.regle(np.ones(len(self.nu)))

    def regle(self, w, n=8):
        for _ in range(n):
            self.A = moyenne_A(self.Ag + self.sig * self.bruit, self.K, self.v, self.Ag, w)
            e = self.A - self.Ag
            s_ = np.sqrt((w[:, None] * e ** 2).sum(axis=0) / w.sum())
            self.sig = np.clip(self.sig * (self.but / s_) ** 2, 0.3, 15)

def case(A, K):
    a = np.clip(((A[:, 0] - 75) / PAS_A).astype(int), 0, 29)
    e = np.clip(((K.sum(axis=1) - 120) / PAS_E).astype(int), 0, 29)
    return a * 30 + e

def variables(A, K):
    """1, masse et energie totale reduites : la deformation de GEF peut dependre lineairement de A1 et de l'energie totale"""
    return np.c_[np.ones(len(A)), (A[:, 0] - 107) / 7, (K.sum(axis=1) - 182) / 9]

def pondere(G, A_mes, K_mes, f_mes, n_iter=15):
    """w = exp( somme_k nu_k (l_k0 + l_k1 a + l_k2 e) ) x (effectif mesure / effectif GEF de la case).
    Les 6 parametres l sont regles pour que la formule appliquee a GEF bruite ait les memes moyennes que la formule mesuree
    (moyenne simple, ponderee par la masse, ponderee par l'energie totale), pour chaque fragment."""
    but = np.concatenate([(variables(A_mes, K_mes) * f_mes[:, [k]]).mean(axis=0) for k in range(2)])
    n_mes = np.bincount(case(A_mes, K_mes), minlength=900)
    vv = variables(G.Ag, G.K)                                          # A vrai de GEF : ne change pas pendant les iterations
    u = np.concatenate([vv * G.nu[:, [k]] for k in range(2)], axis=1)
    l = np.zeros(6)
    for it in range(n_iter + 1):
        t = u @ l
        w = np.exp(t - t.max())
        for _ in range(2):
            q = case(G.A, G.K)
            w = w * (n_mes / np.maximum(np.bincount(q, w, 900), 1e-300))[q] * (np.bincount(q, minlength=900)[q] >= 20)
            G.regle(w, 2)
        p = w / w.sum()
        fg = formule(G.A, G.K)
        x = np.concatenate([variables(G.A, G.K) * fg[:, [k]] for k in range(2)], axis=1)
        ecart = but - p @ x
        if it == n_iter:
            return w, np.abs(ecart).max(), l
        r_ = u - p @ u
        l = l + np.clip(np.linalg.solve((r_ * p[:, None]).T @ r_ + 1e-3 * np.eye(6), ecart), -0.2, 0.2)

def corrige(G, w, A_mes, K_mes, f_mes):
    """formule - biais de rangement ; biais = moyenne (formule - vrai nu) du GEF pondere, dans la meme case"""
    cg, cm, e = case(G.A, G.K), case(A_mes, K_mes), formule(G.A, G.K) - G.nu
    s = np.bincount(cg, w, 900)
    b = np.c_[[np.bincount(cg, w * e[:, k], 900) / np.maximum(s, 1e-9) for k in range(2)]].T
    n = np.bincount(cg, minlength=900)
    b[n < 50] = 0
    return f_mes - b[cm]

def entraine_nu(Ab, Kb, vb, y, w=None):
    torch.manual_seed(1)
    if w is not None:
        i = rng.choice(len(w), len(w), p=w / w.sum())
        Ab, Kb, vb, y = Ab[i], Kb[i], vb[i], y[i]
    X, c = tenseur(entrees(Ab, Kb, vb)), tenseur(y.clip(0, N_NU - 1), torch.long)
    m, ce = reseau(X.shape[1], 2 * N_NU), nn.CrossEntropyLoss()
    ajuste(m, X, lambda p, i: ce(p[:, :N_NU], c[i, 0]) + ce(p[:, N_NU:], c[i, 1]), N_STEPS)
    return m

def applique(m, X):
    with torch.no_grad():
        p = m(tenseur(X))
        return [p[:, k * N_NU:(k + 1) * N_NU].softmax(1).cpu().numpy() for k in range(2)]

moyenne = lambda P: np.c_[P[0] @ np.arange(N_NU), P[1] @ np.arange(N_NU)]
exact = lambda P, y: tuple(100 * (P[k].argmax(axis=1) == y[:, k]).mean() for k in range(2))

# ── Les natures ──────────────────────────────────────────────────────────────
natures = [("GEF (temoin)", np.zeros(len(eid))),
           ("partage different : plus de neutrons au fragment 2", PENTE * (nuv[:, 1] - nuv[:, 0])),
           ("total different : plus de neutrons au total", PENTE * (nuv[:, 0] + nuv[:, 1]))]
print("nu moyen de GEF : %.3f / %.3f   (fragment 1 / 2)" % tuple(nuv.mean(axis=0)))
for titre, t in natures:
    p = np.exp(t)
    garde = np.where(rng.random(len(p)) < np.minimum(1, p / np.percentile(p, 98)))[0]
    garde = rng.permutation(garde)
    n_lab = min(100000, len(garde) // 2)
    i_lab, i_t = garde[:n_lab], garde[n_lab:]
    A = etalonne(i_lab)
    f, vrai = formule(A, Kp)[i_t], nuv[i_t]
    X = entrees(A[i_t], Kp[i_t], pZ[i_t])
    G = GefBruite(A, i_lab)
    P0 = applique(entraine_nu(G.A, G.K, G.v, G.nu), X)
    w, reste, l = pondere(G, A[i_t], Kp[i_t], f)
    P1 = applique(entraine_nu(G.A, G.K, G.v, G.nu, w), X)
    mes = [("formule", f), ("form.corr", corrige(G, w, A[i_t], Kp[i_t], f)), ("reseau", moyenne(P0)), ("pondere", moyenne(P1))]
    print("\n########## Nature : %s" % titre, flush=True)
    print("%d etiquetes, %d mesures ; moyennes imposees a %.3f pres ; GEF equivalent apres ponderation : %.0f evenements"
          % (n_lab, len(i_t), reste, w.sum() ** 2 / (w ** 2).sum()))
    print("bruit de A avant moyenne : %.2f / %.2f u ; resolution apres : %.2f / %.2f u" % (*G.sig, *(G.A - G.Ag).std(axis=0)))
    print("nu moyen vrai : %.3f / %.3f" % tuple(vrai.mean(axis=0)))
    for nom, m in mes:
        e = "" if nom.startswith("form") else "   nu exact : %.1f / %.1f %%" % exact(P0 if nom == "reseau" else P1, vrai)
        print("  %-10s erreur : %+.3f / %+.3f%s" % (nom, *(m - vrai).mean(axis=0), e))
    for nom, x, val, demi in (("A1 mesure", A[i_t, 0], range(92, 122, 4), 2), ("energie totale", Kp[i_t].sum(axis=1), range(158, 212, 8), 4)):
        print("  %-14s   evts    nu1 vrai formule  f.corr  reseau  ponder.     nu2 vrai formule  f.corr  reseau  ponder.   (erreurs)" % nom)
        for a in val:
            s = np.abs(x - a) < demi
            if s.sum() < 500:
                continue
            print("  %14d %6d      %5.2f " % (a, s.sum(), vrai[s, 0].mean()) + "".join("  %+6.3f" % (m - vrai)[s, 0].mean() for _, m in mes)
                  + "         %5.2f " % vrai[s, 1].mean() + "".join("  %+6.3f" % (m - vrai)[s, 1].mean() for _, m in mes), flush=True)
