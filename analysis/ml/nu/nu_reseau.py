"""
nu_reseau.py : reseau qui predit nu a partir de Z, A, KE des deux fragments ; quelles entrees sont utiles ?
Entrees comparees, en plus de A1, A2, KE1, KE2 :
    Z1 le plus probable, ou le vecteur de probabilites de Z1 ; avec ou sans l'ecart a 180 deg entre les deux fragments.
Entrainement :
    "GEF bruite"  : ce qui est faisable en vrai (Z, A, KE, angle de GEF + resolution mesuree) ;
    "reference"   : evenements reconstruits avec leur vrai nu, impossible en vrai : c'est le meilleur score possible.
Fragment 1 = plus grande KE, partout. La verite ne sert qu'a la reference, a mesurer la resolution et au score final.
Lecture seule. Lancement : python nu_reseau.py   (apres za_phd.py)
"""
import h5py
import numpy as np
import torch
import torch.nn as nn

T2F = "../../../simulation_output/T2F_gef_G4_native_yang_molecular_f1.25_P300_T20_s0.48.h5"
PRED = "za_phd_predictions.h5"
N_NU, N_STEPS, BATCH = 10, 6000, 4096
rng = np.random.default_rng(3)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# ── Lecture ──────────────────────────────────────────────────────────────────
def lit(f, cle):
    return np.c_[f["L/" + cle][:], f["H/" + cle][:]].astype(float)

with h5py.File(T2F, "r") as f:
    At, Zt, Kt, nut = lit(f, "A"), lit(f, "Z"), lit(f, "KE"), lit(f, "nu")
    at = np.degrees(np.abs(np.pi - f["event/angle"][:]))          # ecart a 180 deg
with h5py.File(PRED, "r") as g:
    if "pZ" not in g:
        raise SystemExit(PRED + " vient de l'ancien za_phd.py : relancer za_phd.py")
    eid, z_min = g["event_id"][:].astype(int), int(g.attrs["Z_min_vecteur"])
    Zp, Ap, Kp, Av, Zv, Kv = [g[k][:].astype(float) for k in ("Z", "A", "KE", "A_vrai", "Z_vrai", "KE_vrai")]
    pZ, u = g["pZ"][:], g["u"][:]
ar = np.degrees(np.arcsin(np.clip(np.linalg.norm(np.cross(u[:, 0], u[:, 1]), axis=1), 0, 1)))

# vrai nu des evenements reconstruits, dans le meme ordre de fragments
c = np.where((np.abs(Kt[eid, 0] - Kv[:, 0]) < 1e-3) & (At[eid, 0] == Av[:, 0]), 0, 1)
ordre = np.c_[c, 1 - c]
if (np.take_along_axis(At[eid], ordre, 1) != Av).any() or (np.take_along_axis(Zt[eid], ordre, 1) != Zv).any():
    raise SystemExit("event_id et fichier T2F ne correspondent pas")
nuv = np.take_along_axis(nut[eid], ordre, 1)
moitie = len(eid) // 2
ref, test = np.arange(moitie), np.arange(moitie, len(eid))

# ── GEF bruite par la resolution mesuree ─────────────────────────────────────
gef = np.setdiff1d(np.arange(len(At)), eid)
n = len(gef)
dA, dK, dZ = (Ap - Av)[ref], (Kp - Kv)[ref], (Zp - Zv)[ref, 0]
Kb = Kt[gef] + rng.normal(size=(n, 2)) * dK.std(axis=0)
o = np.argsort(-Kb, axis=1)                                        # fragment 1 = plus grande KE bruitee
range_ = lambda x: np.take_along_axis(x, o, 1)
Kb, Ag, Zg, nug = range_(Kb), range_(At[gef]), range_(Zt[gef]), range_(nut[gef])
Ab = Ag + rng.normal(size=(n, 2)) * dA.std(axis=0)
Zb = Zg[:, 0] + rng.choice(dZ, n)
# vecteur de Z : celui d'un evenement etiquete tire au hasard parmi ceux de meme Z1 (et de meme A1 s'il y en a)
def donneurs(cle_d, cle_g):
    tri = np.argsort(cle_d, kind="stable")
    a, b = np.searchsorted(cle_d[tri], cle_g, "left"), np.searchsorted(cle_d[tri], cle_g, "right")
    return np.where(b > a, tri[np.minimum(a + (rng.random(len(cle_g)) * (b - a)).astype(int), len(tri) - 1)], -1)
melange = rng.permutation(ref)
d = donneurs(Zv[melange, 0] * 1000 + Av[melange, 0], Zg[:, 0] * 1000 + Ag[:, 0])
d2 = donneurs(Zv[melange, 0], Zg[:, 0])
d = np.where(d >= 0, d, d2)
garde = d >= 0                                                     # Z1 jamais vu dans les etiquetes : evenement ecarte
vb = pZ[melange[d]]
# angle : l'erreur (deux composantes) est prise la ou l'ecart a 180 deg est assez grand pour etre mesure sans pliage
g_a = at[eid][ref] > 0.3
err = (ar[ref] - at[eid][ref])[g_a]
ab = np.hypot(at[gef] + rng.choice(err, n), rng.choice(err, n))
q = np.percentile(np.abs(err), [50, 95])
print("%d evenements GEF (%d ecartes), %d pour la reference, %d de test" % (garde.sum(), n - garde.sum(), len(ref), len(test)))
print("resolution : A %.2f / %.2f u, KE %.2f / %.2f MeV, Z exact %.1f %%, angle : erreur mediane %.3f deg, 95 %% sous %.3f"
      % (*dA.std(axis=0), *dK.std(axis=0), 100 * (dZ == 0).mean(), *q))
nt = nut[eid].sum(axis=1)
print("ecart a 180 deg (median, vrai / reconstruit) : " + "  ".join("nu_tot=%d : %.2f / %.2f" % (k, np.median(at[eid][nt == k]), np.median(ar[nt == k]))
      for k in range(0, 9, 2) if (nt == k).sum() > 50))

# ── Entrainement et score ────────────────────────────────────────────────────
def entrees(A, K, Z, v, a, vecteur, angle):
    x = [A, K, v if vecteur else Z[:, None]]
    if angle:
        x.append(a[:, None])
    return np.concatenate(x, axis=1).astype(np.float32)

def score(X, y, Xt, yt):
    torch.manual_seed(1)
    mu, sg = X.mean(axis=0), X.std(axis=0)
    if X.shape[1] > 10:                                            # probabilites de Z : laissees telles quelles
        mu[4:4 + pZ.shape[1]], sg[4:4 + pZ.shape[1]] = 0, 1
    T = lambda x: torch.tensor((x - mu) / sg, dtype=torch.float32, device=DEVICE)
    x, c = T(X), torch.tensor(y.clip(0, N_NU - 1), dtype=torch.long, device=DEVICE)
    m = nn.Sequential(nn.Linear(X.shape[1], 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2 * N_NU)).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, N_STEPS)
    ce = nn.CrossEntropyLoss()
    for _ in range(N_STEPS):
        i = torch.randint(0, len(X), (BATCH,), device=DEVICE)
        p = m(x[i])
        perte = ce(p[:, :N_NU], c[i, 0]) + ce(p[:, N_NU:], c[i, 1])
        opt.zero_grad(); perte.backward(); opt.step(); sch.step()
    with torch.no_grad():
        p = m(T(Xt))
        p = [p[:, :N_NU].softmax(1).cpu().numpy(), p[:, N_NU:].softmax(1).cpu().numpy()]
    t = ""
    for k in range(2):
        v = yt[:, k].astype(int).clip(0, N_NU - 1)
        t += "   %5.1f %%  %5.1f %%   %5.3f  %+6.3f " % (100 * (p[k].argmax(1) == v).mean(), 100 * (np.abs(p[k].argmax(1) - v) <= 1).mean(),
             -np.log(np.maximum(p[k][np.arange(len(v)), v], 1e-12)).mean(), (p[k] @ np.arange(N_NU) - v).mean())
    return t

tete = "   exact    +-1     entropie  biais "
print("\n%-46s   fragment 1%27s   fragment 2\n%-46s%s%s" % ("", "", "", tete, tete))
v = np.sqrt(Kp / Ap)
r = (252 * v[:, ::-1] / v.sum(axis=1)[:, None] - Ap)[test]
yt = nuv[test]
print("%-46s" % "formule (sans reseau)" + "".join("   %5.1f %%  %5.1f %%       -  %+6.3f " % (100 * (np.round(r[:, k]).clip(0) == yt[:, k]).mean(),
      100 * (np.abs(np.round(r[:, k]).clip(0) - yt[:, k]) <= 1).mean(), (r[:, k] - yt[:, k]).mean()) for k in range(2)))
for nom, vec, ang in (("Z probable", 0, 0), ("vecteur Z", 1, 0), ("Z probable + angle", 0, 1), ("vecteur Z + angle", 1, 1)):
    tout = entrees(Ap, Kp, Zp[:, 0], pZ, ar, vec, ang)
    bruite = entrees(Ab[garde], Kb[garde], Zb[garde], vb[garde], ab[garde], vec, ang)
    print("%-20s entrainement GEF bruite  " % nom + " " + score(bruite, nug[garde], tout[test], yt), flush=True)
    print("%-20s reference (impossible)   " % "" + " " + score(tout[ref], nuv[ref], tout[test], yt), flush=True)
