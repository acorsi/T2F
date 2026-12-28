"""
za_phd.py : 1. un reseau pour Z et A, entraine sur les profils reconstruits (reco_profil), avec un decodeur de controle
            2. correction du PHD avec le Z et le A predits, et comparaison a l'energie vraie de chaque fragment.
Lancement : python za_phd.py      (parametres dans za_phd.cfg)

Comme dans la manip :
  - etiquettes : Z des deux fragments, A d'un seul fragment par evenement (tire au hasard) ;
  - la verite n'est pas utilisee pour ranger les fragments : le fragment 1 est celui qui a la plus grande energie mesuree Q.
La verite des evenements de test ne sert qu'a la comparaison finale : elle ne range et ne selectionne rien.
Dans les resultats et le fichier de sortie, fragment 1 = plus grande KE corrigee, fragment 2 = l'autre.
"""
import copy
import os
import time
import h5py
import numpy as np
import torch
import torch.nn as nn

ICI = os.path.dirname(os.path.abspath(__file__))
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


# ── Configuration ────────────────────────────────────────────────────────────
def lire_cfg(nom):
    cfg = {}
    for ligne in open(nom):
        ligne = ligne.split("#")[0].strip()
        if ligne:
            cle, val = ligne.split("=", 1)
            cfg[cle.strip()] = val.strip()
    return cfg


cfg = lire_cfg(os.path.join(ICI, "za_phd.cfg"))
W = float(cfg["W_eV"]) * 1e-6                  # MeV par electron
Z_TOT = int(cfg["Z_total"])
N_LAB, N_TEST = int(cfg["n_etiquetes"]), int(cfg["n_test"])
rng = np.random.default_rng(int(cfg["graine"]))
torch.manual_seed(int(cfg["graine"]))
sortie = open(os.path.join(ICI, cfg["sortie_txt"]), "w")


def ecrit(texte=""):
    print(texte, flush=True)
    sortie.write(texte + "\n")
    sortie.flush()


# ── PHD : meme formule et memes tables que simulation/src/PHD.cpp ────────────
class TablesPHD:
    def __init__(self, dossier):
        self.dossier = dossier
        self.tables = {}

    def table(self, Z):
        if Z not in self.tables:
            nom = os.path.join(self.dossier, "phd_%d.dat" % Z)
            if not os.path.isfile(nom):
                raise SystemExit("table PHD absente : " + nom)
            t = np.loadtxt(nom, usecols=(0, 1))
            self.tables[Z] = t[np.argsort(t[:, 0])]
        return self.tables[Z]

    def s_nucl(self, Z, A, KE):
        """perte nucleaire cumulee (MeV) ; extrapolation lineaire hors de la table, comme dans PHD.cpp"""
        s = np.zeros(len(Z))
        for z in np.unique(Z):
            t, m = self.table(int(z)), Z == z
            x, y = t[:, 0], t[:, 1]
            e = KE[m] / A[m]
            v = np.interp(e, x, y)
            bas, haut = e < x[0], e > x[-1]
            v[bas] = np.maximum(0, y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (e[bas] - x[0]))
            v[haut] = np.maximum(0, y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (e[haut] - x[-1]))
            s[m] = A[m] * v
        return s

    def phd(self, Z, A, KE):
        s = self.s_nucl(Z, A, KE)
        return (float(cfg["nucl_a"]) * s ** float(cfg["nucl_b"])
                + float(cfg["elec_c"]) * (Z / 45.0) ** float(cfg["elec_p"]) * (KE - s))

    def corrige(self, Z, A, Q):
        """KE telle que KE - PHD(Z, A, KE) = Q"""
        KE = Q.copy()
        for _ in range(int(cfg["n_iter"])):
            KE = Q + self.phd(Z, A, KE)
        return KE


# ── Lecture des profils ──────────────────────────────────────────────────────
nom_h5 = os.path.join(ICI, cfg["h5_reco"])
with h5py.File(nom_h5, "r") as f:
    fZ, fA = f["frag_Z"][:].astype(int), f["frag_A"][:].astype(int)
    fKE = f["frag_KE_true"][:].astype(float)
    u = np.stack([f["u0"][:], f["u1"][:]], axis=1).astype(float)      # (evenement, fragment, xyz)
    nn_, R = f["n_nodes"][:].astype(int), f["R"][:].astype(float)
    pv, off = f["prof_val"][:].astype(np.float32), f["prof_off"][:].astype(int)
    chi2, eid = f["chi2_prof"][:], f["event_id"][:]
    delta = float(f.attrs["delta"])
if (nn_.sum(axis=1) != np.diff(off)).any() or nn_.sum() != len(pv):
    raise SystemExit("n_nodes et prof_off ne sont pas coherents")
PAD = int(nn_.max())
masque = np.arange(PAD) < nn_[:, :, None]
prof = np.zeros((len(eid), 2, PAD), dtype=np.float32)                 # e-/cm, 0 apres le dernier noeud
prof[masque] = pv


def energie(prof, nn_, R):
    """Q (MeV) : integrale du profil (lineaire entre les noeuds) de 0 a R, ou au dernier noeud s'il est avant R"""
    fin = np.minimum(R, delta * (nn_ - 1))
    k = np.arange(prof.shape[2] - 1)
    t = np.clip(fin[:, :, None] / delta - k, 0, 1)                    # partie utile de chaque intervalle
    a, b = prof[:, :, :-1], prof[:, :, 1:]
    return W * delta * (a * t + 0.5 * (b - a) * t * t).sum(axis=2)


Q = np.concatenate([energie(prof[i:i + 50000], nn_[i:i + 50000], R[i:i + 50000]) for i in range(0, len(eid), 50000)])
theta = np.degrees(np.arccos(np.clip(np.abs(u[:, :, 1]), 0, 1))).max(axis=1)
incl = np.degrees(np.arcsin(np.clip(np.abs(u[:, :, 2]), 0, 1))).max(axis=1)
bon = ((chi2 < float(cfg["chi2_max"])) & (theta <= float(cfg["theta_max"])) & (incl <= float(cfg["incl_max"]))
       & np.isfinite(R).all(axis=1) & (Q > 0).all(axis=1))
ecrit("Fichier : %s   (%s)" % (nom_h5, DEVICE))
ecrit("Evenements : %d, gardes : %d (%.1f %%)   pas des noeuds %.3f cm" % (len(eid), bon.sum(), 100 * bon.mean(), delta))
if (fZ[bon].sum(axis=1) != Z_TOT).any():
    raise SystemExit("Z1 + Z2 differe de Z_total pour certains evenements")

# rangement sans verite : fragment 1 = plus grande energie mesuree ; tirage etiquetes / test
idx = rng.permutation(np.where(bon)[0])
if N_LAB >= len(idx):
    raise SystemExit("n_etiquetes = %d, mais seulement %d evenements gardes" % (N_LAB, len(idx)))
idx = idx[:N_LAB + N_TEST] if N_TEST > 0 else idx
ordre = np.argsort(-Q[idx], axis=1)
def range_frag(x):
    return x[idx[:, None], ordre]
prof, nn_, R, Q, u = range_frag(prof), range_frag(nn_), range_frag(R), range_frag(Q), range_frag(u)
Z, A, KE, eid = range_frag(fZ), range_frag(fA), range_frag(fKE), eid[idx]
N = len(idx)
test = np.arange(N_LAB, N)
ecrit("Etiquetes : %d   test : %d" % (N_LAB, len(test)))

# entrees : profils, et par fragment Q, R, |uy|, |uz|
aux = np.concatenate([Q, R, np.abs(u[:, :, 1]), np.abs(u[:, :, 2])], axis=1)
aux = (aux - aux[:N_LAB].mean(axis=0)) / aux[:N_LAB].std(axis=0)
xp = torch.tensor(prof * (W * delta / 3.0), dtype=torch.float32, device=DEVICE)
xa = torch.tensor(aux, dtype=torch.float32, device=DEVICE)


# ── Reseau : par fragment un encodeur (256-128-64 -> 8) et un decodeur ; Z et A sortent de 64-64 ─────────────
DROP = float(cfg["dropout"])


def couches(dims, drop=0.0):
    c = []
    for a, b in zip(dims[:-1], dims[1:]):
        c += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU()]
        if drop > 0:
            c.append(nn.Dropout(drop))
    return c


class Reseau(nn.Module):
    def __init__(self, n_sorties):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(*couches([PAD, 256, 128, 64], DROP), nn.Linear(64, 8)) for _ in range(2)])
        self.dec = nn.ModuleList([nn.Sequential(*couches([8, 64, 128, 256]), nn.Linear(256, PAD), nn.Softplus()) for _ in range(2)])
        self.clf = nn.Sequential(*couches([16 + 8, 64, 64], DROP), nn.Linear(64, n_sorties))

    def forward(self, p, a):
        z = [self.enc[k](p[:, k]) for k in range(2)]
        return self.clf(torch.cat(z + [a], dim=1)), torch.stack([self.dec[k](z[k]) for k in range(2)], dim=1)


def entraine(y, tailles):
    """y (n_etiquetes, 3) : classes de Z1, A1, A2 ; -1 = etiquette inconnue, ignoree.
    Rend les probabilites des trois tetes et les profils decodes, pour tous les evenements."""
    t0 = time.time()
    n_app, batch, controle = int(0.9 * N_LAB), int(cfg["batch"]), int(cfg["pas_controle"])
    w_dec, patience = float(cfg["poids_decodeur"]), int(cfg["patience_arret"])
    yt = torch.tensor(y, dtype=torch.long, device=DEVICE)
    mt = torch.tensor(np.arange(PAD) < nn_[:, :, None], dtype=torch.float32, device=DEVICE)      # noeuds reels
    res = Reseau(sum(tailles)).to(DEVICE)
    opt = torch.optim.AdamW(res.parameters(), lr=float(cfg["lr"]), weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=int(cfg["patience_lr"]) // controle - 1)
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    moy = copy.deepcopy(res).eval()        # moyenne glissante des poids : le reseau garde ; evite un biais global sur A a l'arret

    def perte(modele, i):
        s, d = modele(xp[i], xa[i])
        s = torch.split(s, tailles, dim=1)
        return sum(ce(s[k], yt[i, k]) for k in range(3)), (((d - xp[i]) ** 2) * mt[i]).sum() / mt[i].sum()

    i_ctl = torch.arange(n_app, N_LAB, device=DEVICE)                 # 10 % des etiquetes : controle
    best, etat, pas_best, pas = 1e9, None, 0, 0
    while pas < int(cfg["n_steps_max"]) and pas - pas_best < patience:
        pas += 1
        res.train()
        opt.zero_grad()
        c, r = perte(res, torch.randint(0, n_app, (batch,), device=DEVICE))
        (c + w_dec * r).backward()
        nn.utils.clip_grad_norm_(res.parameters(), 1.0)
        opt.step()
        f = min(float(cfg["moyenne_poids"]), pas / (pas + 10.0))
        with torch.no_grad():
            for a, b in zip(moy.parameters(), res.parameters()):
                a.mul_(f).add_(b, alpha=1 - f)
        if pas % controle == 0:
            with torch.no_grad():
                v = perte(moy, i_ctl)[0].item()
            sch.step(v)
            if v < best:
                best, pas_best = v, pas
                etat = dict((k, x.detach().clone()) for k, x in moy.state_dict().items())
    res = moy
    res.load_state_dict(etat)
    res.eval()
    P, D = [[] for _ in tailles], []
    with torch.no_grad():
        for i in range(0, N, 20000):
            s, d = res(xp[i:i + 20000], xa[i:i + 20000])
            for k, q in enumerate(torch.split(s, tailles, dim=1)):
                P[k].append(torch.softmax(q, dim=1).cpu().numpy())
            D.append(d.cpu().numpy())
    ecrit("  arret au pas %d, meilleur etat au pas %d (%.0f epoques), entropie de controle %.3f   (%.0f s)"
          % (pas, pas_best, pas_best * batch / n_app, best, time.time() - t0))
    if pas >= int(cfg["n_steps_max"]):
        ecrit("  ATTENTION : arret par n_steps_max, le reseau progressait peut-etre encore")
    return [np.concatenate(p) for p in P], np.concatenate(D)


# ── 1. Z et A ────────────────────────────────────────────────────────────────
ecrit("\n=== 1. Reseau Z et A ===")
lab = slice(0, N_LAB)
z_val = np.arange(Z[lab, 0].min(), Z[lab, 0].max() + 1)
quel = rng.integers(0, 2, N_LAB)                                      # fragment dont A est connu
connu = np.c_[quel == 0, quel == 1]
a_val = [np.arange(A[lab, k][connu[:, k]].min(), A[lab, k][connu[:, k]].max() + 1) for k in range(2)]
y = np.c_[Z[lab, 0] - z_val[0], np.where(connu[:, 0], A[lab, 0] - a_val[0][0], -1),
          np.where(connu[:, 1], A[lab, 1] - a_val[1][0], -1)]
(pZ, pA1, pA2), decode = entraine(y, [len(z_val), len(a_val[0]), len(a_val[1])])
Z1 = z_val[pZ.argmax(axis=1)]
Zp = np.c_[Z1, Z_TOT - Z1]
Ap = np.c_[pA1 @ a_val[0], pA2 @ a_val[1]]                            # moyenne de A selon les probabilites

# biais de A sur les 10 % d'etiquetes de controle (faisable en vrai)
ctl = np.arange(int(0.9 * N_LAB), N_LAB)
b = [(Ap[ctl, k] - A[ctl, k])[connu[ctl, k]] for k in range(2)]
ecrit("  biais de A sur les etiquetes de controle : %+.3f +- %.3f / %+.3f +- %.3f u"
      % (b[0].mean(), b[0].std() / np.sqrt(len(b[0])), b[1].mean(), b[1].std() / np.sqrt(len(b[1]))))

# controle par le decodeur (aucune verite) : ecart relatif entre profil et profil decode
x = prof[test] * (W * delta / 3.0)
m = np.arange(PAD) < nn_[test][:, :, None]
ec = np.sqrt((((decode[test] - x) ** 2) * m).sum(axis=2) / m.sum(axis=2)) / ((x * m).sum(axis=2) / m.sum(axis=2))
ecrit("  decodeur : ecart median %.2f / %.2f %% (frag. 1 / 2), 99 %% des evenements sous %.2f / %.2f %%"
      % (*(100 * np.median(ec, axis=0)), *(100 * np.percentile(ec, 99, axis=0))))
t = []
for z in range(34, 52, 2):
    q = Z1[test] == z
    if q.sum() >= 200:
        rap = decode[test][q, 0] / np.maximum(x[q, 0], 1e-6) - 1
        dist = R[test][q, 0][:, None] - delta * np.arange(PAD)
        t.append("Z=%d %+.1f" % (z, 100 * np.median(rap[(dist > 1.0) & m[q, 0]])))
ecrit("  biais du decodeur selon le Z predit (%, a plus de 1 cm de la fin) : " + "  ".join(t))

# correction du PHD, puis rangement definitif par KE corrigee (aucune verite)
T = TablesPHD(os.path.join(ICI, cfg["phd_tables"]))
KEc = np.c_[[T.corrige(Zp[test, k], Ap[test, k], Q[test, k]) for k in range(2)]].T
grille = np.arange(20, Z_TOT - 20 + 1)                                # Z du vecteur de probabilites, symetrique
vZ = np.zeros((len(test), len(grille)), dtype=np.float32)
vZ[:, z_val - 20] = pZ[test]
rang = np.argsort(-KEc, axis=1, kind="stable")
inverse = rang[:, 0] == 1
vZ[inverse] = vZ[inverse][:, ::-1]                                    # Z2 = Z_total - Z1
def par_KE(x):
    return x[np.arange(len(test))[:, None], rang]
Zt, At, KEt, Qt, Zq, Aq, uq = [par_KE(x[test]) for x in (Z, A, KE, Q, Zp, Ap, u)]
KEc = par_KE(KEc)
nom = ("frag. 1", "frag. 2")
ecrit("  Z exact %.1f %%   a +-1 %.1f %%" % (100 * (Zt[:, 0] == Zq[:, 0]).mean(), 100 * (np.abs(Zt[:, 0] - Zq[:, 0]) <= 1).mean()))
for k in range(2):
    d = Aq[:, k] - At[:, k]
    ecrit("  A %s : biais %+.3f   sigma %.2f u" % (nom[k], d.mean(), d.std()))
ecrit("  fragment 1 (plus grande KE) = fragment leger : %.2f %%" % (100 * (At[:, 0] <= At[:, 1]).mean()))

# ── 2. Correction du PHD ─────────────────────────────────────────────────────
K = {"sans correction": Qt}
K["corrige, Z et A des reseaux"] = KEc
K["corrige, Z et A vrais"] = np.c_[[T.corrige(Zt[:, k], At[:, k].astype(float), Qt[:, k]) for k in range(2)]].T
P_vrai = np.c_[[T.phd(Zt[:, k], At[:, k].astype(float), KEt[:, k]) for k in range(2)]].T

ecrit("\n=== 2. Correction du PHD ===")
for k in range(2):
    d = Qt[:, k] - (KEt[:, k] - P_vrai[:, k])
    ecrit("  %s : KE vraie %.2f, PHD attendu %.2f MeV ; mesure de Q par le profil : biais %+.3f, sigma %.3f MeV"
          % (nom[k], KEt[:, k].mean(), P_vrai[:, k].mean(), d.mean(), d.std()))
ecrit("\n  KE reconstruite - KE vraie (MeV)      %s" % "   ".join("%7s : biais  sigma  68 %%   sigma/KE" % n for n in nom))
for t, x in K.items():
    c = []
    for k in range(2):
        d = x[:, k] - KEt[:, k]
        q = np.percentile(d, [16, 84])
        c.append("       %+6.2f  %5.2f  %5.2f   %5.2f %%" % (d.mean(), d.std(), 0.5 * (q[1] - q[0]), 100 * (d / KEt[:, k]).std()))
    ecrit("  %-34s %s" % (t, "   ".join(c)))

ecrit("\n  Biais selon la masse vraie (MeV), et decalage de nu_1 qu'il donnerait a lui seul")
ecrit("   A_1     evts   sans correction (1, 2)   reseaux (1, 2)     Z et A vrais (1, 2)   decalage nu_1 (reseaux)")
def a_pre(k):
    vL, vH = np.sqrt(k[:, 0] / At[:, 0]), np.sqrt(k[:, 1] / At[:, 1])
    return 252 * vH / (vL + vH)
noms = list(K)
dnu = a_pre(K[noms[1]]) - a_pre(KEt)
for a in range(84, 128, 4):
    m = np.abs(At[:, 0] - a) <= 1
    if m.sum() < 200:
        continue
    b = [(K[t][m] - KEt[m]).mean(axis=0) for t in noms]
    ecrit("  %4d  %7d     %+6.2f  %+6.2f         %+6.2f  %+6.2f        %+6.2f  %+6.2f          %+6.3f"
          % (a, m.sum(), b[0][0], b[0][1], b[1][0], b[1][1], b[2][0], b[2][1], dnu[m].mean()))
ecrit("  tous  %7d %77s %+6.3f" % (len(dnu), "", dnu.mean()))

with h5py.File(os.path.join(ICI, cfg["sortie_h5"]), "w") as f:
    f.attrs["ordre"] = "colonne 0 = fragment de plus grande KE corrigee, colonne 1 = l'autre (sans verite)"
    f.attrs["Z_min_vecteur"] = int(grille[0])
    f["pZ"] = vZ                                                      # probabilites du Z du fragment 1
    f["u"] = uq                                                       # directions reconstruites (evenement, fragment, xyz)
    f.attrs["config"] = open(os.path.join(ICI, "za_phd.cfg")).read()
    f["event_id"] = eid[test]
    for n, x in (("Z", Zq), ("A", Aq), ("Q", Qt), ("KE", K[noms[1]]), ("Z_vrai", Zt), ("A_vrai", At), ("KE_vrai", KEt)):
        f[n] = x
ecrit("\nResultats : %s, %s" % (cfg["sortie_txt"], cfg["sortie_h5"]))
