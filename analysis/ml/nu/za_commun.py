"""
za_commun.py : comparaison d'architectures pour Z et A, sur les memes evenements.
  separes            : un reseau pour Z, un reseau pour A (comme za_phd.py)
  commun             : un seul reseau, Z et A sortent des memes encodeurs
  commun+dec         : idem, avec un decodeur par fragment qui doit redonner le profil a partir des 8 nombres
  commun+dec+tous    : idem, le decodeur apprend aussi sur des evenements NON etiquetes
  suffixe +reg       : avec les protections contre le sur-apprentissage (voir za_commun.cfg) :
                       dropout, moyenne glissante des poids, montee progressive du pas, pas divise par 2 quand le controle
                       stagne, arret anticipe. Sans +reg : n_steps fixe, pas en cosinus, comme za_phd.py.
La ligne "moyenne" combine les graines : on moyenne leurs probabilites.
Le decodeur sert de controle : ecart entre profil et profil decode, par evenement et le long de la trace.
Lancement : python za_commun.py      (parametres dans za_commun.cfg ; za_phd.py n'est pas modifie)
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


cfg = lire_cfg(os.path.join(ICI, "za_commun.cfg"))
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


# ── Reseaux ──────────────────────────────────────────────────────────────────
def couches(dims, drop=0.0):
    c = []
    for a, b in zip(dims[:-1], dims[1:]):
        c += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU()]
        if drop > 0:
            c.append(nn.Dropout(drop))
    return c


class Reseau(nn.Module):
    """un encodeur (et un decodeur) par fragment, puis 64-64 et toutes les sorties"""
    def __init__(self, n_sorties, drop=0.0):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(*couches([PAD, 256, 128, 64], drop), nn.Linear(64, 8)) for _ in range(2)])
        self.dec = nn.ModuleList([nn.Sequential(*couches([8, 64, 128, 256]), nn.Linear(256, PAD), nn.Softplus()) for _ in range(2)])
        self.clf = nn.Sequential(*couches([16 + 8, 64, 64], drop), nn.Linear(64, n_sorties))

    def forward(self, p, a):
        z = [self.enc[k](p[:, k]) for k in range(2)]
        return self.clf(torch.cat(z + [a], dim=1)), torch.stack([self.dec[k](z[k]) for k in range(2)], dim=1)


# etiquettes : tete 0 = Z du fragment 1, tetes 1 et 2 = A des fragments 1 et 2 (un seul connu par evenement)
lab = slice(0, N_LAB)
z_val = np.arange(Z[lab, 0].min(), Z[lab, 0].max() + 1)
quel = rng.integers(0, 2, N_LAB)
connu = np.c_[quel == 0, quel == 1]
a_val = [np.arange(A[lab, k][connu[:, k]].min(), A[lab, k][connu[:, k]].max() + 1) for k in range(2)]
VAL = [z_val] + a_val
TAILLES = [len(v) for v in VAL]
y = np.c_[Z[lab, 0] - z_val[0], np.where(connu[:, 0], A[lab, 0] - a_val[0][0], -1), np.where(connu[:, 1], A[lab, 1] - a_val[1][0], -1)]
yt = torch.tensor(y, dtype=torch.long, device=DEVICE)                  # -1 : etiquette inconnue, ignoree
mt = torch.tensor(np.arange(PAD) < nn_[:, :, None], dtype=torch.float32, device=DEVICE)     # noeuds reels du profil
ce = nn.CrossEntropyLoss(ignore_index=-1)
N_APP = int(0.9 * N_LAB)
i_ctl = torch.arange(N_APP, N_LAB, device=DEVICE)
i_app = torch.arange(0, min(N_APP, N_LAB - N_APP), device=DEVICE)


def entraine(tetes, poids_dec, non_etiquetes, reg, graine):
    """tetes : lesquelles (0 = Z, 1 et 2 = A). Rend les probabilites de chaque tete et les profils decodes (tous evenements)."""
    torch.manual_seed(graine)
    batch, lr = int(cfg["batch"]), float(cfg["lr"])
    n_steps = int(cfg["n_steps_max"]) if reg else int(cfg["n_steps"])
    tailles = [TAILLES[t] for t in tetes]
    res = Reseau(sum(tailles), float(cfg["dropout"]) if reg else 0.0).to(DEVICE)
    opt = torch.optim.AdamW(res.parameters(), lr=lr, weight_decay=float(cfg["weight_decay"]) if reg else 1e-3)
    if reg:
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=int(cfg["patience_lr"]))
        moy = copy.deepcopy(res).eval()                                # moyenne glissante des poids : c'est elle qu'on garde
    else:
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
        moy = res

    def ecart(d, i):
        return (((d - xp[i]) ** 2) * mt[i]).sum() / mt[i].sum()

    def perte(modele, i):
        s, d = modele(xp[i], xa[i])
        s = torch.split(s, tailles, dim=1)
        return sum(ce(s[k], yt[i, t]) for k, t in enumerate(tetes)), ecart(d, i)

    best, etat, pas_best, app_best, cumul = 1e9, None, 0, 0.0, []
    for pas in range(1, n_steps + 1):
        if reg and pas <= int(cfg["n_montee"]):
            for g in opt.param_groups:
                g["lr"] = lr * pas / int(cfg["n_montee"])
        res.train()
        opt.zero_grad()
        c, r = perte(res, torch.randint(0, N_APP, (batch,), device=DEVICE))
        total = c + poids_dec * r
        if non_etiquetes:
            i = torch.randint(N_LAB, N, (batch,), device=DEVICE)       # profils seulement, aucune etiquette
            total = total + poids_dec * ecart(res(xp[i], xa[i])[1], i)
        total.backward()
        nn.utils.clip_grad_norm_(res.parameters(), 1.0)
        opt.step()
        if reg:
            f = min(float(cfg["moyenne_poids"]), pas / (pas + 10.0))
            with torch.no_grad():
                for a, b in zip(moy.parameters(), res.parameters()):
                    a.mul_(f).add_(b, alpha=1 - f)
        else:
            sch.step()
        if pas % 250 == 0 or pas == n_steps:
            moy.eval()
            with torch.no_grad():
                v = perte(moy, i_ctl)[0].item()
                e = perte(moy, i_app)[0].item()                        # meme mesure sur des evenements appris
            if v < best:
                best, pas_best, app_best = v, pas, e
                etat = dict((k, x.detach().clone()) for k, x in moy.state_dict().items())
            if reg and pas > int(cfg["n_montee"]):
                sch.step(v)
                if pas - pas_best >= 250 * int(cfg["patience_arret"]):
                    break
    info = "%d / %d" % (pas_best, pas)
    res = moy
    res.load_state_dict(etat)
    res.eval()
    P, D = [[] for _ in tetes], []
    with torch.no_grad():
        for i in range(0, N, 20000):
            s, d = res(xp[i:i + 20000], xa[i:i + 20000])
            for k, q in enumerate(torch.split(s, tailles, dim=1)):
                P[k].append(torch.softmax(q, dim=1).cpu().numpy())
            if poids_dec > 0:
                D.append(d.cpu().numpy())
    return [np.concatenate(p) for p in P], (np.concatenate(D) if D else None), info, best - app_best


# ── Comparaison ──────────────────────────────────────────────────────────────
w = float(cfg["poids_decodeur"])
X = xp.cpu().numpy()
M = mt.cpu().numpy() > 0
ecrit("\nsur-appr. = entropie de controle - entropie des evenements appris : proche de 0 = pas de sur-apprentissage")
ecrit("%-20s graine    Z exact    +-1     entropie Z   sigma A1  sigma A2   entropie A   sur-appr.  meilleur pas / arret   decodeur" % "essai")


def bilan(nom, graine, P, texte):
    ent = [-np.log(np.maximum(P[k][test, np.clip(v - VAL[k][0], 0, TAILLES[k] - 1)], 1e-12)).mean()
           for k, v in enumerate((Z[test, 0], A[test, 0], A[test, 1]))]
    dz = np.abs(VAL[0][P[0][test].argmax(axis=1)] - Z[test, 0])
    sa = [(P[k + 1][test] @ VAL[k + 1] - A[test, k]).std() for k in range(2)]
    ecrit("%-20s %7s   %5.2f %%  %5.2f %%    %6.4f       %5.3f     %5.3f      %6.4f     %s"
          % (nom, graine, 100 * (dz == 0).mean(), 100 * (dz <= 1).mean(), ent[0], sa[0], sa[1], 0.5 * (ent[1] + ent[2]), texte))
    return dz


garde = None
for nom in cfg["essais"].split():
    morceaux = nom.split("+")
    if morceaux[0] not in ("separes", "commun") or set(morceaux[1:]) - {"dec", "tous", "reg"}:
        raise SystemExit("essai inconnu : " + nom)
    dec, tous, reg = "dec" in morceaux, "tous" in morceaux, "reg" in morceaux
    if (dec or tous) and morceaux[0] == "separes":
        raise SystemExit("decodeur prevu seulement avec le reseau commun : " + nom)
    somme, graines = None, cfg["graines"].split()
    for graine in graines:
        t0 = time.time()
        if morceaux[0] == "separes":
            a, b = entraine([0], 0, False, reg, int(graine)), entraine([1, 2], 0, False, reg, int(graine))
            P, D, pas, sur = a[0] + b[0], None, a[2] + ", " + b[2], a[3] + b[3]
        else:
            P, D, pas, sur = entraine([0, 1, 2], w if dec else 0, tous, reg, int(graine))
        t = ""
        if D is not None:
            rms = np.sqrt((((D - X) ** 2) * M).sum(axis=2) / M.sum(axis=2)) / ((X * M).sum(axis=2) / M.sum(axis=2))
            t = "%.2f / %.2f %%" % tuple(100 * np.median(rms[test], axis=0))
        dz = bilan(nom, graine, P, "%+7.3f    %-26s %s   (%.0f s)" % (sur, pas, t, time.time() - t0))
        if D is not None:
            garde = (nom, D, rms, dz)
        somme = P if somme is None else [x + y for x, y in zip(somme, P)]
    if len(graines) > 1:
        bilan(nom, "moyenne", [x / len(graines) for x in somme], "")

# ── Controle par le decodeur (dernier essai) ─────────────────────────────────
if garde is None:
    raise SystemExit
nom, D, rms, dz = garde
ecrit("\n=== Controle par le decodeur : %s ===" % nom)
r = rms[test].max(axis=1)
q = np.percentile(r, [50, 90, 99, 99.9])
ecrit("Le plus mauvais des deux ecarts, par evenement : mediane %.2f %%, 90 %% sous %.2f, 99 %% sous %.2f, 99.9 %% sous %.2f" % tuple(100 * q))
ecrit("Z exact selon cet ecart :  " + "   ".join("%s : %.1f %%" % (t, 100 * (dz[m] == 0).mean()) for t, m in (
      ("moitie la mieux decodee", r <= q[0]), ("50-90 %", (r > q[0]) & (r <= q[1])), ("90-99 %", (r > q[1]) & (r <= q[2])), ("1 % le pire", r > q[2]))))
ecrit("\nProfil decode / profil - 1 (%), fragment 1, selon la distance a la fin de trace : mediane (dispersion a 68 %)")
dist = R[:, 0][:, None] - delta * np.arange(PAD)
bornes = [(0.2, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 6.0)]
ecrit("  Z1      evts " + "".join("   %4.1f-%.1f cm   " % b for b in bornes))
for z in range(34, 52, 2):
    m = np.zeros(N, dtype=bool)
    m[test] = Z[test, 0] == z
    if m.sum() < 200:
        continue
    t = "  %2d  %8d " % (z, m.sum())
    for a, b in bornes:
        s = (dist[m] >= a) & (dist[m] < b) & M[m, 0] & (X[m, 0] > 0)
        e = 100 * (D[m, 0][s] / X[m, 0][s] - 1)
        t += "  %+5.2f (%5.2f)  " % (np.median(e), 0.5 * np.diff(np.percentile(e, [16, 84]))[0]) if s.sum() > 100 else "        -       "
    ecrit(t)
ecrit("\nResultats : " + cfg["sortie_txt"])
