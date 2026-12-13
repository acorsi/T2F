#!/usr/bin/env python3
"""
compare_prod.py : compare, evenement par evenement, les profils de deux fichiers de production (prod_refine.py),
par exemple la version d'origine et la fin en marche.

Les evenements sont associes par event_index (indice dans le fichier d'entree), pas par leur rang : les evenements
ecartes peuvent differer d'un fichier a l'autre. Seuls les evenements presents dans les deux fichiers sont parcourus.

Figure : fragment 0 en haut, fragment 1 en bas, en e-/cm (unite des fichiers). Deux representations (touche u) :
  par pas (defaut) : charge moyenne sur chaque pas [j delta, (j+1) delta] = integrale du profil sur le pas / delta, au
    centre du pas, pour A, B ET la verite (voxels repartis par recouvrement) : les trois courbes sont calculees de la
    meme facon, y compris pres de la fin (profil de B coupe en R) ; pas de bande d'incertitude ;
  aux noeuds : coefficients des chapeaux (bande = sigma non contraint) et verite moyennee sur chaque chapeau ; ATTENTION,
    pres de la fin, un profil coupe en R (B) n'est pas comparable a la verite moyennee sur le chapeau (le chapeau du dernier
    noeud deborde au-dela de la fin) : B y parait trop haut.
  fichier A (bleu)   : noeuds sauves, puis chute vers 0 au noeud suivant (troncature de fin de prod_refine 3 et 4) ;
  fichier B (orange) : idem, ou, si le fichier a R (fin en marche), profil coupe en R (q lineaire jusqu'a R, puis 0).
  Traits verticaux : end_pos10 de A (tirets bleus) et de B (tirets orange), R de B (pointilles rouges).
  Verite (noir), lue dans le .h5 de drift (--h5) : moyenne du dE vrai sur chaque chapeau, aux noeuds (comme
  view_profile.py --units ecm et refine_geom.truth_nodes), en e-/cm (dE / W / step_size_eff) ; trait noir : L_vrai (fin
  du dernier voxel avec dE > 0). Attribution H / L aux fragments 0 / 1 : directions vraies (/H, /L theta, phi) contre
  directions reconstruites du fichier B (u0, u1), comme truth_labels de prod_refine.py. Controle : event_id du .h5.
  Titre : event_index, event_id, labels de verite (Z, A, KE) si presents, chi2/ndl du profil, end_pos10, R +- sigma_R.

Touches : fleche droite / gauche : evenement suivant / precedent ; haut / bas : +10 / -10 ; debut / fin ;
          u : par pas <-> aux noeuds ; q : quitter.

Usage (depuis reco_profil) :
  python3 reco/compare_prod.py
  python3 reco/compare_prod.py reco_output/reco_pad5mm_200k.h5 reco_output/reco_pad5mm_new_fin_200k.h5 [--start 0]
          [--tri e10]      ordre : rang dans le fichier (defaut) ; e10 = plus grand |end_pos10 B - A| d'abord ;
                           chi2 = plus grand |chi2/ndl B - A| d'abord
          [--png fig.png]  ecrit la figure de l'evenement de depart et s'arrete (sans fenetre)
          [--h5 fichier]   .h5 de drift (defaut : ../drift/drift_output/<nom du fichier source enregistre dans B>) ;
          [--verite 0]     sans la verite
          [--affichage noeuds]  representation de depart (defaut : par pas)
"""
import argparse
import os
import sys

import h5py
import numpy as np


class Prod:
    """un fichier de production en memoire"""

    def __init__(self, path):
        with h5py.File(path, "r") as f:
            self.d = {k: f[k][()] for k in f.keys()}
            self.attrs = dict(f.attrs)
        self.path = path
        for k in ("event_index", "prof_off", "prof_val", "n_nodes"):
            if k not in self.d:
                sys.exit("[compare_prod] %s : champ %s absent (fichier de prod_refine.py ?)" % (path, k))
        if "delta" not in self.attrs:
            sys.exit("[compare_prod] %s : attribut delta absent" % path)
        self.delta = float(self.attrs["delta"])
        self.has_R = "R" in self.d
        self.row = dict((int(e), r) for r, e in enumerate(self.d["event_index"]))
        v = self.attrs.get("version", "?")
        self.version = v.decode() if isinstance(v, bytes) else str(v)

    def get(self, key, r, k=None, default=np.nan):
        if key not in self.d:
            return default
        x = self.d[key][r]
        return x if k is None else x[k]

    def nodes(self, r, k):
        """noeuds sauves du fragment k : (l, c, sigma)"""
        nn = self.d["n_nodes"][r]
        a = int(self.d["prof_off"][r]) + (int(nn[0]) if k == 1 else 0)
        n = int(nn[k])
        c = np.asarray(self.d["prof_val"][a:a + n], dtype=float)
        s = np.asarray(self.d["prof_sig"][a:a + n], dtype=float) if "prof_sig" in self.d else np.zeros(n)
        return self.delta * np.arange(n), c, s

    def curve(self, r, k):
        """trace du profil : (l, q) ; coupe en R si le fichier a R (fin en marche), sinon chute au noeud suivant"""
        l, c, s = self.nodes(r, k)
        if len(c) == 0:
            return np.zeros(0), np.zeros(0)
        R = self.get("R", r, k) if self.has_R else np.nan
        if np.isfinite(R):
            inside = l < R
            xs, qs = list(l[inside]), list(c[inside])
            j = int(np.count_nonzero(inside))
            if 0 < j < len(c):                    # valeur en R- : interpolation entre le dernier noeud avant R et le suivant
                t = (R - l[j - 1]) / (l[j] - l[j - 1])
                xs.append(R)
                qs.append(c[j - 1] + (c[j] - c[j - 1]) * t)
                end = R
            else:
                end = l[-1] if j == len(c) else R
            xs.append(end)
            qs.append(0.0)
            return np.array(xs), np.array(qs)
        # sans R : le noeud qui suit le dernier noeud sauve vaut 0 (troncature de fin)
        return np.append(l, l[-1] + self.delta), np.append(c, 0.0)


def bin_means(xs, qs, delta, nb):
    """charge moyenne (meme unite que qs) sur les pas [j delta, (j+1) delta], j < nb, de la courbe lineaire par
    morceaux (xs, qs) (xs croissant ; deux points de meme abscisse = chute verticale), nulle hors de [xs[0], xs[-1]]"""
    out = np.zeros(nb)
    for i in range(len(xs) - 1):
        x0, x1, q0, q1 = xs[i], xs[i + 1], qs[i], qs[i + 1]
        if x1 <= x0:
            continue
        for j in range(max(int(np.floor(x0 / delta)), 0), min(int(np.ceil(x1 / delta)), nb)):
            a, b = max(x0, j * delta), min(x1, (j + 1) * delta)
            if b <= a:
                continue
            qa = q0 + (q1 - q0) * (a - x0) / (x1 - x0)
            qb = q0 + (q1 - q0) * (b - x0) / (x1 - x0)
            out[j] += 0.5 * (qa + qb) * (b - a)
    return out / delta


def truth_bins(dE, W, step, delta, nb):
    """charge moyenne vraie (e-/cm) sur les pas : dE / W de chaque voxel [i step, (i+1) step] reparti par recouvrement"""
    out = np.zeros(nb)
    for i in np.nonzero(np.asarray(dE) > 0)[0]:
        lo, hi = i * step, (i + 1) * step
        for j in range(int(np.floor(lo / delta)), min(int(np.floor((hi - 1.0e-12) / delta)), nb - 1) + 1):
            ov = min(hi, (j + 1) * delta) - max(lo, j * delta)
            if ov > 0.0:
                out[j] += dE[i] / W * ov / step
    return out / delta


def truth_nodes(dE, W, step, delta, M):
    """valeur moyenne (e-/cm), ponderee par chaque chapeau, du profil vrai (copie de fit_profile.truth_nodes)"""
    q = np.asarray(dE, dtype=float) / W / step
    s = step * (np.arange(len(q)) + 0.5)
    out = np.zeros(M)
    for m in range(M):
        w = np.clip(1.0 - np.abs(s - m * delta) / delta, 0.0, None)
        norm = (0.5 if m == 0 else 1.0) * delta
        out[m] = (w * q).sum() * step / norm
    return out


class Truth:
    """verite de simulation (/H, /L) du .h5 de drift"""

    def __init__(self, path):
        self.f = h5py.File(path, "r")
        at = self.f["/metadata"].attrs
        self.W = float(at["W"])
        self.step = float(at["step_size_eff"])
        ax = at["emission_axis"]
        self.axis = ax.decode() if isinstance(ax, bytes) else str(ax)
        for g in ("H", "L"):
            for k in ("dE", "theta", "phi"):
                if "/%s/%s" % (g, k) not in self.f:
                    raise KeyError("/%s/%s absent" % (g, k))

    def direction(self, g, i):
        t, p = float(self.f["/%s/theta" % g][i]), float(self.f["/%s/phi" % g][i])
        ux = np.sin(t) * np.cos(p)
        if self.axis == "Y":
            uy, uz = np.cos(t), np.sin(t) * np.sin(p)
        else:
            uy, uz = np.sin(t) * np.sin(p), np.cos(t)
        return np.array([ux, uy, uz])

    def fragments(self, i, u_rec, delta):
        """par fragment reconstruit k : (nom H/L, l des noeuds, q vrai aux noeuds, L_vrai, cos(u_rec, u_vrai))"""
        uH, uL = self.direction("H", i), self.direction("L", i)
        direct = float(u_rec[0] @ uH + u_rec[1] @ uL) >= float(u_rec[0] @ uL + u_rec[1] @ uH)
        names = ["H", "L"] if direct else ["L", "H"]
        out = []
        for k, g in enumerate(names):
            dE = np.array(self.f["/%s/dE" % g][i], dtype=float)
            nz = np.nonzero(dE > 0)[0]
            Lv = self.step * (nz[-1] + 1) if len(nz) else np.nan
            M = int(np.ceil(Lv / delta)) + 2 if np.isfinite(Lv) else 2
            u = uH if g == "H" else uL
            out.append((g, delta * np.arange(M), truth_nodes(dE, self.W, self.step, delta, M), Lv, float(u_rec[k] @ u),
                        dE))
        return out

    def event_id(self, i):
        return int(self.f["/event_id"][i]) if "/event_id" in self.f else None


def labels(P, r, k):
    Z, A = P.get("frag_Z", r, k, -1), P.get("frag_A", r, k, -1)
    if Z is None or int(Z) < 0:
        return ""
    KE = P.get("frag_KE_true", r, k)
    return "  [Z=%d A=%d KE=%.1f MeV]" % (int(Z), int(A), float(KE)) if np.isfinite(KE) else "  [Z=%d A=%d]" % (int(Z), int(A))


def draw(fig, axs, PA, PB, ev, pos, n_common, order_name, TR=None, mode="pas"):
    ra, rb = PA.row[ev], PB.row[ev]
    tru, warn = None, ""
    if TR is not None:
        if "u0" in PB.d and "u1" in PB.d:
            try:
                tru = TR.fragments(ev, [PB.d["u0"][rb], PB.d["u1"][rb]], PB.delta)
            except Exception as e:                # un evenement illisible ne doit pas arreter le viewer
                warn = "   [verite illisible : %s]" % e
            eid = TR.event_id(ev)
            if eid is not None and "event_id" in PB.d and eid != int(PB.d["event_id"][rb]):
                warn += "   [ATTENTION : event_id du .h5 (%d) different de celui du fichier B (%d)]" % (
                    eid, int(PB.d["event_id"][rb]))
        else:
            warn = "   [verite : u0, u1 absents du fichier B]"
    for k in range(2):
        ax = axs[k]
        ax.clear()
        # nombre de pas affiches (par pas) : jusqu'a la plus longue des courbes et de la verite
        dlt = PB.delta
        xmax = max(PA.curve(ra, k)[0].max(initial=0.0), PB.curve(rb, k)[0].max(initial=0.0))
        if tru is not None and np.isfinite(tru[k][3]):
            xmax = max(xmax, tru[k][3])
        nb = int(np.ceil(xmax / dlt - 1.0e-9)) + 1
        xc = (np.arange(nb) + 0.5) * dlt
        for P, r, col, name in ((PA, ra, "C0", "A"), (PB, rb, "C1", "B")):
            l, c, s = P.nodes(r, k)
            x, q = P.curve(r, k)
            R = P.get("R", r, k) if P.has_R else np.nan
            if mode == "pas":
                ax.plot(xc, bin_means(x, q, dlt, nb), "o-", color=col, ms=3, lw=1.4,     # meme grille de pas pour tous
                        label="%s : %s" % (name, P.version))
            else:
                band = l < R if np.isfinite(R) else np.ones(len(l), dtype=bool)
                if band.any():
                    ax.fill_between(l[band], (c - s)[band], (c + s)[band], color=col, alpha=0.15)
                ax.plot(x, q, "-", color=col, lw=1.4, label="%s : %s" % (name, P.version))
                ax.plot(l[band], c[band], "o", color=col, ms=3)
            e10 = P.get("end_pos10", r, k)
            if np.isfinite(e10):
                ax.axvline(e10, color=col, ls="--", lw=1.0)
            if np.isfinite(R):
                ax.axvline(R, color="C3", ls=":", lw=1.2, label="R (%s)" % name)
        if tru is not None:
            g, lt, qt, Lv, cs, dE = tru[k]
            if mode == "pas":
                ax.plot(xc, truth_bins(dE, TR.W, TR.step, dlt, nb), "k.-", ms=3, lw=1.0, label="verite (%s)" % g)
            else:
                ax.plot(lt, qt, "k.-", ms=3, lw=1.0, label="verite (%s), moyenne sur les chapeaux" % g)
            if np.isfinite(Lv):
                ax.axvline(Lv, color="k", ls="-", lw=0.9)
        ax.axhline(0.0, color="0.7", lw=0.6)
        ax.set_xlabel("l (cm)")
        ax.set_ylabel("q moyen par pas de %.1f mm (e-/cm)" % (10.0 * dlt) if mode == "pas" else "q aux noeuds (e-/cm)")
        t = "fragment %d%s" % (k, labels(PB, rb, k) or labels(PA, ra, k))
        t += "\nA : end_pos10 %.3f cm" % PA.get("end_pos10", ra, k)
        t += "    B : end_pos10 %.3f cm" % PB.get("end_pos10", rb, k)
        if PB.has_R and np.isfinite(PB.get("R", rb, k)):
            t += ", R %.3f +- %.3f cm" % (PB.get("R", rb, k), PB.get("R_sig", rb, k))
        t += "    (B - A : %+.3f cm)" % (PB.get("end_pos10", rb, k) - PA.get("end_pos10", ra, k))
        if tru is not None and np.isfinite(tru[k][3]):
            Lv = tru[k][3]
            t += "\nverite %s : L_vrai %.3f cm ; end_pos10 - L_vrai : A %+.3f, B %+.3f" % (
                tru[k][0], Lv, PA.get("end_pos10", ra, k) - Lv, PB.get("end_pos10", rb, k) - Lv)
            if PB.has_R and np.isfinite(PB.get("R", rb, k)):
                t += ", R %+.3f" % (PB.get("R", rb, k) - Lv)
            if tru[k][4] < 0.9:
                t += "  [attribution douteuse : cos %.2f]" % tru[k][4]
        ax.set_title(t, fontsize=9)
        if k == 0:
            ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("event_index %d (event_id %d)   [%d / %d, ordre : %s]    chi2/ndl profil : A %.3f   B %.3f   "
                 "[affichage : %s, touche u]%s"
                 % (ev, int(PB.get("event_id", rb, None, -1)), pos + 1, n_common, order_name,
                    PA.get("chi2_prof", ra), PB.get("chi2_prof", rb),
                    "par pas" if mode == "pas" else "aux noeuds", warn), fontsize=10)
    fig.canvas.draw_idle()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fileA", nargs="?", default="reco_output/reco_pad5mm_200k.h5")
    p.add_argument("fileB", nargs="?", default="reco_output/reco_pad5mm_new_fin_200k.h5")
    p.add_argument("--start", type=int, default=0, help="rang de depart dans la liste parcourue")
    p.add_argument("--tri", choices=["rang", "e10", "chi2"], default="rang")
    p.add_argument("--png", type=str, default="", help="ecrit la figure de l'evenement de depart et s'arrete")
    p.add_argument("--h5", type=str, default="", help=".h5 de drift pour la verite (defaut : ../drift/drift_output/<source>)")
    p.add_argument("--verite", type=int, default=1, help="1 (defaut) = trace la verite ; 0 = sans")
    p.add_argument("--affichage", choices=["pas", "noeuds"], default="pas", help="representation de depart (touche u)")
    a = p.parse_args()

    import matplotlib
    if a.png:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PA, PB = Prod(a.fileA), Prod(a.fileB)
    common = sorted(set(PA.row) & set(PB.row))
    onlyA, onlyB = len(PA.row) - len(common), len(PB.row) - len(common)
    print("[compare_prod] A : %s (%s, %d evenements, delta %g cm)" % (a.fileA, PA.version, len(PA.row), PA.delta))
    print("[compare_prod] B : %s (%s, %d evenements, delta %g cm)" % (a.fileB, PB.version, len(PB.row), PB.delta))
    print("[compare_prod] communs : %d ; seulement dans A : %d ; seulement dans B : %d" % (len(common), onlyA, onlyB))
    if not common:
        sys.exit("[compare_prod] aucun evenement commun")
    if PA.delta != PB.delta:
        print("[compare_prod] delta different (A %g, B %g cm) : affichage par pas sur la grille de B (%g cm), "
              "aux noeuds chacun sur sa grille" % (PA.delta, PB.delta, PB.delta))

    ev = np.array(common)
    ra = np.array([PA.row[e] for e in common])
    rb = np.array([PB.row[e] for e in common])
    if a.tri == "e10":
        d = np.abs(PB.d["end_pos10"][rb] - PA.d["end_pos10"][ra])
        key = np.nan_to_num(d, nan=-1.0).max(axis=1)
        ev = ev[np.argsort(-key, kind="stable")]
    elif a.tri == "chi2" and "chi2_prof" in PA.d and "chi2_prof" in PB.d:
        key = np.abs(PB.d["chi2_prof"][rb] - PA.d["chi2_prof"][ra])
        ev = ev[np.argsort(-np.nan_to_num(key, nan=-1.0), kind="stable")]
    # resume global des fins
    de = PB.d["end_pos10"][rb] - PA.d["end_pos10"][ra]
    de = de[np.isfinite(de)]
    if len(de):
        print("[compare_prod] end_pos10 B - A (cm) : mediane %+.4f ; 68 %% de |ecart| %.4f ; 95 %% %.4f ; max %.4f"
              % (np.median(de), np.percentile(np.abs(de), 68), np.percentile(np.abs(de), 95), np.abs(de).max()))

    for k in ("keymap.back", "keymap.forward", "keymap.home", "keymap.quit"):
        try:
            plt.rcParams[k] = []                  # les fleches, debut et q servent a la navigation
        except KeyError:
            pass
    # verite : .h5 de drift
    TR = None
    if a.verite:
        path = a.h5
        if not path:
            src = PB.attrs.get("source", PA.attrs.get("source", ""))
            src = src.decode() if isinstance(src, bytes) else str(src)
            path = os.path.join("..", "drift", "drift_output", os.path.basename(src)) if src else ""
        if not path or not os.path.isfile(path):
            print("[compare_prod] verite non tracee : fichier introuvable (%s) ; le donner avec --h5" % (path or "?"))
        else:
            try:
                TR = Truth(path)
                print("[compare_prod] verite : %s (W %g, step_size_eff %g cm)" % (path, TR.W, TR.step))
            except Exception as e:
                print("[compare_prod] verite non tracee : %s : %s" % (path, e))

    st = {"pos": min(max(a.start, 0), len(ev) - 1), "mode": a.affichage}
    fig, axs = plt.subplots(2, 1, figsize=(11, 8.5))
    fig.subplots_adjust(hspace=0.6, top=0.86, bottom=0.07)
    draw(fig, axs, PA, PB, int(ev[st["pos"]]), st["pos"], len(ev), a.tri, TR, st["mode"])
    if a.png:
        fig.savefig(a.png, dpi=110)
        print("[compare_prod] figure : %s" % a.png)
        return

    steps = {"right": 1, "left": -1, "up": 10, "down": -10}

    def on_key(e):
        if e.key in steps:
            st["pos"] = min(max(st["pos"] + steps[e.key], 0), len(ev) - 1)
        elif e.key == "home":
            st["pos"] = 0
        elif e.key == "end":
            st["pos"] = len(ev) - 1
        elif e.key == "u":
            st["mode"] = "noeuds" if st["mode"] == "pas" else "pas"
        elif e.key == "q":
            plt.close(fig)
            return
        else:
            return
        draw(fig, axs, PA, PB, int(ev[st["pos"]]), st["pos"], len(ev), a.tri, TR, st["mode"])

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


if __name__ == "__main__":
    main()
