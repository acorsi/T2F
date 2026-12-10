#!/usr/bin/env python3
# visu_generateur.py : fenetre de visualisation du generateur de profils
#
#   usage :  python3 py/visu_generateur.py visu.cfg
#
# On saisit Z, A, KE (MeV) et l'inclinaison (degres) ; chaque clic sur "Generer" produit un nouveau profil (nouveau
# tirage), trace avec le profil moyen des tables et quelques profils reels voisins pris dans la
# reserve (fragments jamais utilises pour construire les tables) : meme Z, meme tranche d'inclinaison, KE/A a moins
# de 0.03 MeV/u (fenetre elargie s'il en manque), A le plus proche d'abord. Abscisse : x = r/A (cm/u) dans le repere
# de l'ancrage total (profils de A differents superposables), ou distance en mm au vertex ou a la fin de trace.
# La direction est fabriquee depuis l'inclinaison : u = (0, cos i, sin i) (seules l'inclinaison et la coupure theta
# jouent dans la generation ; cette direction passe la coupure theta).
#
# Cles du .cfg :
#   tables_dir   dossier des tables (tables/generation)
#   reserve      fichier reserve.txt (build_tables ... etape=tables reserve=2)
#   seed         graine initiale (defaut 12345) ; modifiable dans la fenetre
import math
import os
import sys
import traceback

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, TextBox

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from tables_profil import (Tables, Entree, REFUS, F_REPLI_CELLULE, F_REPLI_CORPS, F_VERTEX_PROLONGE,
                           F_Z_EXTRAPOLE)
from gen_profil import lire_cfg
from valide_reserve import lire_reserve

N_MAX_REELS = 5
ABS_X, ABS_VERTEX, ABS_FIN = "x = r/A (cm/u)", "mm depuis le vertex", "mm depuis la fin"
COULEURS = ["tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown"]


class Visu(object):
    def __init__(self, cfg):
        g = lambda k, d=None: cfg[k].split()[0] if k in cfg else d
        print("[visu] lecture des tables %s ..." % g("tables_dir"))
        self.T = Tables(g("tables_dir"))
        self.meta, self.qs = lire_reserve(g("reserve"))
        print("[visu] reserve %s : %d profils reels" % (g("reserve"), len(self.qs)))
        self.tr_reserve = np.array([self.T.tranche(x) for x in self.meta[:, 3]])
        self.seed = int(g("seed", "12345"))
        self.rng = np.random.default_rng(self.seed)
        self.pas_mm = 10.0 * self.T.delta           # pas des noeuds le long de la trace (mm)

        self.fig = plt.figure(figsize=(14, 7.5))
        self.fig.canvas.manager.set_window_title("Generateur de profils")
        self.ax = self.fig.add_axes([0.35, 0.10, 0.62, 0.84])
        self.champs = {}
        y = 0.88
        for cle, lab, val in (("Z", "Z", "46"), ("A", "A", "116"), ("KE", "KE (MeV)", "105"),
                              ("incl", "inclinaison (deg)", "20"), ("seed", "graine", str(self.seed)),
                              ("nreel", "profils reels (0-5)", "3")):
            axb = self.fig.add_axes([0.13, y, 0.12, 0.045])
            self.champs[cle] = TextBox(axb, lab + " ", initial=val)
            y -= 0.065
        axr = self.fig.add_axes([0.03, y - 0.10, 0.22, 0.13])
        axr.set_title("abscisse", fontsize=9)
        self.radio = RadioButtons(axr, (ABS_X, ABS_VERTEX, ABS_FIN))
        self.radio.on_clicked(lambda lab: self.tracer())
        axg = self.fig.add_axes([0.03, y - 0.19, 0.22, 0.06])
        self.bouton = Button(axg, "Generer")
        self.bouton.on_clicked(lambda ev: self.generer())
        self.texte = self.fig.text(0.02, y - 0.23, "", fontsize=8.5, family="monospace", va="top")
        self.dernier = None
        self.n_clic = 0
        self.generer()

    def lire(self, cle, typ):
        try:
            return typ(float(self.champs[cle].text.strip()))
        except ValueError:
            raise ValueError("valeur invalide pour %s : '%s'" % (cle, self.champs[cle].text))

    def voisins(self, Z, A, keA, incl, nmax):
        """profils reels de la reserve : meme Z et meme tranche d'inclinaison ; KE/A a moins de 0.03 MeV/u de keA
        (fenetre doublee, jusqu'a 0.24, s'il en manque) ; tries par |A - A demande| puis |KE/A - keA|"""
        if nmax <= 0:
            return []
        ii = self.T.tranche(incl)
        if ii < 0:
            return []
        m = self.meta
        sel = np.nonzero((m[:, 1].astype(int) == Z) & (self.tr_reserve == ii))[0]
        if sel.size == 0:
            return []
        dk = np.abs(m[sel, 5] - keA)
        w = 0.03
        while np.sum(dk <= w) < nmax and w < 0.24:
            w *= 2.0
        sel, dk = sel[dk <= w], dk[dk <= w]
        if sel.size == 0:
            return []
        o = np.lexsort((dk, np.abs(m[sel, 2] - A)))
        return [int(sel[k]) for k in o[:nmax]]

    def generer(self):
        self.n_clic += 1
        try:
            self._generer()
        except Exception:
            traceback.print_exc()
            self.texte.set_text("ERREUR (voir le terminal)")
            self.fig.canvas.draw_idle()

    def _generer(self):
        try:
            Z, A, KE, incl = self.lire("Z", int), self.lire("A", int), self.lire("KE", float), self.lire("incl", float)
            seed, nreel = self.lire("seed", int), max(0, min(N_MAX_REELS, self.lire("nreel", int)))
        except ValueError as ex:
            self.texte.set_text(str(ex))
            self.fig.canvas.draw_idle()
            return
        if seed != self.seed:                       # nouvelle graine saisie : on repart de cette graine
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        i = math.radians(incl)
        e = Entree(Z, A, KE, [0.0, math.cos(i), math.sin(i)])
        q, fl, c, k = self.T.generer(e, self.rng)
        mu = None
        if q is not None:
            m = self.T.M[Z]
            mu = np.array([self.T.mu_et_case(m, c["x0"] - j * self.T.delta / A)[0] for j in range(q.size)])
        self.dernier = dict(e=e, incl=incl, q=q, code=fl, choix=c, essais=k, mu=mu,
                            voisins=self.voisins(Z, A, KE / A, incl, nreel))
        self.tracer()

    def tracer(self):
        d = self.dernier
        if d is None:
            return
        ax = self.ax
        ax.clear()
        mode = self.radio.value_selected
        e, q = d["e"], d["q"]
        T = self.T
        m = T.M.get(e.Z)

        def absc(n, A, Q):
            """abscisses des n noeuds : x = r/A dans le repere de l'ancrage total (vertex ancre avec le profil moyen
            des tables du Z et la charge Q, comme le generateur), ou distance en mm au vertex ou a la fin"""
            if mode == ABS_X:
                x0 = T._x_integrale(m, Q / A) - m["x_ref"]
                return x0 - np.arange(n) * T.delta / A
            j = np.arange(n) * self.pas_mm
            return j - j[-1] if mode == ABS_FIN else j

        xs = []                                     # abscisses tracees (plage du profil moyen en x)

        lignes = ["Z %d  A %d  KE %.1f MeV  KE/A %.4f MeV/u" % (e.Z, e.A, e.KE, e.KE / e.A),
                  "inclinaison %.1f deg (tranche %d)" % (d["incl"], self.T.tranche(d["incl"]))]
        if q is None:
            lignes.append("REFUS code %d : %s" % (d["code"], REFUS[d["code"]][0]))
            if d["essais"]:
                lignes.append("(%d tirages)" % d["essais"])
        else:
            if mode != ABS_X:
                ax.plot(absc(q.size, e.A, e.KE * 1.0e6 / T.W), d["mu"], ls="--", lw=1.2, color="0.35",
                        label="profil moyen des tables")
            c, fl = d["choix"], d["code"]
            nf = [nom for bit, nom in ((F_VERTEX_PROLONGE, "vertex prolonge"), (F_Z_EXTRAPOLE, "Z extrapole"),
                                       (F_REPLI_CELLULE, "repli cellule"), (F_REPLI_CORPS, "repli corps"))
                  if fl & bit]
            lignes += ["genere : n %d  rallonge %d  segments %d" % (q.size, c["rallonge"], len(c["deb"])),
                       "flags : %s" % (", ".join(nf) if nf else "aucun"),
                       "Q %.4e e-" % (e.KE * 1.0e6 / self.T.W)]
        lignes.append("")
        if d["voisins"]:
            lignes.append("reels voisins (reserve) :")
            a_reels = [int(self.meta[iv, 2]) for iv in d["voisins"]]
            if e.A not in a_reels:
                ap = min(a_reels, key=lambda a: abs(a - e.A))
                lignes.append(" (A %d absent : A le plus proche %d)" % (e.A, ap))
            for k, iv in enumerate(d["voisins"]):
                r, qr = self.meta[iv], self.qs[iv]
                xr = absc(qr.size, r[2], r[6])
                xs.append(xr)
                ax.plot(xr, qr, lw=0.9, color=COULEURS[k], alpha=0.9,
                        label="reel %d : A %d, KE/A %.3f, incl %.0f" % (k + 1, r[2], r[5], r[3]))
                lignes.append(" %d : A %3d  KE/A %.4f  incl %4.1f  n %d" % (k + 1, r[2], r[5], r[3], qr.size))
        else:
            lignes.append("aucun reel voisin dans la reserve")
            lignes.append("(meme Z et meme tranche)")
        if q is not None:
            xg = absc(q.size, e.A, e.KE * 1.0e6 / T.W)
            xs.append(xg)
            ax.plot(xg, q, lw=2.4, color="tab:red", label="genere")
        if mode == ABS_X and m is not None and xs:
            # profil moyen des tables en continu sur la plage des profils traces
            xmin, xmax = min(v.min() for v in xs), max(v.max() for v in xs)
            k = np.isfinite(m["muf"]) & (m["xf"] >= xmin - 0.02 * (xmax - xmin)) & (m["xf"] <= xmax)
            ax.plot(m["xf"][k], m["muf"][k], ls="--", lw=1.2, color="0.35", label="profil moyen des tables")
        if mode == ABS_X:
            ax.invert_xaxis()                       # vertex a gauche, fin a droite, comme en mm
        ax.set_xlabel({ABS_X: "x = r/A (cm/u), repere de l'ancrage total (x = 0 a eps_ref)",
                       ABS_VERTEX: "distance au vertex (mm)", ABS_FIN: "distance a la fin de trace (mm)"}[mode])
        ax.set_ylabel("charge par unite de longueur q (e- / cm)")
        ax.set_title("Z %d, A %d, KE %.1f MeV, inclinaison %.1f deg" % (e.Z, e.A, e.KE, d["incl"]))
        ax.grid(alpha=0.3)
        if ax.get_lines():
            ax.legend(fontsize=8, loc="lower left")    # coin vide : les profils sont hauts au vertex, bas en fin
        self.texte.set_text("\n".join(lignes))
        self.fig.canvas.draw_idle()


def main():
    if len(sys.argv) != 2:
        sys.exit("usage : python3 py/visu_generateur.py visu.cfg")
    # garder une reference a l'objet tant que la fenetre est ouverte : matplotlib ne garde que des references faibles
    # vers les widgets ; sans elle, le ramasse-miettes detruit boutons et selecteur au bout de quelques clics (la
    # fenetre ne reagit plus, les coches du selecteur disparaissent)
    visu = Visu(lire_cfg(sys.argv[1]))
    plt.show()
    del visu


if __name__ == "__main__":
    main()
