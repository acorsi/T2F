#!/usr/bin/env python3
# gef_entrees.py : fichier d'entrees du generateur (une ligne par noyau : Z A KE ux uy uz) depuis un fichier GEF
#
#   usage :  python3 py/gef_entrees.py gef_entrees.cfg
#
# Fichier GEF : Z1 A1 KE1 0 Z2 A2 KE2 0 nu1 nu2 angle (A apres emission des neutrons, KE en MeV, angle entre les
# fragments en rad). Directions comme py/etude_gef.py : axe de fission isotrope (fragment 1), fragment 2 a l'angle
# du fichier, azimut uniforme ; les deux fragments de chaque evenement sont ecrits (deux appels du generateur).
# Cles : gef_file, gef_n_max (evenements, 0 = tous), seed, sortie (fichier d'entrees ecrit).
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from etude_gef import lire_cfg, lire_gef, directions


def main():
    if len(sys.argv) != 2:
        sys.exit("usage : python3 py/gef_entrees.py gef_entrees.cfg")
    cfg = lire_cfg(sys.argv[1])
    g = lambda k, d=None: cfg[k].split()[0] if k in cfg else d
    d = lire_gef(g("gef_file"), int(g("gef_n_max", "0")))
    rng = np.random.default_rng(int(g("seed", "12345")))
    u1, u2 = directions(d.shape[0], d[:, 10], rng)
    with open(g("sortie"), "w") as f:
        f.write("# entrees du generateur depuis %s : Z A KE(MeV) ux uy uz ; fragments 1 et 2 de chaque evenement\n"
                % g("gef_file"))
        for i in range(d.shape[0]):
            for (z, a, ke), u in (((d[i, 0], d[i, 1], d[i, 2]), u1[i]), ((d[i, 4], d[i, 5], d[i, 6]), u2[i])):
                f.write("%d %d %.4f %.6f %.6f %.6f\n" % (z, a, ke, u[0], u[1], u[2]))
    print("[gef_entrees] %d evenements, %d noyaux ecrits dans %s" % (d.shape[0], 2 * d.shape[0], g("sortie")))


if __name__ == "__main__":
    main()
