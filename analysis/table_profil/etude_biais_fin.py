#!/usr/bin/env python3
# etude_biais_fin.py : ecart relatif (%) du niveau moyen q/Q des derniers et premiers noeuds, genere contre reel
# (etude temporaire, a supprimer ensuite)
#
#   usage :  python3 etude_biais_fin.py etude_residu.cfg
#
# lit output_dir et exclure_rallonges dans le .cfg, puis output_dir/etape5[_sans_rallonges]/{reel_pair, genere_*}/
# profils.txt ; pour chaque variante : moyenne de q/Q au noeud fin-k (k = 0..7) et vertex+k (k = 0..3), generee /
# reelle - 1 (memes cibles)

import os
import sys

import numpy as np


def lire_cfg(path):
    cfg = {}
    with open(path) as f:
        for ligne in f:
            s = ligne.split("#", 1)[0].strip()
            if not s or "=" not in s:
                continue
            k, v = s.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def lire(p):
    out = {}
    with open(p) as f:
        for l in f:
            if l.startswith("#"):
                continue
            v = l.split()
            n = int(v[5])
            out[int(v[0])] = np.array(v[7:7 + n], float) / float(v[4])
    return out


def main():
    cfg = lire_cfg(sys.argv[1])
    sans_ral = int(cfg.get("exclure_rallonges", "0").split()[0]) == 1
    base = os.path.join(cfg["output_dir"], "etape5_sans_rallonges" if sans_ral else "etape5")
    R = lire(os.path.join(base, "reel_pair", "profils.txt"))
    for d in sorted(os.listdir(base)):
        p = os.path.join(base, d, "profils.txt")
        if not d.startswith("genere_") or not os.path.exists(p):
            continue
        G = lire(p)
        c = [k for k in G if k in R and len(G[k]) >= 8 and len(R[k]) >= 8]   # profils assez longs
        fin = ["fin-%d %+.2f%%" % (k, 100 * (np.mean([G[i][-1 - k] for i in c]) / np.mean([R[i][-1 - k] for i in c]) - 1))
               for k in range(8)]
        ver = ["vertex+%d %+.2f%%" % (k, 100 * (np.mean([G[i][k] for i in c]) / np.mean([R[i][k] for i in c]) - 1))
               for k in range(4)]
        print("[biais] %s (%d profils) : %s ; %s" % (d, len(c), " ".join(fin), " ".join(ver)))


if __name__ == "__main__":
    main()
