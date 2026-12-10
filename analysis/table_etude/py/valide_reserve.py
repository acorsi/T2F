#!/usr/bin/env python3
# valide_reserve.py : validation des tables sur la reserve (fragments jamais utilises pour construire les tables)
#
#   usage :  python3 py/valide_reserve.py valide.cfg
#
# Pour chaque fragment de la reserve (reserve.txt, etude_residu etape 11 avec reserve = 2), le generateur recoit
# les memes entrees que celles qu'aura la production : Z, A, KE = A x KE/A (KE/A = W Q / A, energie apparente) et une
# direction u reconstruite depuis l'inclinaison et psi. Les profils generes sont compares aux profils reels par le
# test adversarial (py/etude_adverse.py), une passe par graine, avec les groupes vertex prolonge, Z extrapole et repli.
#
# Cles du .cfg :
#   tables_dir   dossier des tables
#   reserve      fichier reserve.txt
#   sortie_dir   dossier de sortie (un sous-dossier s<graine> par graine)
#   seeds        graines, separees par des virgules (defaut 12345)
#   essais       tirages au plus par noyau (defaut 5)
import math
import os
import subprocess
import sys
import time

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from tables_profil import Tables, Entree
from gen_profil import lire_cfg, bilan


def lire_reserve(path):
    meta, qs = [], []
    with open(path) as f:
        for l in f:
            if l.startswith("#"):
                continue
            t = l.split()
            if not t:
                continue
            n = int(t[7])
            meta.append([float(x) for x in t[:9]])
            qs.append(np.array(t[9:9 + n], dtype=float))
    return np.array(meta), qs


def main():
    if len(sys.argv) != 2:
        sys.exit("usage : python3 py/valide_reserve.py valide.cfg")
    cfg = lire_cfg(sys.argv[1])
    g = lambda k, d=None: cfg[k].split()[0] if k in cfg else d
    T = Tables(g("tables_dir"))
    meta, qs = lire_reserve(g("reserve"))
    seeds = [int(float(s)) for s in cfg.get("seeds", "12345").split(",") if s.strip()]
    essais = int(g("essais", "5"))
    print("[valide] reserve %s : %d fragments ; graines %s" % (g("reserve"), len(qs), seeds))
    # entrees du generateur : Z, A, KE, u (depuis incl et psi : |u_x|, |u_y|, |u_z| suffisent)
    E = []
    for r in meta:
        incl, psi = math.radians(r[3]), math.radians(r[4])
        u = [math.cos(incl) * math.sin(psi), math.cos(incl) * math.cos(psi), math.sin(incl)]
        E.append(Entree(int(r[1]), int(r[2]), r[5] * r[2], u))
    for seed in seeds:
        base = os.path.join(g("sortie_dir"), "s%d" % seed)
        dr, dg = os.path.join(base, "etape5", "reel_pair"), os.path.join(base, "etape5", "genere_tables")
        os.makedirs(dr, exist_ok=True)
        os.makedirs(dg, exist_ok=True)
        with open(os.path.join(dr, "profils.txt"), "w") as f:
            f.write("# reserve : profils reels ; cible Z A incl Q n rallonge q...\n")
            for i, (r, q) in enumerate(zip(meta, qs)):
                f.write("%d %d %d %.4f %.6e %d %d %s\n" % (i, r[1], r[2], r[3], r[6], q.size, r[8],
                                                           " ".join("%.6e" % v for v in q)))
        rng = np.random.default_rng(seed)
        codes = np.zeros(len(E), dtype=int)
        flags = np.zeros(len(E), dtype=int)
        n_r, n_g = [], []
        t0 = time.time()
        with open(os.path.join(dg, "profils.txt"), "w") as fp, open(os.path.join(dg, "flags.txt"), "w") as ff:
            fp.write("# profils generes (tables) : cible Z A incl Q n rallonge q...\n")
            ff.write("# id code flags essais\n")
            for i, e in enumerate(E):
                q, fl, c, k = T.generer(e, rng, essais)
                if q is None:
                    codes[i] = fl
                    ff.write("%d %d 0 %d\n" % (i, fl, k))
                    continue
                flags[i] = fl
                r = meta[i]
                fp.write("%d %d %d %.4f %.6e %d %d %s\n" % (i, e.Z, e.A, r[3], r[6], q.size, c["rallonge"],
                                                            " ".join("%.6e" % v for v in q)))
                ff.write("%d 0 %d %d\n" % (i, fl, k))
                n_r.append(int(r[7]))
                n_g.append(q.size)
        lignes = bilan(codes, flags, len(E))
        n_r, n_g = np.array(n_r), np.array(n_g)
        lignes.append("n reel   moyenne %.3f ecart-type %.3f ; n genere moyenne %.3f ecart-type %.3f" %
                      (n_r.mean(), n_r.std(), n_g.mean(), n_g.std()))
        with open(os.path.join(dg, "bilan.txt"), "w") as f:
            f.write("\n".join(lignes) + "\n")
        print("[valide] graine %d : %d noyaux en %.0f s" % (seed, len(E), time.time() - t0))
        for l in lignes:
            print("[valide]   " + l)
        pc = os.path.join(base, "adverse.cfg")
        with open(pc, "w") as f:
            f.write("output_dir = %s\nincl_bornes = %s\nseed = %d\nW_eV = %s\n" %
                    (base, ", ".join("%g" % v for v in T.ei), seed, T.p["W_eV"]))
        subprocess.run([sys.executable, os.path.join(ICI, "etude_adverse.py"), pc], check=True)


if __name__ == "__main__":
    main()
