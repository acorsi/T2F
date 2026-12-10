#!/usr/bin/env python3
# gen_profil.py : generation de profils a partir des tables (generateur de reference)
#
#   usage :  python3 py/gen_profil.py gen.cfg
#
# Cles du .cfg :
#   tables_dir     dossier des tables (etude_residu, etape 11 : tables/tables)
#   entrees        fichier d'entrees : une ligne par noyau, Z A KE(MeV) ux uy uz (repere du detecteur)
#   sortie_dir     dossier de sortie
#   seed           graine (defaut 12345)
#   essais         tirages au plus par noyau quand un choix aleatoire echoue (defaut 5)
#   n_reference    nombre de cas de reference ecrits (defaut 0) : entrees, choix et profil attendu
#   n_max          noyaux traites au plus (0 = tous)
# Sorties (sortie_dir) :
#   profils.txt          id Z A incl(deg) Q(e-) n rallonge q_0 .. q_{n-1}   (profils generes ; meme format que
#                        les profils.txt de etude_residu, lisible par etude_adverse.py)
#   flags.txt            id code flags essais   (code 0 = genere ; sinon code de refus, voir tables_profil.REFUS ;
#                        flags : 1 cellule plus courte, 2 segment dans le corps, 4 vertex prolonge, 8 Z extrapole)
#   bilan.txt            bilan par code de refus et par flag
#   cas_reference.jsonl  (si n_reference > 0) une ligne JSON par cas : entree, choix, profil attendu
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tables_profil import (Tables, REFUS, choix_json, lire_entrees, F_REPLI_CELLULE, F_REPLI_CORPS,
                           F_VERTEX_PROLONGE, F_Z_EXTRAPOLE)


def lire_cfg(path):
    cfg = {}
    with open(path) as f:
        for l in f:
            s = l.split("#", 1)[0].strip()
            if "=" in s:
                k, v = s.split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


def bilan(codes, flags, N):
    lignes = ["# bilan : %d noyaux" % N]
    ng = int(np.sum(codes == 0))
    lignes.append("generes                                      %9d  %8.4f %%" % (ng, 100.0 * ng / max(N, 1)))
    for c in sorted(REFUS):
        k = int(np.sum(codes == c))
        if k:
            lignes.append("refus %2d %-38s %9d  %8.4f %%" % (c, REFUS[c][0], k, 100.0 * k / max(N, 1)))
    g = flags[codes == 0]
    for bit, nom in ((F_REPLI_CELLULE, "repli : cellule plus courte"), (F_REPLI_CORPS, "repli : segment dans le corps"),
                     (F_VERTEX_PROLONGE, "vertex prolonge"), (F_Z_EXTRAPOLE, "Z extrapole")):
        k = int(np.sum((g & bit) != 0))
        lignes.append("flag %-40s %9d  %8.4f %% des generes" % (nom, k, 100.0 * k / max(ng, 1)))
    return lignes


def main():
    if len(sys.argv) != 2:
        sys.exit("usage : python3 py/gen_profil.py gen.cfg")
    cfg = lire_cfg(sys.argv[1])
    g = lambda k, d=None: cfg[k].split()[0] if k in cfg else d
    t0 = time.time()
    T = Tables(g("tables_dir"))
    print("[gen_profil] tables %s : %d Z, %d donneurs, %d cellules ; lues en %.1f s" %
          (g("tables_dir"), len(T.M), T.d_Z.size, len(T.celC), time.time() - t0))
    E = lire_entrees(g("entrees"))
    nmax = int(g("n_max", "0"))
    if nmax > 0:
        E = E[:nmax]
    seed, essais, nref = int(g("seed", "12345")), int(g("essais", "5")), int(g("n_reference", "0"))
    out = g("sortie_dir")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    codes = np.zeros(len(E), dtype=int)
    flags = np.zeros(len(E), dtype=int)
    t0 = time.time()
    fr = open(os.path.join(out, "cas_reference.jsonl"), "w") if nref > 0 else None
    pas_ref = max(1, len(E) // nref) if nref > 0 else 0
    nr = 0
    with open(os.path.join(out, "profils.txt"), "w") as fp, open(os.path.join(out, "flags.txt"), "w") as ff:
        fp.write("# profils generes : id Z A incl(deg) Q(e-) n rallonge q_0 .. q_{n-1} (e-/cm, noeud 0 au vertex)\n")
        ff.write("# id code flags essais\n")
        for i, e in enumerate(E):
            q, fl, c, k = T.generer(e, rng, essais)
            if q is None:
                codes[i] = fl
                ff.write("%d %d 0 %d\n" % (i, fl, k))
                continue
            flags[i] = fl
            incl = T.angles(e.u)[0]
            Q = e.KE * 1.0e6 / T.W
            fp.write("%d %d %d %.4f %.6e %d %d %s\n" % (i, e.Z, e.A, incl, Q, q.size, c["rallonge"],
                                                        " ".join("%.6e" % v for v in q)))
            ff.write("%d 0 %d %d\n" % (i, fl, k))
            if fr is not None and nr < nref and i % pas_ref == 0:
                fr.write(json.dumps(dict(id=i, Z=e.Z, A=e.A, KE=e.KE, u=e.u.tolist(), choix=choix_json(c),
                                         n=int(q.size), flags=int(fl), q=[float(v) for v in q])) + "\n")
                nr += 1
            if (i + 1) % 20000 == 0:
                print("[gen_profil] %d / %d (%.0f profils/s)" % (i + 1, len(E), (i + 1) / (time.time() - t0)))
    if fr is not None:
        fr.close()
    lignes = bilan(codes, flags, len(E))
    with open(os.path.join(out, "bilan.txt"), "w") as f:
        f.write("\n".join(lignes) + "\n")
    for l in lignes:
        print("[gen_profil] " + l)
    print("[gen_profil] %d noyaux en %.1f s ; sorties dans %s%s" %
          (len(E), time.time() - t0, out, (" ; %d cas de reference" % nr) if nr else ""))


if __name__ == "__main__":
    main()
