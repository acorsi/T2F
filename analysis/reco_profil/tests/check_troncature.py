#!/usr/bin/env python3
"""
check_troncature.py : controle d'une sortie de production (prod_refine 3, profils tronques en fin).

Usage :
    python3 tests/check_troncature.py mon_run_prod.h5

Verifie, pour chaque fragment :
  - prof_off coherent avec n_nodes (comme reco_file.cpp de table_profil) ;
  - n_grid = n_nodes + n_cut ;
  - dernier noeud sauve > 0 (pas de zero final) ;
  - aucun noeud <= 0 apres le maximum dans le profil sauve.
Affiche ensuite les distributions de n_cut, n_pos_cut et le nombre de end_pos10 non mesurables.
Code de sortie 1 si une verification echoue.
"""
import sys

import h5py
import numpy as np


def main():
    if len(sys.argv) != 2:
        sys.exit("usage : python3 check_troncature.py fichier_prod.h5")
    with h5py.File(sys.argv[1], "r") as f:
        ver = f.attrs.get("version", "")
        ver = ver.decode() if isinstance(ver, bytes) else str(ver)
        for k in ("n_grid", "n_cut", "n_pos_cut", "end_pos10", "end_pos25"):
            if k not in f:
                sys.exit("%s absent : fichier d'une version anterieure (version = %r)" % (k, ver))
        off = f["prof_off"][:]
        val = f["prof_val"][:]
        nn = f["n_nodes"][:]
        ng = f["n_grid"][:]
        nc = f["n_cut"][:]
        npc = f["n_pos_cut"][:]
        e10 = f["end_pos10"][:]
    n = len(nn)
    print("fichier : %s ; version : %s ; %d evenements, %d fragments" % (sys.argv[1], ver, n, 2 * n))
    bad = {"prof_off / n_nodes": 0, "n_grid != n_nodes + n_cut": 0, "dernier noeud <= 0": 0,
           "noeud <= 0 apres le maximum": 0, "profil vide": 0}
    for i in range(n):
        if off[i + 1] - off[i] != nn[i, 0] + nn[i, 1]:
            bad["prof_off / n_nodes"] += 1
            continue
        o = off[i]
        for k in range(2):
            if ng[i, k] != nn[i, k] + nc[i, k]:
                bad["n_grid != n_nodes + n_cut"] += 1
            v = val[o:o + nn[i, k]]
            o += nn[i, k]
            if len(v) == 0:
                bad["profil vide"] += 1
                continue
            if v[-1] <= 0.0:
                bad["dernier noeud <= 0"] += 1
            im = int(np.argmax(v))
            if (v[im + 1:] <= 0.0).any():
                bad["noeud <= 0 apres le maximum"] += 1
    ok = all(b == 0 for b in bad.values())
    for k, b in bad.items():
        print("  %-30s : %d %s" % (k, b, "" if b == 0 else "<-- ERREUR"))
    vals, cnt = np.unique(nc, return_counts=True)
    print("noeuds coupes par fragment : moyenne %.2f ; distribution %s"
          % (nc.mean(), dict(zip(vals.tolist(), cnt.tolist()))))
    print("fragments avec des noeuds > 0 coupes (artefacts) : %d / %d ; noeuds concernes : %d"
          % (int((npc > 0).sum()), npc.size, int(npc.sum())))
    print("end_pos10 non mesurable : %d fragment(s)" % int(np.isnan(e10).sum()))
    print("RESULTAT : %s" % ("OK" if ok else "ECHEC"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
