#!/usr/bin/env python3
# test_reference.py : verifie un assemblage sur les cas de reference
#
#   usage :  python3 py/test_reference.py <tables_dir> <cas_reference.jsonl>
#
# Pour chaque cas : les choix aleatoires (tirage) sont relus dans le fichier, l'assemblage (partie deterministe)
# est refait, et le profil obtenu est compare au profil attendu, noeud par noeud (ecart relatif maximal).
# Une autre implementation du generateur (celle d'Anna) se valide de la meme facon : meme entree, memes choix,
# meme profil a la precision numerique pres. Son tirage, avec son propre generateur aleatoire, se valide
# statistiquement (distributions de n, test adversarial).
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tables_profil import Tables, Entree


def main():
    if len(sys.argv) != 3:
        sys.exit("usage : python3 py/test_reference.py <tables_dir> <cas_reference.jsonl>")
    T = Tables(sys.argv[1])
    n_ok = n_ko = 0
    pire = 0.0
    with open(sys.argv[2]) as f:
        for l in f:
            c = json.loads(l)
            e = Entree(c["Z"], c["A"], c["KE"], c["u"])
            a = T.assemblage(e, c["choix"])
            attendu = np.array(c["q"])
            if isinstance(a, int) or a[0].size != attendu.size or a[1] != c["flags"]:
                n_ko += 1
                print("[test_reference] cas %d : ECHEC (%s)" % (c["id"], "code %d" % a if isinstance(a, int) else
                                                                "n %d / %d, flags %d / %d" %
                                                                (a[0].size, attendu.size, a[1], c["flags"])))
                continue
            ecart = float(np.max(np.abs(a[0] - attendu) / np.maximum(np.abs(attendu), 1.0)))
            pire = max(pire, ecart)
            if ecart < 1e-9:
                n_ok += 1
            else:
                n_ko += 1
                print("[test_reference] cas %d : ecart relatif maximal %.3e" % (c["id"], ecart))
    print("[test_reference] %d cas identiques, %d differents ; ecart relatif maximal %.3e" % (n_ok, n_ko, pire))
    sys.exit(1 if n_ko else 0)


if __name__ == "__main__":
    main()
