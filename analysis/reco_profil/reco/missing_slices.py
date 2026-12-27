"""
missing_slices.py : tranches qui restent a calculer pour un fichier de drift (appele par slurm/submit_prod.sh).

Usage : python3 missing_slices.py FICHIER.h5 DOSSIER_SORTIE SLICE [N_EVENEMENTS]
Affiche une ligne :  PREMIER NOMBRE_DE_TRANCHES LISTE     (LISTE : numeros separes par des virgules, "-" si aucune)
PREMIER = numero global du premier evenement du fichier. La tranche k traite les evenements k SLICE a (k + 1) SLICE - 1 du
fichier, et s'appelle s_<numero global de son premier evenement>_prod.h5.
Arret si une tranche presente ne correspond pas a ce decoupage (SLICE change entre deux soumissions).
"""
import os
import sys

import h5py

import prod_io


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    h5, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with h5py.File(h5, "r") as f:
        first, last, _ = prod_io.source_range(f)
    n = last - first + 1
    if len(sys.argv) == 5:
        n = min(n, int(sys.argv[4]))
    d = os.path.join(out, "slices")
    done = set()
    for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not (name.startswith("s_") and name.endswith("_prod.h5")):
            continue
        with h5py.File(os.path.join(d, name), "r") as f:
            if "first_event" not in f.attrs:
                sys.exit("%s : ancienne version de prod_refine.py ; utiliser un autre dossier de sortie" % name)
            a, b = int(f.attrs["first_event"]), int(f.attrs["last_event"])
        if a < first or a > last:
            continue                                   # tranche d'un autre fichier de drift
        k, r = divmod(a - first, size)
        if r != 0 or b != min(a + size - 1, last):
            sys.exit("%s contient les evenements %d a %d : decoupage different de SLICE = %d (reprendre le SLICE "
                     "d'origine ou un autre dossier)" % (name, a, b, size))
        done.add(k)
    nt = (n + size - 1) // size
    miss = [str(k) for k in range(nt) if k not in done]
    print("%d %d %s" % (first, nt, ",".join(miss) if miss else "-"))


if __name__ == "__main__":
    main()
