"""
merge_prod.py : assemble les tranches de prod_refine.py en un seul HDF5.

Usage : python3 merge_prod.py DOSSIER [--out fichier.h5] [--partial]

Lit toutes les tranches DOSSIER/slices/s_*_prod.h5, issues d'un ou de plusieurs fichiers de drift. Il n'y a ni nombre
d'evenements ni taille de tranche a donner : chaque tranche contient l'intervalle qu'elle a traite, en numeros globaux
(attributs first_event et last_event, evenements ecartes compris). Verifie avant d'ecrire :
  - les tranches se suivent, sans trou ni recouvrement, depuis l'evenement 0 ;
  - la derniere va jusqu'au bout du fichier de T2F (ou du fichier de drift, si T2F est inconnu) ;
  - version, reglages et configuration de drift sont les memes partout.
--partial : accepte un resultat incomplet (trous affiches) ; recouvrements et reglages differents restent des erreurs.

Sorties : DOSSIER/all_prod.h5 (ou --out) et le fichier _skipped.csv correspondant (evenements ecartes).
Si les tranches viennent de plusieurs fichiers de drift, event_index vaut event_id dans le fichier fusionne.
"""
import argparse
import glob
import os
import sys

import h5py

import prod_io

NEEDED = ["first_event", "last_event", "n_written", "n_skipped", "source_first", "source_last", "drift_md5"]
# attributs qui changent normalement d'une tranche a l'autre ; tous les autres doivent etre egaux
FREE = NEEDED[:6] + ["source", "start"]


def read_slices(files):
    """liste de (premier, dernier, chemin, attributs), triee par numero d'evenement"""
    out = []
    for fn in files:
        try:
            with h5py.File(fn, "r") as f:
                at = dict((k, f.attrs[k]) for k in f.attrs)
        except OSError as e:
            sys.exit("[merge] fichier illisible : %s (%s)" % (fn, e))
        miss = [k for k in NEEDED if k not in at]
        if miss:
            sys.exit("[merge] %s : attributs absents (%s) : fichier d'une ancienne version de prod_refine.py, a refaire "
                     "ou a fusionner avec l'ancien merge_prod.py" % (fn, ", ".join(miss)))
        first, last = int(at["first_event"]), int(at["last_event"])
        if int(at["n_written"]) + int(at["n_skipped"]) != last - first + 1:
            sys.exit("[merge] %s : %d ecrits + %d ecartes pour l'intervalle %d a %d"
                     % (fn, at["n_written"], at["n_skipped"], first, last))
        out.append((first, last, fn, at))
    out.sort(key=lambda s: s[0])
    return out


def check_same(slices):
    """arret si un reglage differe d'une tranche a l'autre"""
    ref = slices[0]
    for s in slices[1:]:
        for k in sorted(set(ref[3]) | set(s[3])):
            if k in FREE:
                continue
            a, b = ref[3].get(k), s[3].get(k)
            if a is None or b is None or a != b:
                sys.exit("[merge] reglage different : %s = %s dans %s, %s dans %s"
                         % (k, a, os.path.basename(ref[2]), b, os.path.basename(s[2])))


def find_holes(slices):
    """trous [(premier, dernier)] entre 0 et la fin attendue ; arret si deux tranches se recouvrent"""
    holes, nxt = [], 0
    prev = None
    for s in slices:
        if s[0] < nxt:
            sys.exit("[merge] recouvrement : %s (%d a %d) et %s (%d a %d)"
                     % (os.path.basename(prev[2]), prev[0], prev[1], os.path.basename(s[2]), s[0], s[1]))
        if s[0] > nxt:
            holes.append((nxt, s[0] - 1))
        nxt = s[1] + 1
        prev = s
    end = max(int(s[3]["source_last"]) + 1 for s in slices)
    if "n_events_input" in slices[0][3]:
        end = max(end, int(slices[0][3]["n_events_input"]))
    if nxt < end:
        holes.append((nxt, end - 1))
    return holes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dossier")
    p.add_argument("--out", default=None, help="fichier de sortie (defaut : DOSSIER/all_prod.h5)")
    p.add_argument("--partial", action="store_true", help="accepte un resultat incomplet")
    a = p.parse_args()

    files = sorted(glob.glob(os.path.join(a.dossier, "slices", "s_*_prod.h5")))
    if not files:
        sys.exit("[merge] aucune tranche s_*_prod.h5 dans %s" % os.path.join(a.dossier, "slices"))
    slices = read_slices(files)
    check_same(slices)
    holes = find_holes(slices)
    for h in holes[:20]:
        print("[merge] il manque les evenements %d a %d" % h)
    if len(holes) > 20:
        print("[merge] ... et %d autres trous" % (len(holes) - 20))
    if holes and not a.partial:
        sys.exit("[merge] resultat incomplet : relancer submit_prod.sh, ou ajouter --partial pour fusionner quand meme")

    out = a.out or os.path.join(a.dossier, "all_prod.h5")
    several = len(set(int(s[3]["source_first"]) for s in slices)) > 1
    ne = prod_io.merge_files(out + ".part", [s[2] for s in slices],
                             extra={"complete": 0 if holes else 1, "n_slices": len(slices)}, global_index=several)
    os.rename(out + ".part", out)

    sk = (out[:-3] if out.endswith(".h5") else out) + "_skipped.csv"
    n_sk = 0
    with open(sk, "w") as g:
        g.write("event,event_id,reason\n")
        for s in slices:
            with open(s[2][:-len("_prod.h5")] + "_skipped.csv") as h:
                h.readline()
                for line in h:
                    g.write(line)
                    n_sk += 1
    print("[merge] %d tranches, evenements %d a %d : %d ecrits dans %s, %d ecartes (%s)%s"
          % (len(slices), slices[0][0], slices[-1][1], ne, out, n_sk, sk, " ; INCOMPLET" if holes else ""))


if __name__ == "__main__":
    main()
