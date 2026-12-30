# calib_pads : inter-calibration des pads par les traces de fission

Trouve un coefficient k par pad tel que `charge corrigee = k x charge mesuree`, a un facteur commun pres.
Ne modifie ni drift ni reco_profil. N'utilise aucune grandeur vraie de la simulation.

## Lancer
    cd ~/T2F/analysis/calib_pads
    cmake -S . -B build && cmake --build build -j8
    cd build && ./calib_pads ../calib_pads.cfg
    python3 ../tools/plot_calib.py ../calib_test

## Fichiers lus
- drift : `/metadata`, `/pads`, `/event_id`, `/P/pid`, `/P/pnt`, `/P/pqn`
- reco_profil : `/event_id`, `/vertex`, `/u0`, `/u1`, `/chi2_prof`

## Methode
1. Charge d'un pad = somme de ses echantillons / aire de la reponse. Multipliee par un gain faux si `gains_faux = 1`.
2. Dans chaque evenement, le fragment de plus grande charge mesuree est la classe 0, l'autre la classe 1.
3. La geometrie reconstruite et la diffusion donnent la longueur de trace vue par chaque pad, a chaque distance l du vertex.
4. Charge predite = profil moyen de la classe x cette longueur. Le profil est ajuste, pas suppose.
5. Moindres carres sur tous les pads : k, les deux profils, et en option une correction par inclinaison et un attachement.
6. On recommence (`n_passes`) avec les nouveaux k. On ne garde un pad que si sa charge PREDITE depasse `charge_min` ;
   s'il n'est pas lu, il compte pour 0.

## Sorties
- `_k.txt` : un pad par ligne (k, erreur, gain faux, ecart). `calibre = 0` : k non fiable, mis a 1.
- `_profils.txt`, `_inclinaison.txt`

## Limites
- L'erreur prevue suppose les pads independants. La variation lente avec le rayon est moins bien connue que ce qu'elle
  indique, surtout avec `ajuste_inclinaison = 1`.
- Les gains faux sont appliques apres la reconstruction : leur effet sur la geometrie n'est pas teste ici.
- Pads carres seulement (n_rings = 0), reponse MINOS.
