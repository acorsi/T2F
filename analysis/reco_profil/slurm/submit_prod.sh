#!/bin/bash
# Usage : submit_prod.sh FICHIER.h5 DOSSIER_SORTIE [SLICE=300] [MAXPAR=100]
# Envoie un job array : une tache par tranche de SLICE evenements, MAXPAR taches simultanees au plus.
# Le nombre d'evenements est lu dans le h5 (variable d'environnement NEV : ne traiter que les NEV premiers).
# Relancer la meme commande ne recalcule que les tranches manquantes.
# Plusieurs fichiers de drift (tranches _000, _001...) : un appel par fichier, dans le MEME dossier de sortie.
# Le cfg du simulateur est reconstruit depuis le h5 (reco/cfg_from_h5.py) dans DOSSIER_SORTIE/drift_<premier>.cfg.
if [ $# -lt 2 ] || [ $# -gt 4 ]; then
    echo "Usage : $0 FICHIER.h5 DOSSIER_SORTIE [SLICE=300] [MAXPAR=100]"; exit 1
fi
H5=$(readlink -f $1); SLICE=${3:-300}; MAXPAR=${4:-100}
[ -f "$H5" ] || { echo "fichier introuvable : $1"; exit 1; }
if [ "$SLICE" -gt 5000 ]; then
    echo "SLICE = $SLICE : trop grand. Le 3e argument est maintenant la taille des tranches (le nombre d'evenements est lu dans le h5)."
    exit 1
fi
FB=$(cd "$(dirname "$0")/.." && pwd)
PYBIN=${PYBIN:-/opt/ohpc/pub/apps/anaconda/3.11/2023.09/bin}
PYLIB=${PYLIB:-/feynman/scratch/dphn/learn/lg211663/pylib}
mkdir -p $2/slices $2/logs
OUT=$(readlink -f $2)
export HDF5_USE_FILE_LOCKING=FALSE
# tranches manquantes : premier evenement global du fichier, nombre de tranches, liste
RES=$(PATH=$PYBIN:$PATH PYTHONPATH=$PYLIB python3 $FB/reco/missing_slices.py $H5 $OUT $SLICE ${NEV:-}) || { echo "arret : aucune tache soumise"; exit 1; }
read FIRST NT MISSING <<< "$RES"
if [ "$MISSING" = "-" ]; then echo "$(basename $H5) : toutes les tranches sont deja calculees ($NT)"; exit 0; fi
# cfg du simulateur : celui qui a produit CE h5
CFG=$OUT/drift_$(printf "%07d" $FIRST).cfg
PATH=$PYBIN:$PATH PYTHONPATH=$PYLIB python3 $FB/reco/cfg_from_h5.py $H5 $CFG || { echo "echec : cfg reconstruit depuis le h5"; exit 1; }
export PRARGS=${PRARGS:-}
NM=$(echo $MISSING | tr ',' '\n' | wc -l)
echo "$(basename $H5) : $NM tranche(s) a calculer sur $NT (SLICE=$SLICE, $MAXPAR simultanees), evenements a partir de $FIRST"
sbatch -p htc -N 1 -n 1 -c 1 --mem=4G -t 00:39:59 -J t2f_prod \
    --array=${MISSING}%${MAXPAR} -o $OUT/logs/task_%a_%A.log \
    --export=ALL,FB=$FB,H5=$H5,OUT=$OUT,CFG=$CFG,FIRST=$FIRST,SLICE=$SLICE,PYBIN=$PYBIN,PYLIB=$PYLIB \
    $FB/slurm/task_prod.sh
