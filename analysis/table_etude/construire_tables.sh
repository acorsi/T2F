#!/bin/bash
# construire_tables.sh : chaine complete de construction des tables de generation de profils
#
#   usage (depuis le dossier table_profil) :  ./construire_tables.sh tables.cfg
#
# Un seul .cfg pour toute la chaine (cles C++ et Python). Etapes :
#   1. etude_residu, etape 9  : profils moyens mesures, fins, couverture (reserve exclue)      -> output_dir/etape9
#   2. py/etude_tables.py     : modele analytique des tables de perte d'energie (LG, SRIM, G4) -> output_dir/etape9
#   3. py/etude_trace11.py    : lois en Z, profils moyens prolonges (hybride), Z hors bornes    -> output_dir/etape9
#   4. etude_residu, etape 11 : tables de generation                                            -> output_dir/tables
#   5. copie des fichiers de construction dans output_dir/tables, compression des donneurs
# Chaque etape verifie que ses entrees existent ; la chaine s'arrete a la premiere erreur.
# Journal complet : output_dir/construire_tables.log ; version du code (git, suffixe -dirty si non commite) :
# output_dir/tables/version_code.txt

set -e

if [ $# -ne 1 ] || [ ! -f "$1" ]; then
    echo "usage : ./construire_tables.sh tables.cfg"
    exit 1
fi
CFG="$1"
ICI="$(cd "$(dirname "$0")" && pwd)"
BIN="$ICI/build/etude_residu"
PY="$ICI/py"

cle() {   # valeur d'une cle du cfg (premiere occurrence, commentaire retire)
    grep -E "^[[:space:]]*$1[[:space:]]*=" "$CFG" | head -1 | sed -E 's/^[^=]*=[[:space:]]*//; s/[[:space:]]*#.*$//; s/[[:space:]]+$//'
}
exige() {   # fichier requis
    if [ ! -f "$1" ]; then echo "[construire_tables] ERREUR : fichier absent : $1"; exit 1; fi
}
etape() {   # etape NOM MOTIF commande... : journal propre a l'etape, arret si la commande echoue, lignes utiles affichees
    local nom="$1" motif="$2"; shift 2
    local j="$OUT/log_$nom.txt"
    if ! "$@" > "$j" 2>&1; then
        cat "$j" >> "$LOG"
        echo "[construire_tables] ERREUR a l'etape $nom ; fin du journal ($j) :"
        tail -20 "$j"
        exit 1
    fi
    cat "$j" >> "$LOG"
    grep -E "$motif" "$j" || true
}

OUT="$(cle output_dir)"
[ -n "$OUT" ] || { echo "[construire_tables] ERREUR : output_dir absent du cfg"; exit 1; }
for k in reserve prolongement_mu z_hors ingredients_hors dedx_dir dedx_jeux prolongement; do
    [ -n "$(cle $k)" ] || { echo "[construire_tables] ERREUR : cle $k absente du cfg"; exit 1; }
done
[ "$(cle reserve)" = "1" ] || { echo "[construire_tables] ERREUR : reserve = 1 requis"; exit 1; }
E9="$OUT/etape9"
[ "$(cle prolongement_mu)" = "$E9/prolongement_etiquetes.txt" ] || \
    { echo "[construire_tables] ERREUR : prolongement_mu doit valoir $E9/prolongement_etiquetes.txt"; exit 1; }
[ "$(cle ingredients_hors)" = "$E9/ingredients_hors.txt" ] || \
    { echo "[construire_tables] ERREUR : ingredients_hors doit valoir $E9/ingredients_hors.txt"; exit 1; }
exige "$BIN"

mkdir -p "$OUT"
LOG="$OUT/construire_tables.log"
: > "$LOG"
echo "[construire_tables] cfg $CFG ; sorties $OUT ; journal $LOG"
echo "[construire_tables] $(date) ; version du code : $(git -C "$ICI" describe --always --dirty 2>/dev/null || echo inconnue)" | tee -a "$LOG"

echo "[1/5] etude_residu, etape 9" | tee -a "$LOG"
rm -f "$E9/mu_eps.txt" "$E9/mu_fin.txt" "$E9/couverture.txt"
etape etape9 "\[etude_residu\] ancrage" "$BIN" "$CFG" etape=9
exige "$E9/mu_eps.txt"
exige "$E9/mu_fin.txt"
exige "$E9/couverture.txt"

echo "[2/5] py/etude_tables.py (pertes d'energie)" | tee -a "$LOG"
rm -f "$E9/tables_modele.txt"
etape pertes "ecrit" python3 "$PY/etude_tables.py" "$CFG"
exige "$E9/tables_modele.txt"

echo "[3/5] py/etude_trace11.py (lois en Z, prolongement, Z hors)" | tee -a "$LOG"
rm -f "$E9/prolongement_etiquetes.txt" "$E9/ingredients_hors.txt"
etape lois_z "ingredients\] ecrit|ATTENTION| hors " python3 "$PY/etude_trace11.py" "$CFG"
exige "$E9/prolongement_etiquetes.txt"
exige "$E9/ingredients_hors.txt"

echo "[4/5] etude_residu, etape 11 (tables)" | tee -a "$LOG"
T="$OUT/tables"
rm -f "$T"/*.txt "$T"/*.txt.gz
etape tables "\[etude_residu\] ancrage|prolongement_mu|\[caches\] Z|\[tables\]" "$BIN" "$CFG" etape=11
for f in parametres.txt profils_moyens.txt norm_vertex.txt cellules.txt fin_groupes.txt donneurs.txt; do exige "$T/$f"; done

echo "[5/5] copies et compression" | tee -a "$LOG"
cp "$CFG" "$T/tables.cfg"
cp "$E9/tables_modele.txt" "$T/modele_pertes.txt"
cp "$E9/prolongement_etiquetes.txt" "$T/prolongement_etiquetes.txt"
cp "$E9/ingredients_hors.txt" "$T/ingredients_hors.txt"
git -C "$ICI" describe --always --dirty --abbrev=40 > "$T/version_code.txt" 2>/dev/null || echo inconnue > "$T/version_code.txt"
# fichiers du garde-fou (construction, pas generation) : avec les fichiers intermediaires
for f in aberrants.txt gardefou_chi2.txt; do [ -f "$T/$f" ] && mv -f "$T/$f" "$E9/tables_$f"; done
gzip -f "$T/donneurs.txt"
chmod 644 "$T"/*
ls -l "$T" | tee -a "$LOG"
echo "[construire_tables] termine : $T" | tee -a "$LOG"
