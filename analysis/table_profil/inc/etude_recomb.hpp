#pragma once
// etude_recomb.hpp (build_tables) : profil moyen prolonge, Z hors de l'ensemble etiquete, tables de generation
// (fonctions reprises sans changement de analysis/table_etude/inc/etude_recomb.hpp)

#include "etude_frag.hpp"
#include "etude_residus.hpp"

#include <map>
#include <string>
#include <vector>

// Z hors de l'ensemble etiquete (z_caches, rempli depuis z_hors a l'etape "tables") : ingredients extrapoles
// (fichier ingredients_caches = ingredients_hors, ecrit par py/etude_trace11.py) : profil moyen mu(x) (grille fine),
// moyenne et ecart-type du residu du corps par case (mres, sres = mb/mu et sb/mu fois mu), position mediane de fin
// (xfin_ext) ; les fragments de ces Z sont reancres (ancrage total avec ce mu) et leurs residus recalcules ; un Z sans
// fragment recoit A_moy de la droite A_moy(Z) des Z etiquetes. Ces Z ne sont ni donneurs, ni dans les statistiques.
bool z_cache(const EtudeParams& par, int Z);
void caches_preparer(std::vector<EtudeFrag>& F, std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par);

// profil moyen des Z etiquetes prolonge cote vertex au-dela de la zone definie (fichier prolongement_mu, ecrit par
// py/etude_trace11.py : profil mesure prolonge par la forme d'un Z plus leger ou des tables), raccord continu ; les
// fragments dont le vertex etait au-dela, ou dont le residu etait incomplet, sont reancres et leurs residus recalcules
void prolonger_mu(std::vector<EtudeFrag>& F, std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par);

// etape "tables" : tables de generation (dossier dir) : parametres.txt, profils_moyens.txt, norm_vertex.txt,
// cellules.txt, fin_groupes.txt, donneurs.txt ; reserve exclue (selection) ; tous les profils retenus des Z etiquetes
// sont donneurs
void etude_tables(std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                  const std::string& dir);
// etape "tables" avec reserve = 2 : reserve.txt (entrees du generateur et profil reel des fragments de la reserve)
void etude_reserve(const std::vector<EtudeFrag>& F, const EtudeParams& par, const std::string& dir);
