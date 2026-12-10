#pragma once

// ---------------------------------------------------------------------------
// etude_residu, etape 5 : test de la recombinaison de residus reels (ancrage total)
//   donneurs : fragments des evenements d'indice impair ; cibles : fragments des evenements d'indice pair.
//   Pour chaque cible (tranche d'inclinaison, longueur n, Z, rallonge) : candidats de meme tranche, meme n, meme
//   statut de rallonge de la reco (dL > 0) et
//   |Z_donneur - Z| <= dz, residu reduit e defini sur tous leurs noeuds ; dz = premiere valeur de don_dz_liste qui
//   donne au moins don_min candidats (sinon la derniere ; cible ecartee s'il y en a moins de don_k_max) ; on garde
//   les don_voisins candidats les plus proches en position de fin (mm le long de la trace, par rapport a la fin
//   mediane de leur Z, repere de l'ancrage total) ; moyenne de e sur ces voisins ;
//   variantes de poids (don_poids_liste) :
//     copie : e_gen = e d'un donneur tire au hasard parmi les voisins ;
//     signe, absnorm, exp2 : K donneurs distincts tires parmi les voisins, K tire uniformement dans
//       [don_k_min, don_k_max] ; e_gen = moyenne + somme_k alpha_k (e_k - moyenne), alpha_k = u_k / racine(somme u^2)
//       (somme alpha^2 = 1 a chaque tirage : moyenne et covariance des donneurs conservees) ; u gaussien (signe),
//       |gaussien| (absnorm), exponentiel au carre (exp2) ;
//     egal2 : K = 2, alpha = 1/racine(2) ; egal23 : K = 2 ou 3 au hasard, poids egaux 1/racine(K) ;
//   raccord_fin > 0 : les raccord_fin derniers noeuds sont ceux du donneur principal (plus gros |alpha|), corriges de
//     ce que le corps melange predit pour eux : e_fin = e1_fin + B (e_corps_gen - e1_corps), B = C_fc C_cc^-1,
//     covariances de e estimees sur tous les donneurs de la cellule (tranche, n) (C_cc regularisee, raccord_reg) ;
//     forme non gaussienne de la fin conservee, correlations fin-corps conservees ; avec fin_rapport, log r du
//     donneur principal seul ; cellule de moins de raccord_min donneurs : fin melangee ;
//   seg : profil coupe en segments depuis la fin (longueurs dans [seg_min, seg_max], cf. cfg), chaque segment copie
//     d'un donneur different (le segment de fin : donneur principal, dernier noeud par son rapport), de la fin vers
//     le vertex, chaque segment raccorde a tout ce qui est deja construit (meme formule que raccord_fin, covariance
//     de la cellule) ; diagnostic aux jonctions (console [jonctions]) et dir/genere_seg/jonctions.txt ;
//   cible_complete = 1 : generateur complet ; de la cible paire, seuls Z, A, Q (donc le vertex) et l'inclinaison
//     sont gardes ; n, position de fin et statut de rallonge tires (TirageFin, etude_fin.hpp), noeuds places depuis
//     le vertex, puis residus comme ci-dessous ; la memorisation compare le genere a sa classe et le reel a la sienne ;
//   q_gen = mu(x) + moyenne de la case + sigma de la case x e_gen (cases et mu du Z de la cible, positions de la
//   cible), valeurs negatives mises a 0, troncature de fin comme la reco (coupure au premier noeud <= 0 apres le
//   maximum, et tout ce qui suit), puis q_gen multiplie pour que sa charge vaille celle de la cible.
//   Chaque population ecrit aussi dir/<population>/fin_profils.txt (tranche, n final, n de la cible, rallonge,
//   dernier noeud / maximum).
//   Analyse de l'etape 3 (meme mu, memes cases) sur trois populations :
//     dir/reel_pair (cibles, profils reels), dir/genere_<variante> (cibles, profils generes, une par variante),
//     dir/reel_impair (donneurs reels, reference : deux echantillons reels independants).
//   Diversite (dir/genere_<variante>/diversite.txt et console) : somme alpha^3 (asymetrie conservee), alpha max,
//   correlation entre e_gen et le e du donneur de plus gros poids, utilisation des donneurs (total, comme donneur
//   principal), extrapolee a n_extrap profils generes.
// ---------------------------------------------------------------------------

#include "etude_frag.hpp"
#include "etude_residus.hpp"

#include <map>
#include <string>
#include <vector>

// residu normalise "corps" (r - moyenne corps de la case) / ecart-type corps, et pour les extrap_m0 premiers noeuds
// depuis le vertex : (z - h(m)) / g(m) par tranche ; ep vide si non calculable, ok = 1 si complet
void residu_norm_corps(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, const EtudeParams& par,
                       std::vector<std::vector<double> >& ep, std::vector<char>& ok);

void etude_recomb(const std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta,
                  const EtudeParams& par, const std::string& dir);

// test B (z_caches non vide) : Z caches remplaces par leurs ingredients extrapoles (fichier ingredients_caches,
// ecrit par etude_trace11.py) : profil moyen mu(x) (grille fine), moyenne et ecart-type du residu du corps par case
// (mres, sres = mb/mu et sb/mu fois mu), position mediane de fin (xfin_ext) ; les fragments de ces Z sont reancres
// (ancrage total avec ce mu) et leurs residus recalcules. Dans etude_recomb, les Z caches ne sont ni donneurs, ni
// dans les facteurs du vertex ; toutes leurs cibles (toutes parites) sont generees, et elles seules.
bool z_cache(const EtudeParams& par, int Z);
void caches_preparer(std::vector<EtudeFrag>& F, std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par);

// profil moyen des Z etiquetes prolonge cote vertex au-dela de la zone definie (fichier prolongement_mu, ecrit par
// etude_trace11.py : profil mesure prolonge par la forme d'un Z plus leger ou des tables), raccord continu ; les
// fragments dont le vertex etait au-dela, ou dont le residu etait incomplet, sont reancres et leurs residus recalcules
// (sinon ces cibles, de KE/A le plus grand de leur Z, ne sont pas generees : "profil moyen non defini sur la cible")
void prolonger_mu(std::vector<EtudeFrag>& F, std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par);

// etape 11 : tables de generation (dossier dir) : parametres.txt, profils_moyens.txt, norm_vertex.txt, cellules.txt,
// fin_groupes.txt, donneurs.txt ; reserve exclue (selection), Z hors (z_hors) traites comme les Z caches du test B
// (profil moyen extrapole, ni donneurs ni statistiques) ; tous les profils retenus des Z etiquetes sont donneurs
// etape 11 avec reserve = 2 : reserve.txt (entrees du generateur et profil reel des fragments de la reserve)
void etude_reserve(const std::vector<EtudeFrag>& F, const EtudeParams& par, const std::string& dir);
void etude_tables(std::vector<EtudeFrag>& F, const std::map<int, ZMoyenne>& M, double delta, const EtudeParams& par,
                  const std::string& dir);
