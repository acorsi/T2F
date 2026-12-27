#ifndef STRAGGLING_H
#define STRAGGLING_H

#include "IStragglingAndNoiseCalculator.h"
#include "Particle.h"
#include "Material.h"
#include <random>
#include <string>
#include <vector>

/**
 * Options du straggling, lues dans config.txt.
 */
struct StragglingOptions {
  /**
   * "bohr_legacy" : ancien code StragglingBohr (tirage de Gumbel, sigma effectif = 0.98 x Bohr)
   * "bohr"        : Bohr avec Z nu, tirage gaussien
   * "yang"        : Yang, O'Connor, Wang, NIM B61 (1991) 149, tirage gaussien
   */
  std::string model ;
  std::string yangConstants ;   // "molecular" ou "atomic" (seulement pour yang)
  double factor ;               // multiplie sigma, pour les etudes parametriques

  StragglingOptions() : model("yang"), yangConstants("molecular"), factor(1.) {}

  void check() const ;           // exception si une option est invalide
  std::string getLabel() const ; // ex. "yang_molecular", "bohr_f1.5" (nom du fichier de sortie)
} ;


class Straggling : public IStragglingAndNoiseCalculator {
 public:
  /**
   * Constructeur
   * @param material : materiau (sa densite electronique fixe le sigma de Bohr)
   * @param options  : modele et parametres
   */
  Straggling(Material &material, const StragglingOptions &options) ;

  /**
   * Tirage du straggling en MeV, a ajouter a la perte d'energie moyenne du pas
   * @param particle : Particule (Z,A,E)
   * @param stepSize : epaisseur de materiau en mm
   * @param factor   : facteur supplementaire sur sigma
   */
  double computeStraggling(Particle *particle, double stepSize, double factor=1) override ;
  double computeElectronicNoise(double sigma) override ;

  /**
   * A appeler avant chaque evenement. Les fluctuations ne dependent alors que
   * de la graine et de l'evenement, pas du nombre de threads.
   */
  void seedEvent(unsigned int seed, int eventID) override ;
  std::string getMethodName() const override { return options_.getLabel() ; }

  // Sigma de Bohr (Z nu) en MeV pour un pas en mm
  double getSigmaBohr(double Z, double beta, double step) const ;

  // Rapport sigma(Yang)/sigma(Bohr Z nu), calcul direct. E_A en MeV/u
  double getYangRatio(double Z, double E_A) const ;

 private:
  // Yang
  double effectiveChargeFraction(double Z, double E_A) const ;
  void initYangTable() ;
  double interpolateYangRatio(int Z, double beta) const ;

  // Ancien code
  void initLandauTable() ;
  double rndLandau(double sigma) ;

  enum Model { BOHR_LEGACY, BOHR, YANG } ;

  StragglingOptions options_ ;
  Model model_ ;
  double electronDensity_ ;        // 4 pi re^2 (mc2)^2 x electrons, en MeV^2/cm
  double electronDensityLegacy_ ;  // meme grandeur, avec l'arrondi de l'ancien code

  std::vector< std::vector<double> > yangTable_ ; // [Z][indice en beta]
  std::vector<double> landauTable_ ;

  std::mt19937 rng_ ;
  std::normal_distribution<double> gauss_ ;
  unsigned short xsubi_[3] ;       // etat de erand48 (bohr_legacy seulement)
} ;

#endif // STRAGGLING_H
