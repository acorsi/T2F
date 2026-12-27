#include "Straggling.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include "Var.h"   // en dernier : ce fichier definit des macros (Mu, Pad...)

// ============================================================================
// Constantes de Yang et al., NIM B61 (1991) 149
// ============================================================================

namespace {

  // Composition du P10 (90% Ar + 10% CH4 en volume) et coefficients de Chu
  // (tableau 1). f_elec : fraction des electrons du gaz portee par l'element.
  // Le tableau commence a Z2=2 : pour H on prend He, son poids est de 2%.
  struct Element { double Z2, f_elec, A1, A2, A3, A4 ; } ;
  const int N_ELEMENTS = 3 ;
  const Element P10[N_ELEMENTS] = {
    { 18., 16.2/17.2, -0.5380, -0.6483, 0.7962, -0.6970 },  // Ar
    {  6.,  0.6/17.2, -0.5127, -0.8595, 0.5626, -0.8721 },  // C
    {  1.,  0.4/17.2, -0.3291, -0.8312, 0.2460, -1.0220 }   // H
  } ;

  // Terme d'echange de charge, constantes C1..C4 (tableau 3)
  const double C_ATOMIC[4]    = { 0.05058, 0.08975, 0.1419, 10.80 } ;
  const double C_MOLECULAR[4] = { 0.05009, 0.08660, 0.2751, 3.787 } ;

  // Vitesse de Fermi de l'argon (unites de v0), pour la charge effective ZBL
  const double VF_AR = 0.39816 ;
  const double Z_AR  = 18. ;

  // Table du rapport de Yang : reguliere en beta. Au-dela : calcul direct
  const int    Z_MAX = 110 ;
  const int    N_BETA = 2001 ;
  const double BETA_MAX = 0.08 ;  // environ 3 MeV/u

  // Ancien code
  const int    LANDAU_TABLE_SIZE = 1000 ;
  const double LEGACY_FACTOR = 3. ; // etait dans TraceSimulator (3*factor)

  double energyPerNucleon(double beta) {
    return Mu*(1./sqrt(1.-beta*beta) - 1.) ;
  }
}

// ============================================================================
// Options
// ============================================================================

void StragglingOptions::check() const {
  if (model!="bohr_legacy" && model!="bohr" && model!="yang")
    throw std::runtime_error("straggling_model inconnu : '" + model +
			     "' (bohr_legacy, bohr ou yang)") ;
  if (yangConstants!="atomic" && yangConstants!="molecular")
    throw std::runtime_error("yang_constants inconnu : '" + yangConstants +
			     "' (atomic ou molecular)") ;
  if (!(factor>=0.) || std::isinf(factor))
    throw std::runtime_error("straggling_factor doit etre un nombre >= 0") ;
}

std::string StragglingOptions::getLabel() const {
  std::ostringstream label ;
  label << model ;
  if (model=="yang") label << "_" << yangConstants ;
  if (factor!=1.) label << "_f" << factor ;
  return label.str() ;
}

// ============================================================================
// Constructeur
// ============================================================================

Straggling::Straggling(Material &material, const StragglingOptions &options)
  : options_(options), gauss_(0.,1.) {

  options_.check() ;
  if (options_.model=="bohr_legacy") model_ = BOHR_LEGACY ;
  else if (options_.model=="bohr") model_ = BOHR ;
  else model_ = YANG ;

  electronDensity_ = 0.156915*material.GetRho()*material.GetZA() ;
  electronDensityLegacy_ = 0.15569*material.GetRho()/material.GetA()*material.GetZ() ;

  if (model_==YANG) initYangTable() ;
  if (model_==BOHR_LEGACY) initLandauTable() ;
}

// ============================================================================
// Tirages
// ============================================================================

void Straggling::seedEvent(unsigned int seed, int eventID) {
  std::seed_seq seq{ seed, (unsigned int)eventID } ;
  rng_.seed(seq) ;
  gauss_.reset() ;   // oublie la gaussienne gardee en reserve par l'evenement precedent
  for (int i=0 ; i<3 ; i++) xsubi_[i] = (unsigned short)(rng_() & 0xFFFF) ;
}

double Straggling::computeStraggling(Particle *particle, double stepSize, double factor) {
  const double Z = particle->GetZ() ;
  const double beta = particle->GetB() ;
  const double f = factor*options_.factor ;

  if (model_==BOHR_LEGACY) {
    // Identique a l'ancien code, y compris le 3 et la densite arrondie
    double sigma = getSigmaBohr(Z,beta,stepSize)*sqrt(electronDensityLegacy_/electronDensity_) ;
    if (f==0.) return 0. ;
    return rndLandau(LEGACY_FACTOR*f*sigma) ;
  }

  double sigma = f*getSigmaBohr(Z,beta,stepSize) ;
  if (model_==YANG) sigma *= interpolateYangRatio((int)(Z+0.5),beta) ;
  return sigma*gauss_(rng_) ;
}

double Straggling::computeElectronicNoise(double sigma) {
  return sigma*gauss_(rng_) ;
}

// ============================================================================
// Bohr
// ============================================================================

double Straggling::getSigmaBohr(double Z, double beta, double step) const {
  double relativisticCorrections = (1-beta*beta/2.) / (1-beta*beta) ;
  double conversion_mm_cm = 0.1 ;
  return sqrt(Z*Z * electronDensity_ * relativisticCorrections * step * conversion_mm_cm) ;
}

// ============================================================================
// Yang
// ============================================================================

double Straggling::getYangRatio(double Z, double E_A) const {
  if (E_A<1e-4) E_A = 1e-4 ;  // les formules divergent a E=0

  // Echange de charge, eq. 7 et 8 (cible gazeuse)
  const double *C = (options_.yangConstants=="atomic") ? C_ATOMIC : C_MOLECULAR ;
  double eps = E_A/pow(Z,1.5) ;
  double G = C[2]*(1.-exp(-C[3]*eps)) ;
  double exchange = pow(Z,4./3.)*C[0]*G/((eps-C[1])*(eps-C[1])+G*G) ;

  // Collisions, eq. 4 et 5
  double gamma = effectiveChargeFraction(Z,E_A) ;

  double ratio2 = 0. ;
  for (int i=0 ; i<N_ELEMENTS ; i++) {
    const Element &e = P10[i] ;
    double chu = 1./(1. + e.A1*pow(E_A,e.A2) + e.A3*pow(E_A,e.A4)) ;
    ratio2 += e.f_elec*(gamma*gamma*chu + exchange/pow(e.Z2,1./3.)) ;
  }
  return sqrt(ratio2) ;
}

/**
 * Charge effective / Z, parametrisation de Ziegler-Biersack-Littmark (TRIM 1985),
 * comme dans Geant4 (G4ionEffectiveCharge). Elle ne pese que sur le terme de
 * collisions, soit moins de 10% de la variance pour un fragment de fission.
 */
double Straggling::effectiveChargeFraction(double Z, double E_A) const {
  double e = std::max(E_A*1.007276*1000.,1.) ;   // energie reduite au proton, keV
  double eFermi = 25.*VF_AR*VF_AR ;              // keV
  double v1sq = e/eFermi ;
  double z13 = pow(Z,1./3.) ;
  double z23 = z13*z13 ;

  double y ;
  if (v1sq>1.) y = VF_AR*sqrt(v1sq)*(1.+0.2/v1sq)/z23 ;
  else y = 0.692308*VF_AR*(1.+0.666666*v1sq+v1sq*v1sq/15.)/z23 ;

  double y3 = pow(y,0.3) ;
  double q = 1.-exp(0.803*y3 - 1.3167*y3*y3 - 0.38157*y - 0.008983*y*y) ;
  q = std::max(q,1./Z) ;

  double tq = 7.6-log(e) ;
  double sq = 1.+(0.18+0.0015*Z_AR)*exp(-tq*tq)/(Z*Z) ;
  double lambda = 10.*VF_AR*pow(1.-q,2./3.)/(z13*(6.+q)) ;
  double x = (0.5/q-0.5)*log(1.+lambda*lambda)/(VF_AR*VF_AR) ;
  return q*sq*(1.+x) ;
}

void Straggling::initYangTable() {
  yangTable_.resize(Z_MAX+1) ;
  for (int Z=1 ; Z<=Z_MAX ; Z++) {
    yangTable_[Z].resize(N_BETA) ;
    for (int i=0 ; i<N_BETA ; i++)
      yangTable_[Z][i] = getYangRatio(Z,energyPerNucleon(BETA_MAX*i/(N_BETA-1))) ;
  }
}

double Straggling::interpolateYangRatio(int Z, double beta) const {
  if (Z<1 || Z>Z_MAX || beta>=BETA_MAX) return getYangRatio(Z,energyPerNucleon(beta)) ;
  double x = beta/BETA_MAX*(N_BETA-1) ;
  int i = (int)x ;
  if (i>N_BETA-2) i = N_BETA-2 ;
  double frac = x-i ;
  return yangTable_[Z][i]*(1.-frac) + yangTable_[Z][i+1]*frac ;
}

// ============================================================================
// Ancien code (bohr_legacy), conserve pour reproduire les anciens runs.
// ATTENTION : -log(-log(u)) est une loi de Gumbel, pas une Landau. Avec 1/4.02
// et LEGACY_FACTOR, son ecart type vaut 0.98 x sigma de Bohr.
// ============================================================================

void Straggling::initLandauTable() {
  const int N_samples = 10000000 ;
  std::vector<double> samples(N_samples) ;
  std::mt19937 gen(12345) ;
  std::uniform_real_distribution<double> dis(1e-10,1.0-1e-10) ;

  double sum = 0 ;
  for (int i=0 ; i<N_samples ; i++) {
    samples[i] = -log(-log(dis(gen))) ;
    sum += samples[i] ;
  }
  double mean = sum/N_samples ;
  for (int i=0 ; i<N_samples ; i++) samples[i] -= mean ;
  std::sort(samples.begin(),samples.end()) ;

  landauTable_.resize(LANDAU_TABLE_SIZE) ;
  for (int i=0 ; i<LANDAU_TABLE_SIZE ; i++) {
    double p = (double)i/(LANDAU_TABLE_SIZE-1) ;
    landauTable_[i] = samples[(int)(p*(N_samples-1))] ;
  }
}

double Straggling::rndLandau(double sigma) {
  double xi = sigma/4.02 ;
  double result = -20*sigma ;
  while (result<-10*sigma || result>50*sigma) {
    double x = erand48(xsubi_)*(LANDAU_TABLE_SIZE-1) ;
    int i = (int)x ;
    double frac = x-i ;
    double lambda ;
    if (i>=LANDAU_TABLE_SIZE-1) lambda = landauTable_[LANDAU_TABLE_SIZE-1] ;
    else lambda = landauTable_[i]*(1.0-frac) + landauTable_[i+1]*frac ;
    result = xi*lambda ;
  }
  return result ;
}
