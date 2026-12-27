#include "TraceSimulator.h"
#include <memory>
#include <random>
#include <cmath>
#include <stdexcept>
#include <string>

TraceSimulator::TraceSimulator (Material* material, 
                               DeDx_REAL* energyLossCalc,
			       IStragglingAndNoiseCalculator* stragglingCalc,
                               double stepSize, PHD* phdCalc)
  : stepSize_(stepSize), rng_(std::random_device{}()), uniform_(0.0,1.0) {
    material_ = std::unique_ptr<Material>(material);
    PHDCalc_.reset(phdCalc);
    energyLossCalc_ = std::unique_ptr<DeDx_REAL>(energyLossCalc);
    stragglingAndNoiseCalc_ = std::unique_ptr<IStragglingAndNoiseCalculator>(stragglingCalc) ;

    // Arrondi au plus proche : la division peut donner 28.999999 au lieu de 29
    nSubSteps_ = (int)std::floor(stepSize_/ELEMENTAL_STEP + 0.5) ;
    if (nSubSteps_ < 1 || std::fabs(nSubSteps_*ELEMENTAL_STEP - stepSize_) > 1e-6)
      throw std::runtime_error("stepsize = " + std::to_string(stepSize_) +
			       " mm doit etre un multiple de " + std::to_string(ELEMENTAL_STEP) + " mm") ;
}

std::tuple<std::vector<double>, std::vector<double>, double, std::vector<double>> TraceSimulator::simulate(const Fragment& fragment) const {
  return propagateFragment(fragment.getA(), fragment.getZ(), fragment.getKineticEnergy());
}

std::tuple<std::vector<double>, std::vector<double>, double, std::vector<double>> TraceSimulator::propagateFragment(int A, int Z, double initialEnergy) const {
  std::vector<double> clean;
  std::vector<double> noisy;
  std::vector<double> phd;
  
  Particle particle(static_cast<double>(Z), static_cast<double>(A), initialEnergy);
  double currentEnergy = initialEnergy;
  const double elementalStep = ELEMENTAL_STEP ; //en mm
  const int NStep = nSubSteps_ ;
  
  energyLossCalc_->initParticle(&particle) ;
  PHDCalc_->initParticle(&particle);
  
  double range=0.0;
  
  while (currentEnergy > 0.0) {
    // PHD difference (MeV) across each raw-trace step.
    particle.SetTKE(currentEnergy);
    const double phdBefore = PHDCalc_->computePHD(&particle, *material_);
    
    //On fait des pas de 40 microns pour calculer la perte d'énergie sur épaisseur totale stepSize_
    //stepSize_ est un multiple de elementalStep (verifie dans le constructeur).
    double dEdx=0 ;
    double DeltaX=0 ;
    double energyLastStep=currentEnergy;
    double dEdxsum=0.0;    
    //           double MoyenneStrag=0.0 ;


    for(int sub=0;sub<NStep;sub++) {
      particle.SetTKE(currentEnergy);
      double energyPrev = currentEnergy ;
      
      // Appel polymorphique !
      dEdx = energyLossCalc_->computeDeDx(&particle, *material_) *
	elementalStep * 0.1 * 1000;

      
      
      //      std::cout << "TraceSimu : " << currentEnergy << " " << dEdx << std::endl ; 
      /**
       *On ajoute le Straggling.
       **/

      //on modifie l'amplitude du Straggling pour le denoising data set
      //      double factor = uniform_(rng_)*2.;

      double factor=1. ;
      double Strag = stragglingAndNoiseCalc_->computeStraggling(&particle, elementalStep,factor) ;
      currentEnergy -= dEdx + Strag ;
      if(currentEnergy<0) { currentEnergy = 0; break;} 
      while(currentEnergy>=energyPrev) { //On empêche que la particule gagne de l'énergie...
	Strag = stragglingAndNoiseCalc_->computeStraggling(&particle, elementalStep,factor) ;
	currentEnergy = energyPrev -dEdx -Strag;
      }

      //      std::cout << energyPrev << " " << dEdx << " " << Strag << " " << dEdx + Strag << std::endl ;
      
      range+=elementalStep ;
      DeltaX+=elementalStep ;
      
      if(currentEnergy<0) {
	currentEnergy=0 ;
	dEdxsum+=energyPrev ;
	break ;
      }
      dEdxsum+=dEdx ;
      
    }
    particle.SetTKE(currentEnergy);
    const double phdAfter = PHDCalc_->computePHD(&particle, *material_);
    if((phdBefore - phdAfter) >= dEdxsum)
        phd.push_back(dEdxsum);
    else
        phd.push_back(phdBefore - phdAfter);
//    phd.push_back(phdAfter);
    clean.push_back(dEdxsum) ;
    
    if(currentEnergy>0){
      dEdx = energyLastStep-currentEnergy ;
      /**
       *On commente la partie bruit Electronique qui n'est
       *plus faite ici mais dans le code Drift qui transporte
       *la trace d'ionisation vers le plan de pad
       **/
      
      
      /**
       *On ajoute un bruit électronique simple.
       *Ce bruit ne rentre pas dans la conservation d'énergie
       *et peut conduire à dEdx<0 (qu'on force à zéro).
       **/

      //      double factor = uniform_(rng_)*2. ;
      // double factor=1 ;
      // double sigma=0.060/2.35*factor ; //Largeur bruit Gaussien en MeV => environ 2000 électrons de bruit FWHM
      // double electronicNoise = stragglingAndNoiseCalc_->computeElectronicNoise(sigma) ;

      // if(dEdx+electronicNoise<0) {
      // 	noisy.push_back(0);
      // }else{
      // 	noisy.push_back(dEdx+electronicNoise);
      // }
      noisy.push_back(dEdx);
    }else{
      noisy.push_back(energyLastStep);
    }
    
    if (currentEnergy < 0.0) currentEnergy = 0.0;
  }
  
  //std::cout << A << " " << Z << " " << initialEnergy << " " << range << std::endl ;
  
  return {clean, noisy, range, phd};
}
