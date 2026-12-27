#include "GEFReader.h"
#include "HDF5Writer.h"
#include "HDF5WriteConfig.h"
#include "Material.h"
#include "Config.h"
#include "DeDx_REAL.h"
#include "PHD.h"
#include "TraceSimulator.h"
#include "SimulationPipeline.h"
#include "Straggling.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>


std::vector<double> loadFromFile(const std::string& filename) {
    std::vector<double> data;
    std::ifstream file(filename);
    if (!file) {
        std::cerr << "File not found!" << std::endl;
        std::exit(1) ;
    }
    double val;
    while (file >> val) data.push_back(val);
    return data;
}


// Densite du P10 (90% Ar + 10% CH4 en volume), gaz parfait, en g/cm3
double densityP10(double pressure_mbar, double temperature_C) {
    const double M_P10 = 0.9*39.948 + 0.1*16.043 ;  // g/mol
    const double R_GAS = 8.314462 ;                 // J/(mol.K)
    return pressure_mbar*100. * M_P10 / (R_GAS*(temperature_C+273.15)) * 1e-6 ;
}


int main(int argc, char** argv) {

    try {

        Config cfg = readConfig("../config.txt");

        long int SKIP_GEF_LINE = cfg.skipgefline;

        int Nevent = cfg.events;
        std::string DEDX = cfg.elossmodel;
        std::string evgenerator = cfg.evgenerator;
        std::string elosstreat = cfg.elosstreat;

        double stepSize = cfg.stepsize;
        bool parallel = !cfg.sequential;
        int numThreads = cfg.parallel;

        std::filesystem::path base=std::filesystem::current_path().parent_path().parent_path();     // -> /Users/acorsi/codes/T2F;
        std::cout << "Configuration loaded from config.txt\n";
        std::cout << "Mode: "
            << (parallel ? "PARALLEL" : "SEQUENTIAL")
            << "\n";

        if (parallel)
            std::cout << "Threads: "
                << numThreads
                << "\n";

        std::cout << "Event Generator: "
            << evgenerator
            << "\n";

        std::cout << "Events: "
            << Nevent
            << "\n";

        std::cout << "Skip GEF: "
            << SKIP_GEF_LINE
            << "\n";

        std::cout << "Energy loss model: "
            << DEDX
            << "\n";

        std::cout << "Pressure: "
            << cfg.pressure
            << " mbar\n";

        std::cout << "Temperature: "
            << cfg.temperature
            << " C\n";

        // Graine : celle de config.txt, ou tiree au hasard si elle vaut 0
        unsigned int seed = cfg.seed ;
        while (seed == 0) seed = std::random_device{}() ;
        std::cout << "Seed: "
            << seed
            << "\n";


        StragglingOptions stragglingOptions ;
        stragglingOptions.model = cfg.straggling_model ;
        stragglingOptions.yangConstants = cfg.yang_constants ;
        stragglingOptions.factor = cfg.straggling_factor ;
        stragglingOptions.check() ;
        std::cout << "Straggling: "
            << stragglingOptions.getLabel()
            << "\n";


        //auto  gefFile = base / "simulation/inputs/gef/MyYields";
        auto  gefFile = base / "simulation/inputs" / evgenerator /"neutron_Yields";
        std::ostringstream conditions ;   // ex. _P300_T20_s0.48
        conditions << "_P" << cfg.pressure << "_T" << cfg.temperature << "_s" << stepSize ;
        auto  hdf5File = base / "simulation_output" / ("T2F_"+evgenerator+"_"+DEDX+"_"+elosstreat+"_"+stragglingOptions.getLabel()+conditions.str()+".h5");


        // 1. Setup Material (P10)
        std::unique_ptr<Material> material = std::make_unique<Material> ();

        // La densite vient de la pression et de la temperature de config.txt, pas
        // de input.tpc. A faire avant de creer dE/dx, PHD et straggling, qui la copient.
        double rhoFile = material->GetRho() ;
        double rho = densityP10(cfg.pressure, cfg.temperature) ;
        material->SetRho(rho) ;
        std::cout << "Density used: " << rho << " g/cm3 (input.tpc: " << rhoFile << ", ignored)\n" ;
        if (std::fabs(rhoFile/rho - 1.) > 0.01)
            std::cout << "WARNING: density differs from input.tpc by "
                << 100.*(rho/rhoFile - 1.) << " % : not comparable with older files\n" ;

        // 2. Setup Physics
        //    

        std::unique_ptr<DeDx_REAL> energyLossCalc ;
        std::unique_ptr<PHD> PHDCalc ;
        std::filesystem::path ELossPath;
        std::filesystem::path PHDPath=base / "simulation/inputs/dedx/LG_tables/tables/phd_tables/";

        if (elosstreat=="native") {
            ELossPath = base / "simulation/inputs/dedx" / DEDX;   // from code
        }
        else if (elosstreat=="svd"||elosstreat=="corr") {
            ELossPath = base / "dedx_from_data" / DEDX;           // from tracks
        }
        else {
            throw std::runtime_error(
            "Unknown DEDX model: " + DEDX);
        }



        energyLossCalc = std::make_unique<DeDx_REAL>(ELossPath,*material,cfg.elosstreat);
        PHDCalc = std::make_unique<PHD>(PHDPath,*material,cfg.elosstreat);
        //1 ligne commentaire puis TKE/A dEdx_tot(MeV*cm2/mg)

        std::unique_ptr<Straggling> straggling = std::make_unique<Straggling>(*material, stragglingOptions) ;
        std::unique_ptr<TraceSimulator> traceSimulator = std::make_unique<TraceSimulator>(material.release(),
                energyLossCalc.release(),
                straggling.release(),
                stepSize, PHDCalc.release());  // 2mm step


        // 3. Setup Processing

        //std::unique_ptr<IDenoiser> denoiser = std::make_unique<IdentityDenoiser>() ;
        //    std::unique_ptr<IDenoiser> denoiser = std::make_unique<UNet1DDenoiser>(model_path, 150, 1024, false);
        //std::unique_ptr<FeatureExtractor> featureExtractor = std::make_unique<FeatureExtractor>();
        //std::unique_ptr<DenoisingPipeline> processor = std::make_unique<DenoisingPipeline>(denoiser.release(), featureExtractor.release());

        // 4. Setup I/O
        std::unique_ptr<GEFReader> reader = std::make_unique<GEFReader>(gefFile,Nevent,SKIP_GEF_LINE);
        HDF5WriteConfig writeConfig ;  // Configuration par défaut
        std::unique_ptr<HDF5Writer> writer =  std::make_unique<HDF5Writer>(hdf5File);
        writer->addMetadata("material", "P10");
        writer->addMetadata("step_size", stepSize);
        writer->addMetadata("straggling_model", stragglingOptions.model);
        if (stragglingOptions.model=="yang")
            writer->addMetadata("yang_constants", stragglingOptions.yangConstants);
        writer->addMetadata("straggling_factor", stragglingOptions.factor);
        writer->addMetadata("pressure_mbar", cfg.pressure);
        writer->addMetadata("temperature_C", cfg.temperature);
        writer->addMetadata("density_g_cm3", rho);
        writer->addMetadata("seed", (double)seed);
        writer->addMetadata("eloss_model", DEDX);
        writer->addMetadata("eloss_treatment", elosstreat);
        writer->addMetadata("eloss_path", ELossPath.string());
        writer->addMetadata("phd_path", PHDPath.string());
        writer->addMetadata("gef_file", gefFile.string());
        writer->addMetadata("skipgefline", (double)SKIP_GEF_LINE);
        writer->addMetadata("events_requested", (double)Nevent);
        writer->addMetadata("config_text", cfg.text);

        // 5. Create Pipeline
        std::unique_ptr<SimulationPipeline> pipeline = std::make_unique<SimulationPipeline>(reader.release(), writer.release(), traceSimulator.release(),cfg.elosstreat, stragglingOptions, seed/*, processor.release()*/);

        // 6. Run
        pipeline->setParallel(parallel, numThreads);
        //      pipeline->setParallel(true, 12);  // 12 threads

        std::cout << "Starting simulation..." << std::endl;
        int nWritten = pipeline->run(ELossPath);
        if (nWritten < Nevent)
            std::cout << std::endl << "WARNING: " << nWritten << " events written, "
                << Nevent << " requested (end of GEF file)" << std::endl;

        std::cout << std::endl << "Simulation completed! " << std::endl
            << "Output in : " << hdf5File << std::endl;

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
