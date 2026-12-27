#include "Config.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

Config readConfig(const std::string& filename)
{

  static const std::unordered_set<std::string> known = {
    "sequential", "parallel", "skipgefline", "events",
    "elossmodel", "elosstreat", "stepsize", "pressure", "temperature",
    "evgenerator", "seed",
    "straggling_model", "yang_constants", "straggling_factor"};
  
  std::ifstream fin(filename);

  if (!fin) {
    throw std::runtime_error(
			     "Cannot open configuration file: " + filename);
  }
  
  std::unordered_map<std::string,std::string> values;

  int lineNo=0 ;
  std::string line;
  std::string text;
  while (std::getline(fin, line)) {
    ++lineNo;
    text += line + "\n";
    
    // Supprime les lignes vides
    if (line.empty())
      continue;
    
    // Ignore les commentaires
    if (line[0] == '#')
      continue;
    
    auto pos = line.find('#');
    if (pos != std::string::npos)
      line = line.substr(0, pos);
    
    std::istringstream iss(line);

    std::string key, value;
    if(!(iss >> key)) continue ;
    
    if (!known.count(key))
      throw std::runtime_error("Config: clef inconnue '" + key +
			       "' (ligne " + std::to_string(lineNo) + ")");
    
    if (!(iss >> value))
      throw std::runtime_error("Config: valeur manquante pour '" + key +
			       "' (ligne " + std::to_string(lineNo) + ")");
    
    values[key] = value;
  }

  Config cfg;
  cfg.text = text;
  
  if (values.count("sequential"))
        cfg.sequential = (values["sequential"] == "yes");

    if (values.count("parallel"))
        cfg.parallel = std::stoi(values["parallel"]);

    if (values.count("skipgefline"))
        cfg.skipgefline = std::stoll(values["skipgefline"]);

    if (values.count("events"))
        cfg.events = std::stoll(values["events"]);

    if (values.count("evgenerator"))
        cfg.evgenerator = values["evgenerator"];

    if (values.count("elossmodel"))
        cfg.elossmodel = values["elossmodel"];

    if (values.count("elosstreat"))
        cfg.elosstreat = values["elosstreat"];

    if (values.count("stepsize"))
        cfg.stepsize = std::stod(values["stepsize"]);

    if (values.count("pressure"))
        cfg.pressure = std::stod(values["pressure"]);
    else
        throw std::runtime_error("Config: clef 'pressure' manquante (mbar)");

    if (values.count("temperature"))
        cfg.temperature = std::stod(values["temperature"]);
    else
        throw std::runtime_error("Config: clef 'temperature' manquante (degres C)");

    if (values.count("seed")) {
        long long seed = std::stoll(values["seed"]);
        if (seed < 0 || seed > 4294967295LL)
            throw std::runtime_error("Config: seed doit etre entre 0 et 4294967295");
        cfg.seed = (unsigned int)seed;
    }

    if (values.count("straggling_model"))
        cfg.straggling_model = values["straggling_model"];

    if (values.count("yang_constants"))
        cfg.yang_constants = values["yang_constants"];

    if (values.count("straggling_factor"))
        cfg.straggling_factor = std::stod(values["straggling_factor"]);

    if (!(cfg.pressure > 0))
        throw std::runtime_error("Config: pressure doit etre > 0 (mbar)");
    if (!(cfg.temperature > -273.15))
        throw std::runtime_error("Config: temperature doit etre > -273.15 (degres C)");

    return cfg;
}
