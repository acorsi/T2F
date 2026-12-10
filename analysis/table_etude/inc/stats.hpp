#pragma once

// ---------------------------------------------------------------------------
// Statistiques simples d'un echantillon.
// ---------------------------------------------------------------------------

#include <cstddef>
#include <string>
#include <vector>

struct Stats {
    size_t n;
    double median, mean, std_dev;   // std_dev : ecart-type (n - 1)
    double sigma_robust;            // (P84 - P16) / 2
};

// calcule les statistiques de v (v est copie puis trie) ; n = 0 si v est vide
Stats compute_stats(std::vector<double> v);

// percentile p (0..1) d'un tableau TRIE, interpolation lineaire
double percentile_sorted(const std::vector<double>& v, double p);

// une ligne : nom, n, mediane, moyenne, ecart-type, sigma robuste, unite
void print_stats(const std::string& name, const std::string& unit, const Stats& s);
