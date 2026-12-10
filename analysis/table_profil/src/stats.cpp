// stats.cpp : voir stats.hpp
#include "stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

double percentile_sorted(const std::vector<double>& v, double p)
{
    if (v.empty()) return NAN;
    double x = p * (v.size() - 1);
    size_t i = (size_t)x;
    if (i + 1 >= v.size()) return v.back();
    double f = x - i;
    return v[i] * (1.0 - f) + v[i + 1] * f;
}

Stats compute_stats(std::vector<double> v)
{
    Stats s;
    s.n = v.size();
    s.median = s.mean = s.std_dev = s.sigma_robust = NAN;
    if (v.empty()) return s;

    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (size_t i = 0; i < v.size(); ++i) sum += v[i];
    s.mean = sum / v.size();
    double var = 0.0;
    for (size_t i = 0; i < v.size(); ++i) var += (v[i] - s.mean) * (v[i] - s.mean);
    s.std_dev = (v.size() > 1) ? std::sqrt(var / (v.size() - 1)) : 0.0;
    s.median = percentile_sorted(v, 0.5);
    s.sigma_robust = 0.5 * (percentile_sorted(v, 0.84) - percentile_sorted(v, 0.16));
    return s;
}

void print_stats(const std::string& name, const std::string& unit, const Stats& s)
{
    if (s.n == 0) {
        std::printf("  %-26s : aucun element\n", name.c_str());
        return;
    }
    std::printf("  %-26s : n = %zu  mediane %10.4g  moyenne %10.4g  ecart-type %10.4g  sigma robuste %10.4g  %s\n",
                name.c_str(), s.n, s.median, s.mean, s.std_dev, s.sigma_robust, unit.c_str());
}
