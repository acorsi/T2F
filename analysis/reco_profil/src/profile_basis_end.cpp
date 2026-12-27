// ---------------------------------------------------------------------------
// profile_basis : reponse EXACTE de la chaine (induction + preampli + CAN, sans bruit) a des fonctions
// de base du profil de charge le long des deux demi-droites d'un evenement.
//
// Pour chaque evenement, on connait (estime ou vrai) : vertex, direction de H, direction de L.
// Le profil inconnu q(l) (electrons par cm, l = longueur parcourue depuis le vertex) est decrit par des
// fonctions "chapeau" de pas Delta, centrees en l_m = m * Delta, m = 0 .. M-1, M = ceil(L / Delta) + 1.
// Pour CHAQUE chapeau, ce programme calcule le signal qu'il produirait sur les echantillons demandes,
// avec exactement la meme chaine que ./process :
//     voxels (n_e) -> PadPlane::project_pair (table d'induction) -> h (*) qt -> echantillons CAN
//     d'indice phase + j * adc_ratio.
// Le signal total est lineaire en les coefficients des chapeaux : signal = somme_m c_m * reponse_m.
//
// Usage :   ./profile_basis drift.cfg requete.txt reponse.bin [cle=valeur ...]
//   drift.cfg : le MEME fichier que pour ./process (seules les cles utiles sont lues, les autres sont ignorees)
//
// Mode serveur (pour les ajustements iteratifs : la table n'est construite qu'une fois) :
//           ./profile_basis drift.cfg --serve [cle=valeur ...]
//   Apres la construction de la table, ecrit la ligne  @@READY  ; puis lit sur l'entree standard des lignes
//   "requete.txt reponse.bin" (une requete par ligne), traite chacune et ecrit la ligne  @@DONE  (ou
//   @@ERROR message). La ligne "quit" ou la fin de l'entree arrete le programme.
//
// Fichier de requete (texte, mots separes par des blancs) :
//   step_eff  delta  n_events                       step_eff : pas des voxels (cm) = /metadata step_size_eff
//                                                   delta    : pas des chapeaux (cm)
//   puis, pour chaque evenement :
//     event_id  phase                               phase = /P/phase
//     vx vy vz                                      vertex (cm)
//     uxH uyH uzH  LH                               direction unitaire de H, longueur modelisee (cm)
//     uxL uyL uzL  LL                               idem pour L
//     n_pads                                        nombre de pads demandes
//     pad_id j0 nt          (n_pads lignes)         echantillons j0 .. j0+nt-1 du pad (indices CAN, comme /P/pk0)
//
// Fichier de sortie (binaire, petit-boutiste de la machine), pour chaque evenement, dans l'ordre :
//   int32 event_id, int32 M_H, int32 M_L, int32 n_rows
//   double reponse[(M_H + M_L) * n_rows]       ligne b = chapeau b (H d'abord, puis L), colonne r = echantillon
//                                              demande (pads dans l'ordre de la requete, puis j croissant)
//   Unite : electrons equivalents par (electron/cm) de coefficient.
//
// Les voxels sont aux positions s = step_eff * (i + 0.5), comme dans /metadata trace_xyz_description, et un
// voxel qui atteint la grille (z >= dkg) arrete la trace, comme dans ./process.
// Pas de seuil de lecture ni de coupure eps_qt : tous les pads a portee de la trace sont calcules.
//
// ===========================================================================
// VERSION RAPIDE (dossier fast_basis, analyse seulement) : meme physique, meme resultat a l'arrondi pres
// (identique bit a bit dans les tests), calcul different :
//   - PadPlane::project_hats : chaque voxel appartient a deux chapeaux voisins ; Psi et les bords de bins ne
//     sont calcules qu'UNE fois par (voxel, cellule), puis accumules dans les deux chapeaux ;
//   - les cellules dont aucun pad n'est demande sont sautees (leur signal ne sert pas) ;
//   - le bruit/la mise en forme (noise.shape) n'est applique qu'aux pads demandes (comme avant).
// Format de requete etendu (facultatif) : premiere ligne  "#fast 1"  puis la meme entete ; chaque evenement
// porte alors un entier mask apres "event_id phase vx vy vz" (1 : fragment 0 seul, 2 : fragment 1 seul,
// 3 : les deux). La reponse ne contient alors que les colonnes des fragments demandes (fragment 0 d'abord) ;
// l'entete de la reponse garde les vrais M_H et M_L. Sans "#fast", comportement et format d'origine.
// Le jacobien par differences finies n'a besoin que du fragment modifie.
//
// ===========================================================================
// VERSION "FIN EN MARCHE" (profile_basis_end) : profile_basis_fast + format "#fast 2".
//   Format "#fast 2" : comme "#fast 1" (mask compris), mais chaque ligne de direction porte en plus R :
//       ux uy uz L R
//   R (cm, le long de la trace depuis le vertex) = fin de la charge deposee : les voxels au-dela de R sont
//   retires ; le voxel qui contient R est garde au prorata de sa partie avant R (fraction f), place au milieu
//   de cette partie (s_c = (bord bas + R) / 2). La reponse varie donc continument avec R.
//   R <= 0 : pas de coupure (resultat identique a "#fast 1"). R > M delta : erreur (la grille doit contenir R).
//   Le voxel partiel est projete par un second appel a project_hats (un seul voxel, pas = f * step_eff) ;
//   les deux resultats sont additionnes pad par pad avant la mise en forme. drift n'est pas modifie.
//   Formats classique et "#fast 1" : inchanges.
//   Format "#fast 3" : comme "#fast 2", avec en plus m0 sur chaque ligne de direction :  ux uy uz L R m0
//   Seuls les chapeaux m >= m0 du fragment sont calcules et renvoyes (colonnes m0 .. M-1, l'entete garde les vrais
//   M_H et M_L). Les voxels d'abscisse s < (m0 - 1) delta ne sont pas projetes (ils ne touchent pas ces chapeaux) ;
//   les colonnes renvoyees sont identiques bit a bit a celles de "#fast 2" (memes voxels, meme ordre). Sert a
//   l'ajustement de R : la geometrie est fixe et seuls les derniers chapeaux dependent de R. m0 = 0 : "#fast 2".
//
// C++ classique.
// ---------------------------------------------------------------------------

#include "detector.hpp"
#include "pad_geometry.hpp"
#include "config_file.hpp"
#include "derived_params.hpp"
#include "noise.hpp"
#include "preamp_response.hpp"

#include <omp.h>
#include <stdint.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct PadWin {
    int pad_id;
    int j0;
    int nt;
};

struct EventReq {
    int    id;
    int    phase;
    double vx, vy, vz;
    double ux[2], uy[2], uz[2], len[2];     // 0 = H, 1 = L
    double rcut[2];                         // fin de charge R par fragment (format "#fast 2") ; <= 0 : pas de coupure
    int    mfirst[2];                       // premier chapeau calcule (format "#fast 3") ; 0 : tous
    int    mask;                            // fragments demandes : bit 0 = fragment 0, bit 1 = fragment 1 (3 : les deux)
    std::vector<PadWin> rows;
};

struct EventRes {
    int M[2];
    int n_rows;
    std::vector<double> data;               // (M[0] + M[1]) * n_rows
};

// ---------------------------------------------------------------------------
// Lecture de la requete
// ---------------------------------------------------------------------------
static void read_request(const std::string& path, double& step_eff, double& delta, std::vector<EventReq>& evs)
{
    std::ifstream in(path.c_str());
    if (!in) throw std::runtime_error("requete illisible : " + path);
    int n = 0;
    // format classique : "step_eff delta n_events". Format etendu : premiere ligne "#fast 1", puis la meme entete ;
    // chaque evenement porte alors, apres "id phase vx vy vz", un entier mask (1 : fragment 0 seul, 2 : fragment 1 seul, 3 : les deux).
    // format "#fast 2" : comme "#fast 1", avec R apres L sur chaque ligne de direction.
    bool ext = false;
    bool with_r = false;
    bool with_m0 = false;
    std::string tok;
    if (!(in >> tok)) throw std::runtime_error("requete vide");
    if (tok == "#fast") {
        int ver = 0;
        if (!(in >> ver) || ver < 1 || ver > 3)
            throw std::runtime_error("requete : version du format etendu inconnue (1, 2 ou 3 attendu)");
        ext = true;
        with_r = (ver >= 2);
        with_m0 = (ver == 3);
        if (!(in >> step_eff >> delta >> n)) throw std::runtime_error("requete : entete step_eff delta n_events illisible");
    } else {
        std::istringstream first(tok);
        if (!(first >> step_eff) || !(in >> delta >> n)) throw std::runtime_error("requete : entete step_eff delta n_events illisible");
    }
    if (step_eff <= 0.0 || delta <= 0.0 || n < 0) throw std::runtime_error("requete : step_eff, delta > 0 et n_events >= 0 requis");
    evs.resize(n);
    for (int e = 0; e < n; ++e) {
        EventReq& r = evs[e];
        if (!(in >> r.id >> r.phase >> r.vx >> r.vy >> r.vz))
            throw std::runtime_error("requete : entete d'evenement illisible");
        r.mask = 3;
        if (ext && (!(in >> r.mask) || r.mask < 1 || r.mask > 3))
            throw std::runtime_error("requete : mask d'evenement illisible (1, 2 ou 3 attendu)");
        for (int f = 0; f < 2; ++f) {
            if (!(in >> r.ux[f] >> r.uy[f] >> r.uz[f] >> r.len[f]))
                throw std::runtime_error("requete : direction ou longueur illisible");
            r.rcut[f] = -1.0;
            if (with_r && !(in >> r.rcut[f]))
                throw std::runtime_error("requete : R illisible (format #fast 2 : ux uy uz L R)");
            r.mfirst[f] = 0;
            if (with_m0 && (!(in >> r.mfirst[f]) || r.mfirst[f] < 0))
                throw std::runtime_error("requete : m0 illisible (format #fast 3 : ux uy uz L R m0, m0 >= 0)");
        }
        int np = 0;
        if (!(in >> np) || np < 0) throw std::runtime_error("requete : n_pads illisible");
        r.rows.resize(np);
        for (int k = 0; k < np; ++k)
            if (!(in >> r.rows[k].pad_id >> r.rows[k].j0 >> r.rows[k].nt))
                throw std::runtime_error("requete : ligne de pad illisible");
    }
}

static int n_nodes(double len, double delta)
{
    int M = (int)std::ceil(len / delta - 1.0e-9) + 1;
    return (M < 1) ? 1 : M;
}

// ---------------------------------------------------------------------------
// Voxels du chapeau m de la demi-droite f : n_e = w(s) * step_eff, w = 1 - |s - m delta| / delta
// ---------------------------------------------------------------------------
static void build_voxels(const EventReq& ev, int f, int m, double delta, double step,
                         const DetectorConfig& cfg,
                         std::vector<double>& x, std::vector<double>& y, std::vector<double>& z,
                         std::vector<double>& ne, std::vector<double>& sg)
{
    x.clear(); y.clear(); z.clear(); ne.clear(); sg.clear();
    const double lm = m * delta;
    int i_lo = (int)std::ceil((lm - delta) / step - 0.5);
    int i_hi = (int)std::floor((lm + delta) / step - 0.5);
    if (i_lo < 0) i_lo = 0;
    for (int i = i_lo; i <= i_hi; ++i) {
        const double s = step * (i + 0.5);
        const double zz = ev.vz + s * ev.uz[f];
        if (zz >= cfg.dkg) break;                       // la trace est coupee a la grille, comme dans ./process
        const double w = 1.0 - std::fabs(s - lm) / delta;
        if (w <= 0.0) continue;
        x.push_back(ev.vx + s * ev.ux[f]);
        y.push_back(ev.vy + s * ev.uy[f]);
        z.push_back(zz);
        ne.push_back(w * step);
        double st = cfg.sigma_T(zz);                    // ne sert qu'a l'avertissement de bord de project_pair
        if (!(st > 1.0e-3)) st = 1.0e-3;
        sg.push_back(st);
    }
}

// ---------------------------------------------------------------------------
// Voxels de toute la demi-droite f (version rapide) : positions et abscisses s = step (i + 0.5), pour
// s <= M delta (support du dernier chapeau). Les poids par chapeau sont calcules dans project_hats,
// avec la meme formule que build_voxels. La trace est coupee a la grille comme dans build_voxels.
// ---------------------------------------------------------------------------
// Voxel partiel (format "#fast 2") : le voxel qui contient R, garde au prorata f de sa partie avant R,
// place au milieu de cette partie.
struct PartVoxel {
    bool   on;
    double x, y, z, s;
    double frac;
};

static void build_line_voxels(const EventReq& ev, int f, int M, double delta, double step,
                              const DetectorConfig& cfg,
                              std::vector<double>& x, std::vector<double>& y, std::vector<double>& z,
                              std::vector<double>& s, PartVoxel& part, double s_lo)
{
    x.clear(); y.clear(); z.clear(); s.clear();
    part.on = false;
    part.x = part.y = part.z = part.s = part.frac = 0.0;
    const double R = ev.rcut[f];
    if (R > 0.0 && R > M * delta + 1.0e-9)
        throw std::runtime_error("R au-dela de la grille (R > M delta) : allonger L dans la requete");
    const double s_max = M * delta + step;
    for (int i = 0; ; ++i) {
        const double si = step * (i + 0.5);
        if (si > s_max) break;
        if (R > 0.0) {
            const double lo = step * i;
            const double hi = step * (i + 1);
            if (lo >= R) break;                         // voxel entierement au-dela de R
            if (hi > R) {                               // voxel coupe par R : partiel, puis fin
                const double fr = (R - lo) / step;
                const double sc = 0.5 * (lo + R);
                const double zc = ev.vz + sc * ev.uz[f];
                if (fr > 1.0e-12 && zc < cfg.dkg) {
                    part.on   = true;
                    part.x    = ev.vx + sc * ev.ux[f];
                    part.y    = ev.vy + sc * ev.uy[f];
                    part.z    = zc;
                    part.s    = sc;
                    part.frac = fr;
                }
                break;
            }
        }
        const double zz = ev.vz + si * ev.uz[f];
        if (zz >= cfg.dkg) break;
        if (si < s_lo) continue;                        // "#fast 3" : voxel qui ne touche aucun chapeau calcule
        x.push_back(ev.vx + si * ev.ux[f]);
        y.push_back(ev.vy + si * ev.uy[f]);
        z.push_back(zz);
        s.push_back(si);
    }
}

// Echantillons CAN demandes d'un pad, a partir de son signal (bins de dt) : mise en forme puis lecture
// aux indices phase + j * adc_ratio (comme profile_basis_fast).
static void write_shaped(const NoiseModel& noise, std::vector<double>& sig, int grid, std::vector<double>& shaped,
                         int phase, int j0, int nt, int adc_ratio, double* out)
{
    noise.shape(sig, grid, shaped);
    for (int jj = 0; jj < nt; ++jj) {
        const long idx = (long)phase + (long)(j0 + jj) * adc_ratio;   // bin de dt
        if (idx >= 0 && idx < grid) out[jj] = shaped[idx];
    }
}

// ---------------------------------------------------------------------------
// Traitement d'un fichier de requete : ecrit le fichier de reponse. Renvoie 0 si tout va bien.
// ---------------------------------------------------------------------------
static long g_cells_reach = 0, g_cells_done = 0;

static int run_batch(const std::string& req_path, const std::string& out_path,
                     const DetectorConfig& cfg, const PadPlane& plane, const NoiseModel& noise,
                     int adc_ratio, int n_threads)
{
    double step_eff = 0.0, delta = 0.0;
    std::vector<EventReq> evs;
    try {
        read_request(req_path, step_eff, delta, evs);
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }

    const int n_bins = cfg.n_bins();
    const int grid   = n_bins + noise.n_taps();          // >= n_bins + n_taps - 1 : la convolution n'est jamais coupee
    const std::vector<double> empty_vec;

    std::cout << "requete : " << evs.size() << " evenements, step_eff = " << step_eff << " cm, delta = " << delta
              << " cm, n_threads = " << n_threads << std::endl;

    std::vector<EventRes> res(evs.size());
    std::vector<std::vector<std::vector<double> > > qt_bufs(n_threads);
    bool failed = false;
    double t0 = omp_get_wtime();

#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
    for (int e = 0; e < (int)evs.size(); ++e) {
        if (failed) continue;
        try {
            const int tid = omp_get_thread_num();
            if (qt_bufs[tid].empty())
                qt_bufs[tid].assign(plane.pads().size(), std::vector<double>(n_bins, 0.0));
            const EventReq& ev = evs[e];
            EventRes& rs = res[e];

            // pads demandes : numero (slot) de chaque pad, decalage dans les colonnes.
            // Si un pad est demande deux fois, le dernier gagne (comme l'ancien std::map).
            const int n_pads = (int)plane.pads().size();
            std::vector<int> slot_of_pad(n_pads, -1);
            std::vector<int> row0(ev.rows.size()), nt_of(ev.rows.size()), j0_of(ev.rows.size());
            int n_rows = 0;
            for (size_t k = 0; k < ev.rows.size(); ++k) {
                const int pid = ev.rows[k].pad_id;
                if (pid >= 0 && pid < n_pads) slot_of_pad[pid] = (int)k;
                row0[k] = n_rows;
                nt_of[k] = ev.rows[k].nt;
                j0_of[k] = ev.rows[k].j0;
                n_rows += ev.rows[k].nt;
            }

            rs.M[0] = n_nodes(ev.len[0], delta);
            rs.M[1] = n_nodes(ev.len[1], delta);
            rs.n_rows = n_rows;
            int m0f[2];
            for (int f = 0; f < 2; ++f) {
                m0f[f] = ev.mfirst[f];
                if (m0f[f] > rs.M[f]) throw std::runtime_error("m0 > M (format #fast 3)");
            }
            const int n_cols = ((ev.mask & 1) ? rs.M[0] - m0f[0] : 0) + ((ev.mask & 2) ? rs.M[1] - m0f[1] : 0);
            rs.data.assign((size_t)n_cols * (size_t)n_rows, 0.0);
            int col0 = 0;                                  // premiere colonne du fragment en cours

            std::vector<double> x, y, z, sv, sig, shaped;
            std::vector<HatResult> hats, hats2;
            std::vector<double> x1(1), y1(1), z1(1), s1(1);
            const int n_slots = (int)ev.rows.size();
            std::vector<int>  q2_of_slot(n_slots, -1);     // chapeau en cours : entree du voxel partiel pour ce slot
            std::vector<char> done_slot(n_slots, 0);
            PartVoxel part;
            long cstat[2] = { 0, 0 };
            for (int f = 0; f < 2; ++f) {
                if (!(ev.mask & (1 << f))) continue;
                build_line_voxels(ev, f, rs.M[f], delta, step_eff, cfg, x, y, z, sv, part, (m0f[f] - 1) * delta);
                plane.project_hats(x, y, z, sv, step_eff, delta, rs.M[f], slot_of_pad, n_slots,
                                   cfg, hats, cstat);
                // voxel partiel ("#fast 2") : un appel de plus, un seul voxel, de charge f * step_eff
                hats2.clear();
                if (part.on) {
                    x1[0] = part.x; y1[0] = part.y; z1[0] = part.z; s1[0] = part.s;
                    plane.project_hats(x1, y1, z1, s1, part.frac * step_eff, delta, rs.M[f], slot_of_pad, n_slots,
                                       cfg, hats2, cstat);
                }
                for (int m = m0f[f]; m < rs.M[f]; ++m) {
                    const int b = col0 + (m - m0f[f]);
                    const HatResult& H = hats[m];
                    const HatResult* H2 = hats2.empty() ? 0 : &hats2[m];
                    if (H2)
                        for (size_t q = 0; q < H2->pads.size(); ++q)
                            if (H2->pads[q].n > 0) q2_of_slot[H2->pads[q].slot] = (int)q;
                    // pads touches par les voxels entiers (+ le voxel partiel s'il touche aussi ce pad)
                    for (size_t q = 0; q < H.pads.size(); ++q) {
                        const HatPad& hp = H.pads[q];
                        const int q2 = q2_of_slot[hp.slot];
                        if (hp.n <= 0 && q2 < 0) continue;
                        sig.assign(grid, 0.0);
                        for (int k = 0; k < hp.n; ++k) sig[hp.k0 + k] = H.vals[hp.off + k];
                        if (q2 >= 0) {
                            const HatPad& h2 = H2->pads[q2];
                            for (int k = 0; k < h2.n; ++k) sig[h2.k0 + k] += H2->vals[h2.off + k];
                        }
                        done_slot[hp.slot] = 1;
                        write_shaped(noise, sig, grid, shaped, ev.phase, j0_of[hp.slot], nt_of[hp.slot], adc_ratio,
                                     &rs.data[(size_t)b * (size_t)n_rows + row0[hp.slot]]);
                    }
                    // pads touches seulement par le voxel partiel
                    if (H2)
                        for (size_t q = 0; q < H2->pads.size(); ++q) {
                            const HatPad& h2 = H2->pads[q];
                            if (h2.n <= 0 || done_slot[h2.slot]) continue;
                            sig.assign(grid, 0.0);
                            for (int k = 0; k < h2.n; ++k) sig[h2.k0 + k] = H2->vals[h2.off + k];
                            done_slot[h2.slot] = 1;
                            write_shaped(noise, sig, grid, shaped, ev.phase, j0_of[h2.slot], nt_of[h2.slot], adc_ratio,
                                         &rs.data[(size_t)b * (size_t)n_rows + row0[h2.slot]]);
                        }
                    // remise a zero des marqueurs du chapeau
                    for (size_t q = 0; q < H.pads.size(); ++q) done_slot[H.pads[q].slot] = 0;
                    if (H2)
                        for (size_t q = 0; q < H2->pads.size(); ++q) {
                            done_slot[H2->pads[q].slot] = 0;
                            q2_of_slot[H2->pads[q].slot] = -1;
                        }
                }
                col0 += rs.M[f] - m0f[f];
            }
#pragma omp atomic
            g_cells_reach += cstat[0];
#pragma omp atomic
            g_cells_done += cstat[1];
        } catch (const std::exception& ex) {
#pragma omp critical
            { std::cerr << "Erreur, evenement " << evs[e].id << " : " << ex.what() << "\n"; failed = true; }
        }
    }
    if (failed) return 1;
    std::cout << "calcul : " << omp_get_wtime() - t0 << " s" << std::endl;
    if (g_cells_reach > 0)
        std::cout << "cellules : " << g_cells_done << " calculees sur " << g_cells_reach << " a portee ("
                  << 100.0 * g_cells_done / g_cells_reach << " %)" << std::endl;
    g_cells_reach = 0; g_cells_done = 0;

    std::ofstream out(out_path.c_str(), std::ios::binary);
    if (!out) { std::cerr << "Erreur : fichier de sortie illisible : " << out_path << "\n"; return 1; }
    for (size_t e = 0; e < evs.size(); ++e) {
        int32_t hdr[4];
        hdr[0] = (int32_t)evs[e].id;
        hdr[1] = (int32_t)res[e].M[0];
        hdr[2] = (int32_t)res[e].M[1];
        hdr[3] = (int32_t)res[e].n_rows;
        out.write((const char*)hdr, sizeof(hdr));
        if (!res[e].data.empty())
            out.write((const char*)&res[e].data[0], (std::streamsize)(res[e].data.size() * sizeof(double)));
    }
    out.close();
    if (!out) { std::cerr << "Erreur : ecriture de la reponse incomplete (disque plein ?) : " << out_path << "\n"; return 1; }
    std::cout << "ecrit : " << out_path << std::endl;
    return 0;
}

// ---------------------------------------------------------------------------
int main(int argc, char* argv[])
{
    const bool serve = (argc >= 3 && std::string(argv[2]) == "--serve");
    if (argc < 3 || (!serve && argc < 4)) {
        std::cerr << "Usage : " << argv[0] << " drift.cfg requete.txt reponse.bin [cle=valeur ...]\n"
                  << "        " << argv[0] << " drift.cfg --serve [cle=valeur ...]\n";
        return 1;
    }
    const int first_override = serve ? 3 : 4;

    // --- cles utiles du fichier .cfg (memes noms et memes defauts que main.cpp) ---
    ConfigFile     conf;
    DetectorConfig cfg;
    PadPlaneParams pParam;
    TableOptions   topt;
    int         n_threads = 8;
    std::string preamp_response;
    double      gauss_fwhm = 190.0, minos_peak = 0.0, adc_period_ns = 20.0;
    try {
        conf.load(argv[1]);
        for (int a = first_override; a < argc; ++a) conf.set_override(argv[a]);

        n_threads = conf.get_int("n_threads", 8);
        preamp_response = conf.get_string("preamp_response", "test_gauss");
        gauss_fwhm      = conf.get_double("preamp_gauss_fwhm", 190.0);
        minos_peak      = conf.get_double("preamp_minos_peak_ns", 0.0);
        adc_period_ns   = conf.get_double("adc_period_ns", 20.0);

        cfg.dkg          = conf.get_double("dkg",          cfg.dkg);
        cfg.dga          = conf.get_double("dga",          cfg.dga);
        cfg.vertex_r_max = conf.get_double("vertex_r_max", cfg.vertex_r_max);
        cfg.Fano         = conf.get_double("Fano",         cfg.Fano);
        cfg.W            = conf.get_double("W",            cfg.W);
        cfg.DT_kg        = conf.get_double("DT_kg",        cfg.DT_kg);
        cfg.DT_ga        = conf.get_double("DT_ga",        cfg.DT_ga);
        cfg.DL_kg        = conf.get_double("DL_kg",        cfg.DL_kg);
        cfg.DL_ga        = conf.get_double("DL_ga",        cfg.DL_ga);
        cfg.ve_kg        = conf.get_double("ve_kg",        cfg.ve_kg);
        cfg.ve_ga        = conf.get_double("ve_ga",        cfg.ve_ga);
        cfg.delta_t      = conf.get_double("delta_t",      cfg.delta_t);

        pParam.pad_size     = conf.get_double("pad_size",     pParam.pad_size);
        pParam.inter_pad    = conf.get_double("inter_pad",    pParam.inter_pad);
        pParam.r_quinconce  = conf.get_double("r_quinconce",  pParam.r_quinconce);
        pParam.r_transition = conf.get_double("r_transition", pParam.r_transition);
        pParam.r_active     = conf.get_double("r_active",     pParam.r_active);
        pParam.n_rings      = conf.get_int   ("n_rings",      pParam.n_rings);
        pParam.y_offset     = conf.get_double("y_offset",     pParam.y_offset);
        pParam.reach_pitch  = conf.get_double("reach_pitch",  pParam.reach_pitch);
        pParam.bound_margin = conf.get_double("bound_margin", pParam.bound_margin);

        topt.n_d          = conf.get_int   ("table_n_d",      20);
        topt.n_img        = conf.get_int   ("table_n_img",    20);
        topt.m_cells      = conf.get_int   ("table_m_cells",  0);
        topt.step_out     = conf.get_double("table_step_out", 0.0);
        topt.r_src        = conf.get_double("table_r_src",    0.0);
        topt.kappa        = conf.get_double("table_kappa",    3.0);
        topt.step_cap     = conf.get_double("table_step_cap", 0.0);
        topt.acc_tol      = conf.get_double("table_acc_tol",  1.0e-3);
        topt.reach_tol    = conf.get_double("reach_tol",      1.0e-5);
        topt.max_table_mb = conf.get_double("max_table_mb",   500.0);
        topt.R            = conf.get_int   ("table_R",        0);
        topt.tau_tol      = conf.get_double("table_tau_tol",  0.005);
        topt.tau_dmin     = conf.get_double("table_tau_dmin", 2.0);
        topt.tau_Rref     = conf.get_int   ("table_tau_Rref", 12);
        topt.ignore       = conf.get_string("ignore",         "");
        topt.inter_pad_model = conf.get_int("inter_pad_model", 0);     // meme defaut que drift
        if (topt.inter_pad_model != 0 && topt.inter_pad_model != 1)
            throw std::runtime_error("inter_pad_model doit etre 0 ou 1");

        if (preamp_response != "test_gauss" && preamp_response != "minos")
            throw std::runtime_error("preamp_response doit valoir test_gauss ou minos");
        if (preamp_response == "minos" &&
            (minos_peak < MinosResponse::peak_min_ns() || minos_peak > MinosResponse::peak_max_ns()))
            throw std::runtime_error("preamp_minos_peak_ns hors de la plage autorisee");
        if (n_threads < 1) throw std::runtime_error("n_threads doit etre >= 1");
    } catch (const std::exception& e) {
        std::cerr << "Erreur de configuration : " << e.what() << "\n";
        return 1;
    }

    // --- parametres derives, table d'induction (comme main.cpp) ---
    CheckList     checks;
    DerivedParams D;
    try {
        checks.set_ignored(topt.ignore);
        topt.R = resolve_table_R(cfg, pParam, topt, checks);
        D = derive_params(cfg, pParam, topt, checks);
        checks.finish();
    } catch (const std::exception& e) {
        std::cerr << "\nArret : " << e.what() << "\n";
        return 1;
    }
    cfg.tau_tail_ns = D.tau_tail_ns;

    // pas de seuil de lecture : tous les pads touches sont rendus, signal exact (eps_qt = 0)
    cfg.seuil_qt_pos = -1.0e300;
    cfg.seuil_qt_neg = -1.0e300;
    cfg.eps_qt       = 0.0;

    // --- reponse du preampli et mise en forme (meme code que main.cpp) ---
    GaussTestResponse gauss_resp(gauss_fwhm);
    const PreampResponse* response = &gauss_resp;
    MinosResponse* minos_ptr = 0;
    if (preamp_response == "minos") {
        minos_ptr = new MinosResponse(minos_peak);
        response  = minos_ptr;
    }
    NoiseModel* noise_ptr = 0;
    int adc_ratio = 1;
    try {
        adc_ratio = (int)std::floor(adc_period_ns / cfg.delta_t + 0.5);
        if (adc_ratio < 1 || std::fabs(adc_ratio * cfg.delta_t - adc_period_ns) > 1.0e-6 * cfg.delta_t)
            throw std::runtime_error("adc_period_ns doit etre un multiple entier de delta_t");
        NoiseParams nparams;                 // le bruit n'est pas utilise ici : seule la mise en forme (shape) l'est
        nparams.dt = cfg.delta_t;
        nparams.adc_ratio = adc_ratio;
        std::vector<double> h_resp;
        response->sample(cfg.delta_t, h_resp);
        noise_ptr = new NoiseModel(nparams, h_resp);
    } catch (const std::exception& e) {
        std::cerr << "\nArret (reponse) : " << e.what() << "\n";
        return 1;
    }
    const NoiseModel& noise = *noise_ptr;
    std::cout << "reponse : " << response->name() << " : " << response->describe() << "\n";

    std::cout << "inter-pad : " << inter_pad_text(D.tp) << "\n";
    PadPlane plane(pParam, cfg, D.tp, D.reach_cm);

    if (!serve)
        return run_batch(argv[2], argv[3], cfg, plane, noise, adc_ratio, n_threads);

    // --- mode serveur ---
    std::cout << "@@READY" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ls(line);
        std::string rq, ou;
        if (!(ls >> rq)) continue;
        if (rq == "quit") break;
        if (!(ls >> ou)) { std::cout << "@@ERROR ligne de commande incomplete" << std::endl; continue; }
        const int rc = run_batch(rq, ou, cfg, plane, noise, adc_ratio, n_threads);
        if (rc == 0) std::cout << "@@DONE" << std::endl;
        else         std::cout << "@@ERROR voir la sortie d'erreur" << std::endl;
    }
    return 0;
}
