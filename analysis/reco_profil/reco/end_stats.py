#!/usr/bin/env python3
"""
end_stats.py : statistique de la fin ET de la forme du profil, version actuelle contre fin en marche, SUR LA MEME
GEOMETRIE. (simulation seulement : utilise la verite pour juger ; la reconstruction elle-meme n'en a pas besoin)

Pour chaque evenement : geometrie de depart et affinage (comme refine_geom.py / prod_refine.py, une seule fois),
longueurs recalculees avec la geometrie affinee, puis trois configurations du profil final (lissage --lam) :
  actuel      : rallonge (extend_chunk), comme view_profile.py --end_fit 0 ;
  marche      : fin en marche (end_fit.end_chunk) avec --end_mono, --end_scan, --end_lam_fac ; bord au vertex desactive ;
  marche_vtx  : idem, avec le bord au vertex (--vtx_bc 1).
Mesures, par fragment et par configuration :
  e10   : derniere descente sous 10 % du maximum du profil ajuste (coupe en R en fin en marche, end_fit.end_pos_step) ;
  R     : fin en marche ajustee (et sigma_R) ;
  forme : energie par pas [j delta, (j+1) delta] du profil ajuste contre celle de la verite (dE des voxels / W), ecart
          quadratique moyen divise par le maximum de la verite, sur quatre zones (selon le centre du pas) :
          vertex (l < 1 cm), milieu, fin (l >= L_vrai - 1 cm, y compris les pas au-dela), tout le profil.
          Les fluctuations de la verite (straggling) donnent un plancher, le meme pour les trois configurations.
Resume : fin contre L_vrai (decalage = mediane, dispersion 68 % / 95 % autour du decalage, ecart maximal, nombre
d'ecarts > 1.5 mm) ; forme par zone (mediane et 90 %) ; comparaison par fragment a la version actuelle (fraction de
fragments ameliores, mediane de la difference). Tableau : <out>_end.csv (une ligne par fragment).

Usage (a lancer dans le dossier de refine_geom.py ; serveur profile_basis_end, qui sert aussi la version actuelle) :
  python3 end_stats.py sortie.h5 --exe ../build/profile_basis_end --cfg ../drift_from_h5.cfg --delta 0.192 --n 300
          [--start 0] [--lam 1e-5] [--chunk 10] [--out es]
"""
import argparse
import os
import sys
import time

import numpy as np

import fit_profile

if os.environ.get("WHITEN_FAST", "1") != "0":
    import whiten_fast
    whiten_fast.install(fit_profile)

import refine_geom as rg

if os.environ.get("JAC_FAST", "1") != "0":
    import jac_fast
    jac_fast.install(rg)

import end_fit

CONFIGS = [("actuel", False, 0), ("marche", True, 0), ("marche_vtx", True, 1)]    # (nom, fin en marche, vtx_bc)
ZONE = 1.0                                                                          # cm : zones vertex et fin
ZONES = ["vtx", "mil", "fin", "tout"]
PER_CFG = ["e10", "R", "Rsig", "chi2"] + ["rms_" + z for z in ZONES]


def shape_rms(fb, tb, delta, Lv):
    """ecart quadratique moyen (energie par pas, ajuste - verite) / max(verite), par zone ; nan si zone vide"""
    nb = max(len(fb), len(tb))
    a = np.zeros(nb)
    a[:len(fb)] = fb
    t = np.zeros(nb)
    t[:len(tb)] = tb
    top = float(t.max()) if nb else 0.0
    if top <= 0.0:
        return [np.nan] * 4
    lc = (np.arange(nb) + 0.5) * delta
    sel = {"vtx": lc < ZONE, "fin": lc >= Lv - ZONE}
    sel["mil"] = ~sel["vtx"] & ~sel["fin"]
    sel["tout"] = np.ones(nb, dtype=bool)
    out = []
    for z in ZONES:
        s = sel[z]
        out.append(float(np.sqrt(np.mean((a[s] - t[s]) ** 2)) / top) if s.any() else np.nan)
    return out


def disp_line(name, v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "  %-30s (aucune valeur)" % name
    m = float(np.median(v))
    d = np.abs(v - m)
    return ("  %-30s n %4d  decalage %+7.4f  dispersion 68 %% %6.4f  95 %% %6.4f  max %6.4f  > 0.15 cm : %3d"
            % (name, len(v), m, np.percentile(d, 68), np.percentile(d, 95), d.max(), int((d > 0.15).sum())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("h5file")
    rg.add_common_args(p)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--lam", type=float, default=1.0e-5, help="lissage du profil final (toutes les configurations)")
    p.add_argument("--out", type=str, default="es")
    a = p.parse_args()
    free = rg.parse_free(a)
    t0 = time.time()

    env = rg.Env(a)
    f = env.f
    i1 = min(env.N, a.start + a.n)
    delta, step = a.delta, env.step
    print("[end_stats] %s : evenements %d a %d | delta %g cm | lam %g | configurations %s | end_mono %g | end_scan %d | "
          "end_lam_fac %g" % (a.h5file, a.start, i1 - 1, delta, a.lam, [c[0] for c in CONFIGS], a.end_mono,
                              a.end_scan, a.end_lam_fac))

    server = rg.Server(a.exe, a.cfg, a.exe_args.split())
    ctx = rg.Ctx(a, server, env.wh, step, delta, a.y_plane, a.out)
    rows, skipped = [], {}
    try:
        for c0 in range(a.start, i1, a.chunk):
            chunk = []
            for i in range(c0, min(c0 + a.chunk, i1)):
                S, why = rg.build_state(env, a, i)
                if S is None:
                    skipped[why] = skipped.get(why, 0) + 1
                else:
                    chunk.append(S)
            if not chunk:
                continue
            fit_profile.VTX_BC = 0
            a.vtx_bc = 0
            rg.refine_chunk(ctx, chunk, a.lam_geom, free, a.max_iter, a.tol)
            for S in chunk:
                S["Lr"] = None
                if a.lrecalc:
                    gg = rg.geo_from_params(S["p"], a.y_plane)
                    evxy = {"x": S["px"], "y": S["py"]}
                    Lk = [rg.half_length(gg, k, evxy, S["amp"], a.y_plane, env.thr, a.k_end,
                                         a.axis_dist * env.pitch, a.lmargin) for k in range(2)]
                    if Lk[0] is not None and Lk[1] is not None:
                        S["Lr"] = Lk
            # verite (par fragment)
            for S in chunk:
                i = S["event"]
                geo = rg.geo_from_params(S["p"], a.y_plane)
                S["_tr"] = []
                for k in range(2):
                    dEk = np.array(f["/%s/dE" % S["geot"]["truth"][k]][i], dtype=float)
                    nz = np.nonzero(dEk > 0)[0]
                    Lv = step * (nz[-1] + 1) if len(nz) else np.nan
                    u = geo["u"][k]
                    qt = fit_profile.truth_nodes(dEk, env.W, step, delta,
                                                 int(np.ceil(Lv / delta)) + 3 if np.isfinite(Lv) else 3)
                    S["_tr"].append({"Lv": Lv, "tb": end_fit.truth_bins(dEk / env.W, step, delta),
                                     "e10": rg.end_pos(qt, delta, 0.10),
                                     "uxy": float(np.hypot(u[0], u[1])), "uz": float(u[2])})
                S["_cfg"] = []
            # trois configurations du profil final
            for name, endmode, vtx in CONFIGS:
                fit_profile.VTX_BC = vtx
                a.vtx_bc = vtx
                try:
                    if endmode:
                        end_fit.end_chunk(ctx, chunk, a.lam, a)
                        for S in chunk:
                            r, c, sg, mh, ml = S["fin"]
                            S["_cfg"].append({"c": [c[:mh], c[mh:]], "R": list(S["R"]), "Rs": list(S["R_sig"]),
                                              "chi2": float(r[:S["nr"]] @ r[:S["nr"]]) / S["nr"]})
                    else:
                        rg.extend_chunk(ctx, chunk, a.lam, a)
                        items = []
                        for S in chunk:
                            a2 = S["alpha2_f"] if any(d > 0.0 for d in S["dL"]) else None
                            items.append((S, S["p"], a2, [S["Lb"][k] + S["dL"][k] for k in range(2)]))
                        res = rg.evaluate(ctx, items, a.lam)
                        for S, rr in zip(chunk, res):
                            r, c, mh, ml = rr[0], rr[1], rr[4], rr[5]
                            S["_cfg"].append({"c": [c[:mh], c[mh:]], "R": [np.nan, np.nan], "Rs": [np.nan, np.nan],
                                              "chi2": float(r[:S["nr"]] @ r[:S["nr"]]) / S["nr"]})
                finally:
                    fit_profile.VTX_BC = 0
                    a.vtx_bc = 0
            for S in chunk:
                for k in range(2):
                    t = S["_tr"][k]
                    row = [S["event"], k, t["uxy"], t["uz"], t["Lv"], t["e10"]]
                    for cf in S["_cfg"]:
                        ck = cf["c"][k]
                        Rk = cf["R"][k] if np.isfinite(cf["R"][k]) else None
                        fb = end_fit.fitted_bins(ck, delta, Rk)
                        row += [end_fit.end_pos_step(ck, delta, Rk), cf["R"][k], cf["Rs"][k], cf["chi2"]]
                        row += shape_rms(fb, t["tb"], delta, t["Lv"])
                    rows.append(row)
                for key in ("_tr", "_cfg"):
                    S.pop(key, None)
            print("[end_stats] evenements %d-%d : %d fragments, %.0f s"
                  % (c0, min(c0 + a.chunk, i1) - 1, len(rows), time.time() - t0), flush=True)
    finally:
        server.close()
        for ext in ("_req.txt", "_rsp.bin"):
            try:
                os.remove(a.out + ext)
            except OSError:
                pass

    if not rows:
        sys.exit("[end_stats] aucun evenement traite (ecartes : %s)" % skipped)
    T = np.array(rows, dtype=float)
    cols = ["event", "frag", "uxy", "uz", "L_vrai", "e10_vrai"]
    for name, _, _ in CONFIGS:
        cols += ["%s_%s" % (q, name) for q in PER_CFG]
    np.savetxt(a.out + "_end.csv", T, delimiter=",", header=",".join(cols), comments="")

    def col(q, name):
        return T[:, cols.index("%s_%s" % (q, name))]

    L = T[:, 4]
    print("\n=== %d fragments (%d evenements ; ecartes : %s), %.0f s ==="
          % (len(T), len(T) // 2, skipped if skipped else "aucun", time.time() - t0))
    print("\n--- Fin de profil, contre L_vrai (cm) : decalage = mediane ; dispersion et max = |ecart - decalage| ---")
    print(disp_line("e10 de la verite (plancher)", T[:, 5] - L))
    for name, endmode, _ in CONFIGS:
        print(disp_line("%s : e10" % name, col("e10", name) - L))
        if endmode:
            print(disp_line("%s : R" % name, col("R", name) - L))
    print("\n--- Forme : ecart quadratique moyen de l'energie par pas / max de la verite (mediane ; 90 %) ---")
    print("  %-12s" % "" + "".join("%-22s" % z for z in ("vertex (< 1 cm)", "milieu", "fin (dernier cm)", "tout")))
    for name, _, _ in CONFIGS:
        line = "  %-12s" % name
        for z in ZONES:
            v = col("rms_" + z, name)
            v = v[np.isfinite(v)]
            line += "%-22s" % ("%.4f ; %.4f" % (np.median(v), np.percentile(v, 90)) if len(v) else "-")
        print(line)
    print("\n--- Comparaison par fragment a la version actuelle : fraction amelioree ; mediane de (config - actuel) ---")
    for name, _, _ in CONFIGS[1:]:
        line = "  %-12s" % name
        for z in ZONES:
            d = col("rms_" + z, name) - col("rms_" + z, "actuel")
            d = d[np.isfinite(d)]
            line += "%-22s" % ("%3.0f %% ; %+.4f" % (100.0 * np.mean(d < 0.0), np.median(d)) if len(d) else "-")
        print(line)
    print("  chi2/ndl final, medianes : " + ", ".join("%s %.4f" % (n, np.median(col("chi2", n))) for n, _, _ in CONFIGS))
    print("\nTableau : %s_end.csv" % a.out)


if __name__ == "__main__":
    main()
