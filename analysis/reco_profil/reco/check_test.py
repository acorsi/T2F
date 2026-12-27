"""check_test.py : compare une sortie de prod_refine.py a la verite du fichier de drift. Usage : python3 check_test.py X_prod.h5 drift.h5"""
import sys
import h5py
import numpy as np

g, f = h5py.File(sys.argv[1], "r"), h5py.File(sys.argv[2], "r")
at = f["/metadata"].attrs
step, W, delta = float(at["step_size_eff"]), float(at["W"]), float(g.attrs["delta"])
first = int(f["/event_id"][0])
off, val, nn = g["prof_off"][:], g["prof_val"][:], g["n_nodes"][:]
R, e10, KE, eid, cosv = g["R"][:], g["end_pos10"][:], g["frag_KE_true"][:], g["event_id"][:], g["label_cos"][:]
dQ, dR, dE10 = [], [], []
for e in range(len(eid)):
    i = int(eid[e]) - first
    c = val[off[e]:off[e + 1]]
    for k, ck in enumerate((c[:nn[e, 0]], c[nn[e, 0]:])):
        h = "H" if abs(KE[e, k] - f["/H/KE"][i]) <= abs(KE[e, k] - f["/L/KE"][i]) else "L"
        dE = np.array(f["/%s/dE" % h][i], dtype=float)
        # charge du profil ajuste, coupe en R (lineaire entre les noeuds)
        l = delta * np.arange(len(ck))
        x = np.concatenate([l[l < R[e, k]], [min(R[e, k], l[-1])]])
        q = np.interp(x, l, ck)
        Q = float((0.5 * (q[1:] + q[:-1]) * np.diff(x)).sum())
        L = step * len(dE)
        dQ.append(100.0 * (Q * W / dE.sum() - 1.0)); dR.append(10.0 * (R[e, k] - L)); dE10.append(10.0 * (e10[e, k] - L))
print("evenements ecrits : %d, ecartes : %d, end_bad : %d" % (g.attrs["n_written"], g.attrs["n_skipped"], g["end_bad"][:].sum()))
print("chi2 du profil : mediane %.3f, maximum %.3f" % (np.median(g["chi2_prof"]), np.max(g["chi2_prof"])))
print("angle : mediane %.3f deg" % np.degrees(np.median(np.arccos(np.clip(cosv, -1, 1)))))
for name, v, u in (("charge", dQ, "%"), ("R - L vrai", dR, "mm"), ("end_pos10 - L vrai", dE10, "mm")):
    print("%-20s mediane %+.2f  dispersion %.2f  min %+.2f  max %+.2f  %s" % (name, np.nanmedian(v), np.nanstd(v), np.nanmin(v), np.nanmax(v), u))
