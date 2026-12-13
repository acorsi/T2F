#!/usr/bin/env python3
"""
test_end.py : controles de profile_basis_end (format de requete "#fast 2", coupure de la charge en R).
A placer dans le dossier de refine_geom.py (il en importe Server, et geometry_true de fit_profile.py).

Sur un evenement du .h5 (geometrie VRAIE, tous les pads ecrits de l'evenement), le serveur profile_basis_end
recoit plusieurs requetes et on verifie :
  1. "#fast 2" avec R <= 0 (pas de coupure) donne exactement (bit a bit) le resultat de "#fast 1" ;
  2. R pile sur un bord de voxel : R, R + 1e-7 et R - 1e-7 donnent le meme resultat (a ~1e-6 pres) :
     pas de saut quand le voxel partiel apparait ou disparait ;
  3. R balaye un voxel en 11 points : la charge totale de la reponse du fragment 0 varie lineairement
     (ecart a la droite affiche, relatif a la variation sur le voxel) ;
  4. "#fast 3" (seuls les chapeaux m >= m0) : colonnes identiques bit a bit aux lignes m >= m0 de "#fast 2",
     avec et sans coupure, pour les deux fragments et pour un fragment seul (masque).
Le fragment 1 n'est pas coupe (R = -1) dans les tests 2 et 3.

Usage :
  python3 test_end.py sortie.h5 --exe ../build/profile_basis_end --cfg ../drift_from_h5.cfg [--event 8]
"""
import argparse
import os
import struct
import tempfile

import h5py
import numpy as np

from fit_profile import geometry_true
from refine_geom import Server


def write_req(path, step, delta, phase, geo, L, R, pads, ver, mask=3, m0=(0, 0)):
    with open(path, "w") as g:
        g.write("#fast %d\n" % ver)
        g.write("%.10g %.10g %d\n" % (step, delta, 1))
        g.write("%d %d\n" % (0, phase))
        g.write("%.10g %.10g %.10g\n" % tuple(geo["v"]))
        g.write("%d\n" % mask)
        for k in range(2):
            u = geo["u"][k]
            if ver == 3:
                g.write("%.12g %.12g %.12g %.10g %.12g %d\n" % (u[0], u[1], u[2], L[k], R[k], m0[k]))
            elif ver == 2:
                g.write("%.12g %.12g %.12g %.10g %.12g\n" % (u[0], u[1], u[2], L[k], R[k]))
            else:
                g.write("%.12g %.12g %.12g %.10g\n" % (u[0], u[1], u[2], L[k]))
        g.write("%d\n" % len(pads))
        for (pid, j0, nt) in pads:
            g.write("%d %d %d\n" % (pid, j0, nt))


def read_rsp(path, mask=3, m0=(0, 0)):
    with open(path, "rb") as g:
        tag, mh, ml, nr = struct.unpack("<4i", g.read(16))
        nc = (mh - m0[0] if mask & 1 else 0) + (ml - m0[1] if mask & 2 else 0)
        A = np.frombuffer(g.read(8 * nc * nr), dtype="<f8", count=nc * nr).reshape(nc, nr)
    return mh, ml, A.copy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("h5file")
    p.add_argument("--exe", required=True)
    p.add_argument("--cfg", required=True)
    p.add_argument("--exe_args", type=str, default="")
    p.add_argument("--event", type=int, default=8)
    p.add_argument("--delta", type=float, default=0.2)
    p.add_argument("--y_plane", type=float, default=0.0)
    a = p.parse_args()

    f = h5py.File(a.h5file, "r")
    at = f["/metadata"].attrs
    step = float(at["step_size_eff"])
    axis = at["emission_axis"]
    axis = axis.decode() if isinstance(axis, bytes) else str(axis)
    i = a.event
    gt = geometry_true(f, i, axis, a.y_plane)
    if gt is None:
        raise SystemExit("evenement %d : fragments du meme cote du plan, choisir un autre --event" % i)
    phase = int(f["/P/phase"][i])
    pid = np.array(f["/P/pid"][i], dtype=int)
    pk0 = np.array(f["/P/pk0"][i], dtype=int)
    pnt = np.array(f["/P/pnt"][i], dtype=int)
    pads = [(int(pid[k]), int(pk0[k]), int(pnt[k])) for k in range(len(pid)) if pnt[k] > 0]
    Lt = []
    for k in range(2):
        dE = np.array(f["/%s/dE" % gt["truth"][k]][i], dtype=float)
        nz = np.nonzero(dE > 0)[0]
        Lt.append(step * (nz[-1] + 1) if len(nz) else 1.0)
    L = [Lt[0] + 0.5, Lt[1] + 0.5]
    print("[test_end] evenement %d : step_size_eff = %g cm, delta = %g cm, %d pads, L_vrai = %.3f / %.3f cm"
          % (i, step, a.delta, len(pads), Lt[0], Lt[1]))

    tmp = tempfile.mkdtemp(prefix="test_end_")
    req, rsp = os.path.join(tmp, "req.txt"), os.path.join(tmp, "rsp.bin")
    srv = Server(a.exe, a.cfg, a.exe_args.split())

    def run(ver, R, mask=3, m0=(0, 0)):
        write_req(req, step, a.delta, phase, gt, L, R, pads, ver, mask, m0)
        srv.run(req, rsp)
        return read_rsp(rsp, mask, m0)

    ok = True
    try:
        # --- 1. R <= 0 : identique a "#fast 1" ---
        mh, ml, A1 = run(1, [-1.0, -1.0])
        _, _, A2 = run(2, [-1.0, -1.0])
        same = A1.shape == A2.shape and np.array_equal(A1, A2)
        print("1. #fast 2 sans coupure == #fast 1 (bit a bit) : %s   (%d colonnes x %d echantillons)"
              % ("OUI" if same else "NON", A1.shape[0], A1.shape[1]))
        ok &= same

        # --- 2. R sur un bord de voxel ---
        Re = step * round(0.7 * Lt[0] / step)
        _, _, Ae = run(2, [Re, -1.0])
        _, _, Ap = run(2, [Re + 1.0e-7, -1.0])
        _, _, Am = run(2, [Re - 1.0e-7, -1.0])
        top = np.abs(Ae[:mh]).max()
        dp = np.abs(Ap[:mh] - Ae[:mh]).max() / top
        dm = np.abs(Am[:mh] - Ae[:mh]).max() / top
        print("2. R = %.4f cm (bord de voxel) : ecart relatif max  R+1e-7 : %.2e   R-1e-7 : %.2e   (attendu <~ 1e-5)"
              % (Re, dp, dm))
        ok &= (dp < 1.0e-4 and dm < 1.0e-4)
        # le fragment 1 (non coupe) ne doit pas bouger
        d1 = np.abs(Ae[mh:] - A1[mh:]).max()
        print("   fragment 1 non coupe : ecart max a la reference = %.3g (attendu 0)" % d1)
        ok &= (d1 == 0.0)

        # --- 3. balayage d'un voxel ---
        Rs = Re + step * np.linspace(0.0, 1.0, 11)
        Q = []
        for R in Rs:
            _, _, A = run(2, [R, -1.0])
            Q.append(float(A[:mh].sum()))
        Q = np.array(Q)
        lin = Q[0] + (Q[-1] - Q[0]) * np.linspace(0.0, 1.0, 11)
        dev = np.abs(Q - lin).max() / max(abs(Q[-1] - Q[0]), 1e-300)
        print("3. balayage de R sur un voxel [%.4f, %.4f] cm : somme de la reponse du fragment 0" % (Rs[0], Rs[-1]))
        for R, q in zip(Rs, Q):
            print("     R = %.5f   somme = %.8g" % (R, q))
        print("   ecart a la variation lineaire / variation sur le voxel : %.2e  (attendu petit, <~ 1e-2)" % dev)
        print("   variation sur le voxel / somme totale : %.2e" % (abs(Q[-1] - Q[0]) / max(abs(Q[0]), 1e-300)))
        ok &= (dev < 0.05)

        # --- 4. "#fast 3" contre "#fast 2" ---
        m0 = (max(mh - 6, 1), max(ml - 5, 1))
        ok4 = True
        for Rc in ([-1.0, -1.0], [Re + 0.3 * step, Lt[1] - 0.25]):
            mh2, ml2, B2 = run(2, Rc)
            _, _, B3 = run(3, Rc, 3, m0)
            ref = np.vstack([B2[m0[0]:mh2], B2[mh2 + m0[1]:]])
            ok4 &= (B3.shape == ref.shape and np.array_equal(B3, ref))
            _, _, B3m = run(3, Rc, 2, m0)            # fragment 1 seul
            ok4 &= np.array_equal(B3m, B2[mh2 + m0[1]:])
        print("4. #fast 3 (m0 = %d / %d) == lignes m >= m0 de #fast 2 (bit a bit, avec et sans coupure, masque) : %s"
              % (m0[0], m0[1], "OUI" if ok4 else "NON"))
        ok &= ok4
    finally:
        srv.close()
        for fn in (req, rsp):
            try:
                os.remove(fn)
            except OSError:
                pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass
    print("[test_end] %s" % ("TOUS LES CONTROLES PASSENT" if ok else "ATTENTION : au moins un controle echoue"))


if __name__ == "__main__":
    main()
