"""
prod_io.py : ecriture et fusion des fichiers de sortie HDF5 du mode production (prod_refine.py).
Ne depend que de numpy et h5py.

Contenu d'un fichier (n evenements ; fragment 0 = demi-plan y > y_plane, fragment 1 = demi-plan y < y_plane) :
  event_index (n)      indice de l'evenement dans le fichier d'entree
  event_id (n)         /event_id du fichier d'entree
  vertex (n,3)         x, y (= y_plane), z du vertex (cm)
  u0, u1 (n,3)         direction unitaire (ux, uy, uz) des fragments 0 et 1
  params (n,6)         x, z, a0, m0, a1, m1 (parametres ajustes ; a = azimut, m = uz / uxy)
  chi2_start (n)       chi2/ndl de la geometrie de depart (lissage de la phase geometrie)
  chi2_geom (n)        chi2/ndl de la geometrie affinee (meme lissage)
  chi2_prof (n)        chi2/ndl du profil final
  n_iter (n)           iterations de l'affinage de la geometrie
  L_base (n,2)         longueur (cm) de chaque fragment avant rallonge
  dL (n,2)             rallonge (cm)
  not_contained (n,2)  1 = fin de profil non contenue apres rallonge
  tail_ratio (n,2)     moyenne des derniers noeuds / maximum du profil
  tail_sigma (n,2)     ecart-type de cette moyenne / maximum
  n_nodes (n,2)        nombre de noeuds SAUVES de chaque fragment (apres troncature de fin, voir plus bas)
  end_pos10, end_pos25 (n,2)  position (cm, depuis le vertex) ou le profil passe sous 10 % (25 %) de son maximum
                       (interpolation lineaire entre noeuds ; nan si non mesurable)
  n_cut (n,2)          noeuds de fin retires par la troncature
  n_grid (n,2)         noeuds de la grille ajustee (= n_nodes + n_cut)
  n_pos_cut (n,2)      noeuds > 0 parmi les noeuds retires (charge isolee apres un zero : artefact, doit rester rare)
  frag_Z, frag_A (n,2) Z et A (verite de simulation) du fragment 0 et du fragment 1, ajoutes APRES la reconstruction ;
                       -1 si le fichier d'entree n'a pas de /H, /L
  frag_KE_true (n,2)   energie cinetique vraie (MeV) des fragments 0 et 1 (NaN si pas de labels)
  label_cos (n,2)      cosinus entre la direction reconstruite et la direction vraie du fragment 0 et du fragment 1
                       (controle de l'attribution ; NaN si pas de labels)
  R, R_sig (n,2)       fin en marche (--end_fit 1) : fin de la charge (cm, depuis le vertex, le long de la trace) et son
                       ecart-type ; NaN en mode d'origine
  n_iter_R (n)         iterations de l'ajustement de R (0 en mode d'origine)
  end_bad (n)          1 = la fin en marche degrade le chi2 (chi2_prof - chi2_geom > END_BAD_DCHI2) : R probablement faux
  prof_off (n+1)       prof_val[prof_off[e] : prof_off[e+1]] = noeuds du fragment 0 puis du fragment 1 de l'evenement e
  prof_val, prof_sig   dE/dx aux noeuds (e-/cm, comme le serveur) et ecart-type (non contraint)
                       noeud m a l = m * delta depuis le vertex.
Troncature de fin (version "prod_refine 3") : le profil sauve s'arrete au dernier noeud positif ; on coupe au premier
noeud <= 0 apres le maximum (c >= 0 : zeros exacts de NNLS) et tout ce qui suit. Les noeuds coupes n'ont aucune charge,
sauf n_pos_cut (artefacts) : l'integrale du profil sauve est celle de la grille ajustee, moins ces artefacts.
L_base, dL, not_contained, tail_ratio, tail_sigma decrivent la grille ajustee (avant troncature).
Fin en marche (version "prod_refine 4", --end_fit 1) : le profil vaut l'interpolation lineaire des noeuds pour l < R et 0
au-dela ; le dernier noeud sauve peut etre au-dela de R (il fixe seulement la pente entre le noeud precedent et R).
end_pos10 / end_pos25 sont alors mesures sur ce profil coupe en R. dL = max(0, R - L_base) ; not_contained = R a atteint
sa borne haute (L_base + ext_max) ; tail_ratio, tail_sigma = NaN (le test de queue n'a plus de sens).
Version "prod_refine 5" : nouveau depart de R (end_fit.start_R), champ end_bad, et attributs d'intervalle :
  first_event, last_event   evenements traites (numeros globaux = /event_id), ecartes compris
  n_written, n_skipped      evenements ecrits et ecartes ; leur somme = last_event - first_event + 1
  source_first, source_last evenements contenus dans le fichier de drift traite ; n_events_input : dans le fichier T2F
  drift_md5                 empreinte de la configuration de drift (voir config_md5)
Dans un fichier fusionne a partir de plusieurs fichiers de drift, event_index vaut event_id (attribut event_index_global = 1).
Les fichiers "prod_refine 3" n'ont pas R, R_sig, n_iter_R : ne pas les fusionner avec des fichiers "prod_refine 4".
Attributs : delta (cm), lam, lam_end_fac, lam_end_zone, y_plane, convention, version, truncation, end_fit, vtx_bc,
end_mono, end_scan, end_lam_fac.
"""
import hashlib

import h5py
import numpy as np

PER_EVENT = ["event_index", "event_id", "vertex", "u0", "u1", "params", "chi2_start", "chi2_geom", "chi2_prof",
             "n_iter", "L_base", "dL", "not_contained", "tail_ratio", "tail_sigma", "n_nodes",
             "end_pos10", "end_pos25", "n_cut", "n_grid", "n_pos_cut",
             "frag_Z", "frag_A", "frag_KE_true", "label_cos", "R", "R_sig", "n_iter_R", "end_bad"]
SHAPES = {"event_index": (), "event_id": (), "vertex": (3,), "u0": (3,), "u1": (3,), "params": (6,), "chi2_start": (),
          "chi2_geom": (), "chi2_prof": (), "n_iter": (), "L_base": (2,), "dL": (2,), "not_contained": (2,),
          "tail_ratio": (2,), "tail_sigma": (2,), "n_nodes": (2,),
          "end_pos10": (2,), "end_pos25": (2,), "n_cut": (2,), "n_grid": (2,), "n_pos_cut": (2,),
          "frag_Z": (2,), "frag_A": (2,), "frag_KE_true": (2,), "label_cos": (2,), "R": (2,), "R_sig": (2,), "n_iter_R": (), "end_bad": ()}
DTYPES = {"event_index": "i8", "event_id": "i8", "n_iter": "i4", "not_contained": "i1", "n_nodes": "i4",
          "n_cut": "i4", "n_grid": "i4", "n_pos_cut": "i4", "frag_Z": "i4", "frag_A": "i4", "n_iter_R": "i4", "end_bad": "i1"}

END_BAD_DCHI2 = 0.05   # end_bad = 1 si chi2_prof - chi2_geom depasse cette valeur


def empty_arrays():
    d = {}
    for k in PER_EVENT:
        d[k] = np.zeros((0,) + SHAPES[k], dtype=DTYPES.get(k, "f8"))
    d["prof_off"] = np.zeros(1, dtype="i8")
    d["prof_val"] = np.zeros(0)
    d["prof_sig"] = np.zeros(0)
    return d


def write_file(path, d, attrs):
    with h5py.File(path, "w") as f:
        for k, v in d.items():
            f.create_dataset(k, data=v, compression="gzip", compression_opts=4) if v.size > 1000 else f.create_dataset(k, data=v)
        for k, v in attrs.items():
            f.attrs[k] = v


# cles du .cfg de drift qui peuvent changer d'une tranche a l'autre sans changer la physique
CFG_FREE = ("input_file", "output_file", "n_events", "first_event", "events_per_file", "n_threads", "chunk_size")


def config_md5(at):
    """empreinte de la configuration de drift (attributs de /metadata) : config_text sans commentaires ni CFG_FREE,
    plus les conditions de T2F (t2f_*). Deux tranches fusionnables ont la meme."""
    txt = at["config_text"] if "config_text" in at else ""
    txt = txt.decode() if isinstance(txt, bytes) else str(txt)
    keys = {}
    for ln in txt.split("\n"):
        ln = ln.split("#", 1)[0]
        if "=" in ln:
            k, v = [s.strip() for s in ln.split("=", 1)]
            if k not in CFG_FREE:
                keys[k] = v
    for k in at:
        if k.startswith("t2f_"):
            keys[k] = repr(float(at[k]))
    return hashlib.md5("\n".join("%s=%s" % (k, keys[k]) for k in sorted(keys)).encode()).hexdigest()


def source_range(f):
    """(premier, dernier) evenement global contenus dans un fichier de drift ouvert, et nombre d'evenements du fichier T2F
    (None si inconnu : fichier de drift anterieur aux tranches)"""
    at = f["/metadata"].attrs
    ids = f["/event_id"]
    first, last = int(ids[0]), int(ids[ids.shape[0] - 1])
    if last - first + 1 != ids.shape[0]:
        raise ValueError("/event_id n'est pas une suite continue")
    return first, last, (int(at["n_events_input"]) if "n_events_input" in at else None)


def merge_files(out, files, extra=None, global_index=False):
    """concatene des fichiers de tranche (dans l'ordre donne) ; renvoie le nombre d'evenements"""
    parts = []
    attrs = None
    for fn in files:
        with h5py.File(fn, "r") as f:
            if attrs is None:
                attrs = dict((k, f.attrs[k]) for k in f.attrs)
            parts.append(dict((k, np.array(f[k])) for k in f.keys()))
            parts[-1]["_at"] = dict((k, f.attrs[k]) for k in f.attrs)
    d = empty_arrays()
    if parts:
        for k in PER_EVENT + ["prof_val", "prof_sig"]:
            d[k] = np.concatenate([p[k] for p in parts])
        offs, base = [np.zeros(1, dtype="i8")], 0
        for p in parts:
            offs.append(p["prof_off"][1:] + base)
            base += int(p["prof_off"][-1])
        d["prof_off"] = np.concatenate(offs)
    attrs = {} if attrs is None else attrs
    if "first_event" in attrs:                     # intervalle du fichier fusionne (sinon : anciens fichiers)
        attrs["first_event"] = min(p["_at"]["first_event"] for p in parts)
        attrs["last_event"] = max(p["_at"]["last_event"] for p in parts)
        attrs["n_written"] = len(d["event_index"])
        attrs["n_skipped"] = sum(int(p["_at"]["n_skipped"]) for p in parts)
        attrs.pop("start", None)
    if global_index:
        d["event_index"] = d["event_id"].copy()
        attrs["event_index_global"] = 1
    attrs.update(extra or {})
    write_file(out, d, attrs)
    return len(d["event_index"])
