"""Download QMOF (if needed) and turn every structure into a graph.

Run:  python -m scripts.prepare
"""
import hashlib
import json
import os
import re
import shutil
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from pymatgen.core import Structure

from mofgap.baseline import describe
from mofgap.graph import build_graph, read_qmof_cif
from mofgap.paths import PROCESSED, RAW

ARTICLE = "https://api.figshare.com/v2/articles/13147324/versions/18"
MEMBERS = ["qmof.csv", "relaxed_structures.zip"]


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    if all((RAW / m).exists() for m in MEMBERS):
        return
    archive = RAW / "qmof_database.zip"
    if not archive.exists():
        with urllib.request.urlopen(ARTICLE) as r:
            info = next(f for f in json.load(r)["files"] if f["name"] == archive.name)
        print(f"Downloading {info['size'] / 1e6:.0f} MB ...")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(info["download_url"], partial)
        with open(partial, "rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != info["computed_md5"]:
                raise RuntimeError("Checksum mismatch, please run again.")
        partial.rename(archive)
    with zipfile.ZipFile(archive) as z:
        for m in MEMBERS:
            with z.open(f"qmof_database/{m}") as src, open(RAW / m, "wb") as dst:
                shutil.copyfileobj(src, dst)


def convert(item):
    name, text = item
    lattice, species, coords = read_qmof_cif(text)
    z, index, distance = build_graph(Structure(lattice, species, coords))
    return name, z.astype(np.uint8), index.astype(np.int16), distance, describe(z, lattice.volume)


def composition_key(formula: str) -> str:
    """Order-independent reduced formula, used to keep look-alikes in one split."""
    return " ".join(sorted(re.findall(r"[A-Z][a-z]?[\d.]*", formula)))


def structures():
    with zipfile.ZipFile(RAW / "relaxed_structures.zip") as z:
        for name in z.namelist():
            if name.endswith(".cif"):
                yield name.split("/")[-1][:-4], z.read(name).decode()


def main():
    download()
    table = pd.read_csv(RAW / "qmof.csv", low_memory=False).set_index("qmof_id")
    with ProcessPoolExecutor(min(12, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(convert, structures(), chunksize=64))
    ids, z, index, distance, features = zip(*rows)
    table = table.loc[list(ids)]
    assert all(len(a) == n for a, n in zip(z, table["info.natoms"])), "atom count mismatch"
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez(
        PROCESSED / "graphs.npz", ids=np.array(ids), z=np.concatenate(z),
        index=np.concatenate(index), distance=np.concatenate(distance),
        offset=np.cumsum([0, *map(len, z)]), features=np.stack(features),
        bandgap=table["outputs.pbe.bandgap"].to_numpy(np.float32),
        groups=np.array([composition_key(f) for f in table["info.formula_reduced"]]))
    print(f"{len(ids)} crystals, {sum(map(len, z))} atoms -> {PROCESSED / 'graphs.npz'}")


if __name__ == "__main__":
    main()
