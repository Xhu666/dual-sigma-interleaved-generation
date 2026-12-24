"""Rebuild the local QM9 generator splits from qm9.sdf and qm9.sdf.csv."""
import argparse
import ast
import csv
import json
import math
from pathlib import Path
import re

import numpy as np
from rdkit import Chem, RDLogger

from src.qm9_ablation import AT, TOK


def molecule_id(name):
    return int(re.search(r"\d+", name).group())


def prepare(raw, out):
    with (raw / "qm9.sdf.csv").open(encoding="utf-8") as table:
        alpha = {molecule_id(r["mol_id"]): float(r["alpha"]) for r in csv.DictReader(table)}

    RDLogger.DisableLog("rdApp.*")
    rows = []
    for mol in Chem.SDMolSupplier(str(raw / "qm9.sdf"), removeHs=False):
        if mol is None:
            continue
        try:
            idx = molecule_id(mol.GetProp("_Name"))
            smiles = Chem.MolToSmiles(mol, canonical=True, allHsExplicit=True)
            tokens = TOK.findall(smiles)
            # Match coordinates to RDKit's canonical SMILES atom order.
            order = ast.literal_eval(mol.GetProp("_smilesAtomOutputOrder"))
            if len(order) != mol.GetNumAtoms() or sum(bool(AT.fullmatch(t)) for t in tokens) != len(order):
                continue
            xyz = mol.GetConformer().GetPositions()[order]
            if np.isfinite(xyz).all() and math.isfinite(alpha[idx]):
                rows.append([idx, alpha[idx], tokens, xyz.tolist()])
        except (KeyError, ValueError, RuntimeError, AttributeError):
            continue

    rows.sort(key=lambda r: r[0])
    indices = np.random.RandomState(42).permutation(len(rows))
    n = len(rows) // 10
    train, valid, test = np.split(indices, [len(rows) - 2 * n, len(rows) - n])
    reserve, train = np.split(train, [len(train) // 2])
    splits = {k: [rows[i] for i in ids] for k, ids in (("train", train), ("valid", valid), ("test", test))}
    manifest = json.loads((Path(__file__).parent / "data/split-manifest.json").read_text())
    for key, group in [*splits.items(), ("classifier_reserve", [rows[i] for i in reserve])]:
        if [r[0] for r in group] != manifest[key]:
            raise ValueError(f"{key} IDs differ from the archived split. Check the input files and RDKit version.")
        print(key, len(group))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "prepared.json").open("x", encoding="utf-8") as f:
        json.dump(splits, f, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "work/rebuilt")
    args = parser.parse_args()
    prepare(args.raw, args.out)
