from FPSim2 import FPSim2Engine
from FPSim2.io import create_db_file
from FPSim2.io.chem import (
    smi_mol_supplier,
    sdf_mol_supplier,
    it_mol_supplier,
    get_mol_supplier,
    get_bounds_range,
    build_fp,
)
from rdkit import Chem, DataStructs
import math
import tables as tb
import os

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

with tb.open_file(os.path.join(TESTS_DIR, "data/test.h5"), mode="r") as fp_file:
    fps = fp_file.root.fps[:]
    num_fields = len(fps[0])
    fps = fps.view("<u8")
    fps = fps.reshape(int(fps.size / num_fields), num_fields)
    popcnt_bins = fp_file.root.config[4]

smiles_list = [
    ["Cc1cc(-n2ncc(=O)[nH]c2=O)ccc1C(=O)c1ccccc1Cl", 1],
    ["Cc1cc(-n2ncc(=O)[nH]c2=O)ccc1C(=O)c1ccc(C#N)cc1", 2],
    ["Cc1cc(-n2ncc(=O)[nH]c2=O)cc(C)c1C(O)c1ccc(Cl)cc1", 3],
    ["Cc1ccc(C(=O)c2ccc(-n3ncc(=O)[nH]c3=O)cc2)cc1", 4],
    ["Cc1cc(-n2ncc(=O)[nH]c2=O)ccc1C(=O)c1ccc(Cl)cc1", 5],
    ["Cc1cc(-n2ncc(=O)[nH]c2=O)ccc1C(=O)c1ccccc1", 6],
    ["Cc1cc(Br)ccc1C(=O)c1ccc(-n2ncc(=O)[nH]c2=O)cc1Cl", 7],
    ["O=C(c1ccc(Cl)cc1Cl)c1ccc(-n2ncc(=O)[nH]c2=O)cc1Cl", 8],
    ["CS(=O)(=O)c1ccc(C(=O)c2ccc(-n3ncc(=O)[nH]c3=O)cc2Cl)cc1", 9],
    ["c1cc2cc(c1)-c1cccc(c1)C[n+]1ccc(c3ccccc31)NCCCCCCCCCCNc1cc[n+](c3ccccc13)C2", 10]
]


def test_suppliers():
    smi_file = os.path.join(TESTS_DIR, "data/10mols.smi")

    smi_mols = []
    for idx, mol in smi_mol_supplier(smi_file):
        smi_mols.append(Chem.MolToSmiles(mol))

    sdf_file = os.path.join(TESTS_DIR, "data/10mols.sdf")
    sdf_mols = [
        Chem.MolToSmiles(x[1])
        for x in sdf_mol_supplier(sdf_file, mol_id_prop="mol_id")
    ]
    sdfgz_file = os.path.join(TESTS_DIR, "data/10mols.sdf.gz")
    sdfgz_mols = [
        Chem.MolToSmiles(x[1])
        for x in sdf_mol_supplier(sdfgz_file, mol_id_prop="mol_id")
    ]
    it_mols = [
        Chem.MolToSmiles(x[1]) for x in it_mol_supplier(smiles_list, mol_format='smiles')
    ]
    mols = []
    for smi, idx in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            mols.append([mol, idx])
    
    rd_it_mols = []
    for idx, mol in it_mol_supplier(mols, mol_format='rdkit'):
        rd_it_mols.append(Chem.MolToSmiles(mol))

    assert smi_mols == sdf_mols == sdfgz_mols == it_mols == rd_it_mols
    assert (
        len(smi_mols)
        == len(sdf_mols)
        == len(sdfgz_mols)
        == len(it_mols)
        == len(rd_it_mols)
        == len(smiles_list)
    )


def test_get_mol_supplier():
    assert get_mol_supplier("aaa.sdf") == sdf_mol_supplier
    assert get_mol_supplier("aaa.sdf.gz") == sdf_mol_supplier
    assert get_mol_supplier("aaa.smi") == smi_mol_supplier
    assert get_mol_supplier(smiles_list) == it_mol_supplier


def test_get_bounds_range():
    assert get_bounds_range(
        query=fps[0],
        threshold=0.7,
        a=0,
        b=0,
        ranges=popcnt_bins,
        search_type="tanimoto",
    ) == (0, 10)


def test_build_fp():
    rdmol = Chem.MolFromSmiles(smiles_list[0][0])
    fp = build_fp(rdmol, "Morgan", {"radius": 2, "fpSize": 2048}, 42)
    assert fp == (
        42,
        18014398510563328,
        1152991873351024640,
        0,
        4194304,
        4398046511136,
        8798240636960,
        0,
        0,
        18432,
        0,
        9007199254740992,
        512,
        16777216,
        70368745226240,
        16778240,
        562949953421312,
        1610612736,
        9223372174293729280,
        98304,
        4398046511104,
        1152921504606846976,
        17592320327680,
        16777216,
        1,
        0,
        0,
        17593259786272,
        72567767433216,
        1073741832,
        70368744177668,
        0,
        72057594037927936,
        45,
    )


def test_rdkit_pattern_fp_size(tmp_path):
    smi_a = "Oc1ncccc1"
    smi_b = "O=c1cccc[nH]1"
    mol_a = Chem.MolFromSmiles(smi_a)
    mol_b = Chem.MolFromSmiles(smi_b)

    db_1024 = str(tmp_path / "pattern_1024.h5")
    create_db_file(
        [[smi_a, 1], [smi_b, 2]],
        db_1024,
        "smiles",
        "RDKitPattern",
        {"fpSize": 1024},
    )
    fpe_1024 = FPSim2Engine(db_1024)
    assert fpe_1024.fps.shape == (2, 18)  # mol_id + 16 uint64 words + popcnt
    expected_1024 = DataStructs.TanimotoSimilarity(
        Chem.PatternFingerprint(mol_a, fpSize=1024),
        Chem.PatternFingerprint(mol_b, fpSize=1024),
    )
    res_1024 = dict(fpe_1024.similarity(smi_a, 0.0))
    assert math.isclose(res_1024[2], expected_1024, rel_tol=1e-6)


def test_rdkit_pattern_tautomer_fingerprints(tmp_path):
    smi_a = "Oc1ncccc1"
    smi_b = "O=c1cccc[nH]1"
    mol_a = Chem.MolFromSmiles(smi_a)
    mol_b = Chem.MolFromSmiles(smi_b)

    db_taut = str(tmp_path / "pattern_taut.h5")
    create_db_file(
        [[smi_a, 1], [smi_b, 2]],
        db_taut,
        "smiles",
        "RDKitPattern",
        {"fpSize": 2048, "tautomerFingerprints": True},
    )
    fpe_taut = FPSim2Engine(db_taut)
    expected_taut = DataStructs.TanimotoSimilarity(
        Chem.PatternFingerprint(mol_a, fpSize=2048, tautomerFingerprints=True),
        Chem.PatternFingerprint(mol_b, fpSize=2048, tautomerFingerprints=True),
    )
    res_taut = dict(fpe_taut.similarity(smi_a, 0.0))
    assert math.isclose(res_taut[2], expected_taut, rel_tol=1e-6)
