# Some of the code comes from the GMUM repository, UJ - https://github.com/gmum/MLinPL2019_cheminfo_workshops

import os
import torch
import yaml
import random
import operator
import numpy as np
import pandas as pd

from pathlib import Path
from typing import Tuple
from rdkit.Chem import MolFromSmiles
from torch.utils.data import Dataset, ConcatDataset, Subset
from torch_geometric.data import Data
from .neural_fp import bondAttributes, fillBondType_dic, fillAtomType_dic, molToGraph


def get_configs(dataset_number: int = 1) -> Tuple:
    assert dataset_number in list(range(1,8))
    with open('notebook_configs.yml', 'r') as file:
        configs = yaml.safe_load(file)
    conf = configs['dataset'+str(dataset_number)]
    path = conf['path']
    task = conf['task']
    dataset_name = conf['dataset_name']
    return path, task, dataset_name


def save_transformed_data(
    datasets: dict,
    columns: list,
    folder_path: str,
    choice: str,
    random_seed: int | None = None,
) -> dict[str, int]:
    """Serialize one TDC split and return the number of graphs per partition.

    ``random_seed`` controls only the size-matched comparison subset.  Passing
    it explicitly keeps data generation independent of Python's global random
    state.
    """

    missing_partitions = {"train", "valid", "test"} - set(datasets)
    if missing_partitions:
        raise ValueError(f"Missing split partitions: {sorted(missing_partitions)}")
    if len(columns) != 2:
        raise ValueError("columns must contain exactly the SMILES and target columns")

    path = Path(folder_path) / "data"
    path.mkdir(parents=True, exist_ok=True)

    counts = {}
    for key in ("train", "valid", "test"):
        missing_columns = set(columns) - set(datasets[key].columns)
        if missing_columns:
            raise ValueError(f"{key} is missing columns: {sorted(missing_columns)}")
        target_name = key + '_' + choice
        data = datasets[key][columns]
        data.to_csv(path / f'{target_name}_filtered.csv', index=False)
        full_dataframe = load_dataset(path, target_name, 'filtered')

        data_pg = transform_dataset_pg(full_dataframe)
        validate_transformed_dataset(data_pg)
        torch.save(data_pg, path / f'{target_name}_transformed.pt')
        counts[key] = len(data_pg)

    train_set = torch.load(path / f'train_{choice}_transformed.pt', weights_only=False)
    valid_set = torch.load(path / f'valid_{choice}_transformed.pt', weights_only=False)
    test_set = torch.load(path / f'test_{choice}_transformed.pt', weights_only=False)

    # combine training and validation datasets for future model training
    combined_name = 'combined_' + choice
    subset_name = 'subset_' + choice
    # choose a random sample of size of the test dataset
    rng = random.Random(random_seed)
    subset_ind = rng.sample(range(len(train_set) + len(valid_set)), len(test_set))

    data_pg = ConcatDataset([train_set, valid_set])
    data_sub_pg = Subset(data_pg, subset_ind)
    torch.save(data_pg, path / f'{combined_name}_transformed.pt')
    torch.save(data_sub_pg, path / f'{subset_name}_transformed.pt')
    counts.update(combined=len(data_pg), subset=len(data_sub_pg))
    return counts


def load_dataset(path, target_name, name):
    filename = target_name.lower() + '_' + name + '.csv'
    filepath = os.path.join(path, filename)
    x, y, target, _ = load_data_from_df(filepath, target_name)
    data_set = construct_dataset(x, y, target)
    data_set = MolDataset(data_set)
    return data_set


def load_data_from_df(dataset_path, target):
    data_df = pd.read_csv(dataset_path)
    if data_df.shape[1] != 2:
        raise ValueError(
            f"Expected exactly two columns (SMILES, target) in {dataset_path}, "
            f"found {list(data_df.columns)}"
        )
    
    data_x = data_df.iloc[:, 0].values
    data_y = data_df.iloc[:, 1].values

    if data_y.dtype == np.float64:
        data_y = data_y.astype(np.float32)
    
    x_all, y_all, target, mol_sizes = load_data_from_smiles(data_x, data_y, target)

    return (x_all, y_all, target, mol_sizes)


def load_data_from_smiles(smiles, labels, target, bondtype_freq =20, atomtype_freq =10):
    bondtype_dic = {}
    atomtype_dic = {}
    for smile in smiles:
        try:
            mol = MolFromSmiles(smile)
            bondtype_dic = fillBondType_dic(mol, bondtype_dic)
            atomtype_dic = fillAtomType_dic(mol, atomtype_dic)
        except AttributeError:
            pass
        else:
            pass

    sorted_bondtype_dic = sorted(bondtype_dic.items(), key=operator.itemgetter(1))
    sorted_bondtype_dic.reverse()
    bondtype_list_order = [ele[0] for ele in sorted_bondtype_dic]
    bondtype_list_number = [ele[1] for ele in sorted_bondtype_dic]

    filted_bondtype_list_order = []
    for i in range(0, len(bondtype_list_order)):
        if bondtype_list_number[i] > bondtype_freq:
            filted_bondtype_list_order.append(bondtype_list_order[i])
    filted_bondtype_list_order.append('Others')

    sorted_atom_types_dic = sorted(atomtype_dic.items(), key=operator.itemgetter(1))
    sorted_atom_types_dic.reverse()
    atomtype_list_order = [ele[0] for ele in sorted_atom_types_dic]
    atomtype_list_number = [ele[1] for ele in sorted_atom_types_dic]

    filted_atomtype_list_order = []
    for i in range(0, len(atomtype_list_order)):
        if atomtype_list_number[i] > atomtype_freq:
            filted_atomtype_list_order.append(atomtype_list_order[i])
    filted_atomtype_list_order.append('Others')

    # print('filted_atomtype_list_order: {}, \n filted_bondtype_list_order: {}'.format(filted_atomtype_list_order, filted_bondtype_list_order))

    # mol to graph
    i = 0
    mol_sizes = []
    x_all = []
    y_all = []
    # print('Transfer mol to matrices')
    invalid = []
    for mol_num, (smile, label) in enumerate(zip(smiles, labels)):
        try:
            mol = MolFromSmiles(smile)
            if mol is None:
                raise ValueError("RDKit returned no molecule")

            (afm, adj) = molToGraph(mol, filted_bondtype_list_order, filted_atomtype_list_order).dump_as_matrices_Att()
            x_all.append([afm, adj, smile])
            y_all.append([label])
            mol_sizes.append(adj.shape[0])
        except (AttributeError, RuntimeError, ValueError) as error:
            invalid.append((mol_num, str(smile), str(error)))

    if invalid:
        preview = "; ".join(
            f"row {row} ({smile!r}): {error}" for row, smile, error in invalid[:5]
        )
        raise ValueError(
            f"Failed to featurize {len(invalid)} of {len(smiles)} molecules. {preview}"
        )

    return (x_all, y_all, target, mol_sizes)


class MolDatum():
    """
        Class that represents a train/validation/test datum
        - self.label: 0 neg, 1 pos -1 missing for different target.
    """
    def __init__(self, x, label, target, index):
        self.smiles = x[2]
        self.adj = x[1]
        self.afm = x[0]
        self.label = label
        self.target = target
        self.index = index

        
def construct_dataset(x_all, y_all, target):
    output = []
    for i in range(len(x_all)):
        output.append(MolDatum(x_all[i], y_all[i], target, i))
    return(output)


class MolDataset(Dataset):
    """
    Class that represents a train/validation/test dataset that's readable for PyTorch
    Note that this class inherits torch.utils.data.Dataset
    """

    def __init__(self, data_list):
        """
        @param data_list: list of MolDatum
        """
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, key):
        """
        Triggered when you call dataset[i]
        """
        adj, afm, smiles = self.data_list[key].adj, self.data_list[key].afm, self.data_list[key].smiles
        label = self.data_list[key].label
        return (adj, afm, smiles, label)


def get_edge_indices(adj):
    """
    A function which takes in an adjacency matrix (with an Identity matrix added to it, so it contains "self-loops")
    and returns a list of existing directed edges. For a symmetric molecular adjacency matrix, both (i,j) and
    (j,i) are returned so that message passing can occur in both directions.
    
    :param adj: adjacency matrix for collection of edges between the neighbours
    :return: a list of existing edges with respect to symmetry
    """
    adjacency = np.asarray(adj)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"Expected a square adjacency matrix, got {adjacency.shape}")
    return [tuple(index) for index in np.argwhere(adjacency != 0)]


def transform_molecule_pg(mol):
    """
    A function which takes in a mol representation of a molecule and returns its graph representation.
    
    :param mol: a tuple (adjacency matrix, node feature matrix, label) - data containing mol representation of a molecule
    :return: Data object, representing the molecule via a graph structure
    """
    adj = mol[0]
    afm = mol[1]
    smiles = mol[2]
    label = mol[3]
        
    x = torch.as_tensor(afm, dtype=torch.float32)
    y = torch.as_tensor(label, dtype=torch.float32)
    edges = get_edge_indices(adj)
    edge_index = torch.as_tensor(edges, dtype=torch.long).t().contiguous()
    rdkit_mol = MolFromSmiles(smiles)
    if rdkit_mol is None:
        raise ValueError(f"Cannot reconstruct bond features for {smiles!r}")
    edge_features = []
    for source, target in edges:
        if source == target:
            edge_features.append(np.zeros(8, dtype=np.float32))
            continue
        bond = rdkit_mol.GetBondBetweenAtoms(int(source), int(target))
        if bond is None:
            raise ValueError(f"Adjacency contains a non-bond edge ({source}, {target})")
        edge_features.append(bondAttributes(bond))
    edge_attr = torch.as_tensor(np.stack(edge_features), dtype=torch.float32)

    return Data(x=x, y=y, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)


def transform_dataset_pg(dataset):
    """
    A function which takes in a dataset of molecules (in a mol representation) and returns a list of these molecules
    each in a graph representation.
    
    :param dataset: an object of src.data_utils.MolDataset class, containing molecules in a mol representation
    :return: a list of molecules represented with graph structures
    """
    
    dataset_pg = []
    
    for mol in dataset:
        dataset_pg.append(transform_molecule_pg(mol))
        
    return dataset_pg

def validate_transformed_dataset(dataset) -> None:
    if not dataset:
        raise ValueError("A transformed dataset must not be empty")
    feature_dim = int(dataset[0].x.shape[1])
    for index, graph in enumerate(dataset):
        if graph.x.ndim != 2 or graph.x.shape[1] != feature_dim:
            raise ValueError(f"Graph {index} has inconsistent node features: {graph.x.shape}")
        if not torch.isfinite(graph.x).all() or not torch.isfinite(graph.y).all():
            raise ValueError(f"Graph {index} contains non-finite features or targets")
        if graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
            raise ValueError(f"Graph {index} has invalid edge_index shape")
        if graph.edge_attr.shape != (graph.edge_index.shape[1], 8):
            raise ValueError(f"Graph {index} has invalid edge_attr shape {graph.edge_attr.shape}")
        if not torch.isfinite(graph.edge_attr).all():
            raise ValueError(f"Graph {index} contains non-finite bond features")
        edges = {tuple(edge) for edge in graph.edge_index.t().tolist()}
        missing_reverse = [(source, target) for source, target in edges if (target, source) not in edges]
        if missing_reverse:
            raise ValueError(
                f"Graph {index} is not undirected; missing reverse edge for {missing_reverse[0]}"
            )
