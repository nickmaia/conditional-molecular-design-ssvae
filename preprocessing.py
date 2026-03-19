import torch
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors, QED


def get_property(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return 'invalid'
        return [
            Descriptors.ExactMolWt(mol),
            Descriptors.MolLogP(mol),
            QED.qed(mol)
        ]

    except Exception as e:
        return 'invalid'

def canonocalize(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)

    except Exception:
        return None

def vectorize(list_input, char_set):
    if not torch.is_tensor(list_input):
        list_input = torch.tensor(list_input, dtype=torch.long)

    batch_size, seq_len = list_input.shape
    vocab_size = len(char_set)

    core = F.one_hot(list_input, num_classes=vocab_size).to(torch.int32)

    one_hot = torch.zeros((batch_size, seq_len + 4, vocab_size), dtype=torch.int32)
    one_hot[:, 1:seq_len+1, :] = core

    one_hot[:, -1, 0] = 1
    one_hot[:, -2, 0] = 1
    one_hot[:, -3, 0] = 1

    return one_hot[:, :-1, :], one_hot[:, 1:, :]

def smiles_to_seq(smiles, char_set):
    char_to_int = {c: i for i, c in enumerate(char_set)}

    list_seq = []
    for s in smiles:
        seq = []
        j = 0
        while j < len(s):
            if j < len(s) - 1 and s[j:j+2] in char_set:
                seq.append(char_to_int[s[j:j+2]])
                j += 2
            elif s[j] in char_set:
                seq.append(char_to_int[s[j]])
                j += 1
            else:
                j += 1

        list_seq.append(torch.tensor(seq, dtype=torch.long))

    list_seq = pad_sequence(list_seq, batch_first=True, padding_value=0)

    return list_seq
