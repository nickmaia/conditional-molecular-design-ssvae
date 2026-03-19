import torch
import torch.nn.functional as F
import numpy as np
from sklearn.preprocessing import StandardScaler

import SSVAE
from preprocessing import smiles_to_seq, vectorize

ckpt_uri = "./zinc_model.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(ckpt_uri, map_location=device, weights_only=False)

state_dict  = checkpoint["state_dict"]
seqlen_x   = checkpoint["seqlen_x"]
dim_x      = checkpoint["dim_x"]
dim_y      = checkpoint["dim_y"]
dim_z      = checkpoint["dim_z"]
dim_h      = checkpoint["dim_h"]
n_hidden   = checkpoint["n_hidden"]
batch_size = checkpoint["batch_size"]
beta       = checkpoint["beta"]
char_set   = checkpoint["char_set"]

scaler_Y = StandardScaler()
scaler_Y.mean_ = np.array(checkpoint["scaler_mean"], dtype=np.float64)
scaler_Y.var_ = np.array(checkpoint["scaler_var"], dtype=np.float64)
scaler_Y.scale_ = np.sqrt(scaler_Y.var_)
scaler_Y.n_features_in_ = len(scaler_Y.mean_)

model = SSVAE.Model(
    seqlen_x=seqlen_x,
    dim_x=dim_x,
    dim_y=dim_y,
    dim_z=dim_z,
    dim_h=dim_h,
    n_hidden=n_hidden,
    batch_size=batch_size,
    beta=beta,
    char_set=char_set,
).to(device)

model.load_state_dict(state_dict)
model.eval()

def prepare_X(smiles_list):
    if isinstance(smiles_list, str):
        smiles_list = [smiles_list]

    list_seq = smiles_to_seq(smiles_list, char_set)   # [B, seq_tokens]
    target_tokens = seqlen_x - 3

    cur_tokens = list_seq.shape[1]
    if cur_tokens > target_tokens:
        raise ValueError(
            f"SMILES com {cur_tokens} tokens, mas o modelo suporta no máximo {target_tokens}."
        )

    if cur_tokens < target_tokens:
        pad_right = target_tokens - cur_tokens
        list_seq = F.pad(list_seq, (0, pad_right), value=0)

    _, X = vectorize(list_seq, char_set)
    return X.to(torch.float32)

def predict_smiles(smiles_list):
    if isinstance(smiles_list, str):
        smiles_list = [smiles_list]

    X = prepare_X(smiles_list)

    with torch.no_grad():
        y_scaled = model.predict(X.to(device))

    y_pred = scaler_Y.inverse_transform(y_scaled)

    results = []
    for smi, pred in zip(smiles_list, y_pred):
        results.append({
            "smiles": smi,
            "ExactMolWt": float(pred[0]),
            "MolLogP": float(pred[1]),
            "QED": float(pred[2]),
        })
    return results

if __name__ == "__main__":
    test_smi = "CC(=O)N1CCN(C(=O)c2ccccc2)CC1"
    preds = predict_smiles(test_smi)
    print(preds)