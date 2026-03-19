from __future__ import print_function
import os
import numpy as np
import pandas as pds
import torch

from preprocessing import smiles_to_seq, vectorize
from preprocessing import get_property, canonocalize
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

import SSVAE


# pre-defined parameters
frac = 0.5
beta = 100
char_set = [' ','1','2','3','4','5','6','7','8','9','-','#','(',')','[',']','+','=','B','Br','c','C','Cl','F','H','I','N','n','O','o','P','p','S','s','Si','Sn']
data_uri = './data/ZINC_310k.csv'
save_uri = './zinc_model.pt'

ntrn = 30_000 
frac_val = 0.05
ntst = 10 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# data preparation
print('::: data preparation')

data = pds.read_csv(data_uri).values[:ntrn + ntst]
smiles = data[:, 0]
Y = np.asarray(data[:, 1:], dtype=np.float32)

list_seq = smiles_to_seq(smiles, char_set)
Xs, X = vectorize(list_seq, char_set)

# garantir tensores
if not torch.is_tensor(X):
    X = torch.tensor(X, dtype=torch.float32)
if not torch.is_tensor(Xs):
    Xs = torch.tensor(Xs, dtype=torch.float32)

tstX = X[-ntst:]
tstXs = Xs[-ntst:]
tstY = Y[-ntst:]

X = X[:ntrn]
Xs = Xs[:ntrn]
Y = Y[:ntrn]

nL = int(len(Y) * frac)
nU = len(Y) - nL
nL_trn = int(nL * (1 - frac_val))
nL_val = nL - nL_trn
nU_trn = int(nU * (1 - frac_val))
nU_val = nU - nU_trn

perm_id = np.random.permutation(len(Y))

trnX_L = X[perm_id[:nL_trn]]
trnXs_L = Xs[perm_id[:nL_trn]]
trnY_L = Y[perm_id[:nL_trn]]

valX_L = X[perm_id[nL_trn:nL_trn + nL_val]]
valXs_L = Xs[perm_id[nL_trn:nL_trn + nL_val]]
valY_L = Y[perm_id[nL_trn:nL_trn + nL_val]]

trnX_U = X[perm_id[nL_trn + nL_val:nL_trn + nL_val + nU_trn]]
trnXs_U = Xs[perm_id[nL_trn + nL_val:nL_trn + nL_val + nU_trn]]

valX_U = X[perm_id[nL_trn + nL_val + nU_trn:]]
valXs_U = Xs[perm_id[nL_trn + nL_val + nU_trn:]]

scaler_Y = StandardScaler()
scaler_Y.fit(Y)

trnY_L = scaler_Y.transform(trnY_L).astype(np.float32)
valY_L = scaler_Y.transform(valY_L).astype(np.float32)

trnY_L = torch.tensor(trnY_L, dtype=torch.float32)
valY_L = torch.tensor(valY_L, dtype=torch.float32)


# model training
print('::: model training')

seqlen_x = X.shape[1]
dim_x = X.shape[2]
dim_y = Y.shape[1]
dim_z = 100
dim_h = 250

n_hidden = 3
batch_size = 200

model = SSVAE.Model(
    seqlen_x=seqlen_x,
    dim_x=dim_x,
    dim_y=dim_y,
    dim_z=dim_z,
    dim_h=dim_h,
    n_hidden=n_hidden,
    batch_size=batch_size,
    beta=float(beta),
    char_set=char_set
).to(device)


logs = model.fit(
    trnX_L=trnX_L.to(device),
    trnXs_L=trnXs_L.to(device),
    trnY_L=trnY_L.to(device),
    trnX_U=trnX_U.to(device),
    trnXs_U=trnXs_U.to(device),
    valX_L=valX_L.to(device),
    valXs_L=valXs_L.to(device),
    valY_L=valY_L.to(device),
    valX_U=valX_U.to(device),
    valXs_U=valXs_U.to(device)
)


checkpoint = {
    "state_dict": model.state_dict(),
    "seqlen_x": seqlen_x,
    "dim_x": dim_x,
    "dim_y": dim_y,
    "dim_z": dim_z,
    "dim_h": dim_h,
    "n_hidden": n_hidden,
    "batch_size": batch_size,
    "beta": float(beta),
    "char_set": char_set,
    "scaler_mean": scaler_Y.mean_,
    "scaler_var": scaler_Y.var_,
    "train_loss": logs["train_loss"],
    "train_mse": logs["train_mse"],
    "val_loss": logs["val_loss"],
    "val_objL": logs["val_objL"],
    "val_objU": logs["val_objU"],
}
torch.save(checkpoint, save_uri)

# property prediction performance
model.eval()
with torch.no_grad():
    tstY_hat_scaled = model.predict(tstX.to(device))
    if torch.is_tensor(tstY_hat_scaled):
        tstY_hat_scaled = tstY_hat_scaled.cpu().numpy()

tstY_hat = scaler_Y.inverse_transform(tstY_hat_scaled)

for j in range(dim_y):
    print([j, mean_absolute_error(tstY[:, j], tstY_hat[:, j])])


# unconditional generation
model.eval()
with torch.no_grad():
    for t in range(10):
        smi = model.sampling_unconditional()
        print([t, smi, get_property(smi)])


# conditional generation (e.g. MolWt=250)
yid = 0
ytarget = 250.
ytarget_transform = (ytarget - scaler_Y.mean_[yid]) / np.sqrt(scaler_Y.var_[yid])

model.eval()
with torch.no_grad():
    for t in range(10):
        smi = model.sampling_conditional(yid, ytarget_transform)
        print([t, smi, get_property(smi)])
