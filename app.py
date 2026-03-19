import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.preprocessing import StandardScaler

import SSVAE
from preprocessing import smiles_to_seq, vectorize

# =========================
# CONFIG
# =========================
ckpt_uri = "./zinc_model.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD MODEL (cache)
# =========================
@st.cache_resource
def load_model():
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

    return model, scaler_Y, char_set, seqlen_x


model, scaler_Y, char_set, seqlen_x = load_model()

# =========================
# PREPROCESS
# =========================
def prepare_X(smiles_list):
    if isinstance(smiles_list, str):
        smiles_list = [smiles_list]

    list_seq = smiles_to_seq(smiles_list, char_set)
    target_tokens = seqlen_x - 3

    cur_tokens = list_seq.shape[1]
    if cur_tokens > target_tokens:
        raise ValueError(
            f"SMILES com {cur_tokens} tokens, máximo permitido: {target_tokens}"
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
            "SMILES": smi,
            "ExactMolWt": float(pred[0]),
            "MolLogP": float(pred[1]),
            "QED": float(pred[2]),
        })
    return results


# =========================
# UI
# =========================
st.set_page_config(page_title="SSVAE Molecular Predictor", layout="centered")

st.title("🧪 Predição Molecular com SSVAE")
st.write("Digite uma ou mais SMILES (uma por linha):")

input_text = st.text_area(
    "SMILES",
    height=150,
    placeholder="Ex:\nCCO\nCC(=O)N1CCN(C(=O)c2ccccc2)CC1"
)

if st.button("Prever"):
    if not input_text.strip():
        st.warning("Digite pelo menos uma SMILES.")
    else:
        smiles_list = [s.strip() for s in input_text.split("\n") if s.strip()]

        try:
            results = predict_smiles(smiles_list)

            st.success("Predição realizada com sucesso!")

            for res in results:
                st.subheader(f"🔬 {res['SMILES']}")
                col1, col2, col3 = st.columns(3)

                col1.metric("ExactMolWt", f"{res['ExactMolWt']:.2f}")
                col2.metric("MolLogP", f"{res['MolLogP']:.2f}")
                col3.metric("QED", f"{res['QED']:.3f}")

        except Exception as e:
            st.error(f"Erro: {e}")