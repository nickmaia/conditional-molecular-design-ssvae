from __future__ import print_function

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal
from tqdm import tqdm


class Model(nn.Module):
    def __init__(
        self,
        seqlen_x,
        dim_x,
        dim_y,
        dim_z=100,
        dim_h=250,
        n_hidden=3,
        batch_size=200,
        beta=10000.,
        char_set=[' ']
    ):
        super().__init__()

        self.seqlen_x = seqlen_x
        self.dim_x = dim_x
        self.dim_y = dim_y
        self.dim_z = dim_z
        self.dim_h = dim_h
        self.n_hidden = n_hidden
        self.batch_size = batch_size
        self.beta = beta

        self.char_to_int = {c: i for i, c in enumerate(char_set)}
        self.int_to_char = {i: c for i, c in enumerate(char_set)}

        self.predictor_rnn = nn.GRU(
            input_size=dim_x,
            hidden_size=dim_h,
            num_layers=n_hidden,
            batch_first=True,
            bidirectional=True
        )
        self.predictor_fc = nn.Linear(2 * dim_h, 2 * dim_y)

        self.encoder_init_fw = nn.Linear(dim_y, dim_h)
        self.encoder_init_bw = nn.Linear(dim_y, dim_h)
        self.encoder_peek = nn.Linear(dim_y, dim_x)
        self.encoder_rnn = nn.GRU(
            input_size=2 * dim_x,
            hidden_size=dim_h,
            num_layers=n_hidden,
            batch_first=True,
            bidirectional=True
        )
        self.encoder_fc = nn.Linear(2 * dim_h, 2 * dim_z)

        self.decoder_init = nn.Linear(dim_z + dim_y, dim_h)
        self.decoder_peek = nn.Linear(dim_z + dim_y, dim_x)
        self.decoder_rnn = nn.GRU(
            input_size=2 * dim_x,
            hidden_size=dim_h,
            num_layers=n_hidden,
            batch_first=True,
            bidirectional=False
        )
        self.decoder_fc = nn.Linear(dim_h, dim_x)

        self.register_buffer("mu_prior", torch.zeros(dim_y))
        self.register_buffer("cov_prior", torch.eye(dim_y))
        self.register_buffer("cov_prior_inv", torch.eye(dim_y))
        self.register_buffer("cov_prior_logdet", torch.tensor(0.0))

    @property
    def device(self):
        return next(self.parameters()).device

    def _to_tensor(self, x, dtype=torch.float32):
        if torch.is_tensor(x):
            return x.to(self.device, dtype=dtype)
        return torch.tensor(x, dtype=dtype, device=self.device)

    def _stack_bidir_hidden(self, h_fw, h_bw):
        states = []
        for _ in range(self.n_hidden):
            states.append(h_fw)
            states.append(h_bw)
        return torch.stack(states, dim=0)

    def _draw_sample(self, mu, lsgms):
        eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * lsgms) * eps

    def cross_entropy(self, x, y, const=1e-10):
        y = torch.clamp(y, const, 1.0)
        return -(x * torch.log(y) + (1.0 - x) * torch.log(torch.clamp(1.0 - y, const, 1.0)))

    def iso_KLD(self, mu, log_sigma_sq):
        return torch.sum(-0.5 * (1.0 + log_sigma_sq - mu.pow(2) - torch.exp(log_sigma_sq)), dim=1)

    def noniso_logpdf(self, x):
        mvn = MultivariateNormal(self.mu_prior, covariance_matrix=self.cov_prior)
        return mvn.log_prob(x)

    def noniso_KLD(self, mu, log_sigma_sq):
        sigma2 = torch.exp(log_sigma_sq)
        trace_term = torch.sum(sigma2 * torch.diagonal(self.cov_prior_inv).unsqueeze(0), dim=1)

        diff = self.mu_prior.unsqueeze(0) - mu
        quad_term = torch.sum((diff @ self.cov_prior_inv) * diff, dim=1)

        k = float(self.dim_y)
        return 0.5 * (
            trace_term
            + quad_term
            - k
            + self.cov_prior_logdet
            - torch.sum(log_sigma_sq, dim=1)
        )

    def _rnnpredictor(self, x):
        _, h_n = self.predictor_rnn(x)
        h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.predictor_fc(h_last)

    def _rnnencoder(self, x, st):
        init_state_fw = torch.sigmoid(self.encoder_init_fw(st))
        init_state_bw = torch.sigmoid(self.encoder_init_bw(st))
        h0 = self._stack_bidir_hidden(init_state_fw, init_state_bw)

        peek_in = torch.sigmoid(self.encoder_peek(st))
        peek = peek_in.unsqueeze(1).repeat(1, self.seqlen_x, 1)

        enc_in = torch.cat([x, peek], dim=2)
        _, h_n = self.encoder_rnn(enc_in, h0)
        h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.encoder_fc(h_last)

    def _rnndecoder(self, x, st):
        init_state = torch.sigmoid(self.decoder_init(st))
        h0 = init_state.unsqueeze(0).repeat(self.n_hidden, 1, 1)

        peek_in = torch.sigmoid(self.decoder_peek(st))
        peek = peek_in.unsqueeze(1).repeat(1, self.seqlen_x, 1)

        dec_in = torch.cat([x, peek], dim=2)
        rnn_out, _ = self.decoder_rnn(dec_in, h0)
        return self.decoder_fc(rnn_out)

    def forward_labeled(self, x_L, xs_L, y_L):
        classifier_out = self._rnnpredictor(x_L)
        y_L_mu, y_L_lsgms = torch.split(classifier_out, self.dim_y, dim=1)
        y_L_sample = self._draw_sample(y_L_mu, y_L_lsgms)

        encoder_out = self._rnnencoder(x_L, y_L)
        z_L_mu, z_L_lsgms = torch.split(encoder_out, self.dim_z, dim=1)
        z_L_sample = self._draw_sample(z_L_mu, z_L_lsgms)

        zy_sample = torch.cat([z_L_sample, y_L], dim=1)
        zy_mu = torch.cat([z_L_mu, y_L], dim=1)

        decoder_L_out = self._rnndecoder(xs_L, zy_sample)
        x_L_recon = torch.softmax(decoder_L_out, dim=-1)

        decoder_DL_out = self._rnndecoder(xs_L, zy_mu)
        x_DL_recon = torch.softmax(decoder_DL_out, dim=-1)

        return {
            "y_mu": y_L_mu,
            "y_lsgms": y_L_lsgms,
            "y_sample": y_L_sample,
            "z_mu": z_L_mu,
            "z_lsgms": z_L_lsgms,
            "z_sample": z_L_sample,
            "decoder_logits": decoder_L_out,
            "x_recon": x_L_recon,
            "x_det_recon": x_DL_recon,
        }

    def forward_unlabeled(self, x_U, xs_U):
        classifier_out = self._rnnpredictor(x_U)
        y_U_mu, y_U_lsgms = torch.split(classifier_out, self.dim_y, dim=1)
        y_U_sample = self._draw_sample(y_U_mu, y_U_lsgms)

        encoder_out = self._rnnencoder(x_U, y_U_sample)
        z_U_mu, z_U_lsgms = torch.split(encoder_out, self.dim_z, dim=1)
        z_U_sample = self._draw_sample(z_U_mu, z_U_lsgms)

        decoder_U_out = self._rnndecoder(xs_U, torch.cat([z_U_sample, y_U_sample], dim=1))
        x_U_recon = torch.softmax(decoder_U_out, dim=-1)

        encoder_U2_out = self._rnnencoder(x_U, y_U_mu)
        z_U2_mu, z_U2_lsgms = torch.split(encoder_U2_out, self.dim_z, dim=1)

        decoder_DU_out = self._rnndecoder(xs_U, torch.cat([z_U2_mu, y_U_mu], dim=1))
        x_DU_recon = torch.softmax(decoder_DU_out, dim=-1)

        return {
            "y_mu": y_U_mu,
            "y_lsgms": y_U_lsgms,
            "y_sample": y_U_sample,
            "z_mu": z_U_mu,
            "z_lsgms": z_U_lsgms,
            "z_sample": z_U_sample,
            "z2_mu": z_U2_mu,
            "z2_lsgms": z_U2_lsgms,
            "decoder_logits": decoder_U_out,
            "x_recon": x_U_recon,
            "x_det_recon": x_DU_recon,
        }

    def _obj_L(self, x_L, y_L, out_L):
        x_flat = x_L.reshape(x_L.size(0), -1)
        recon_flat = out_L["x_recon"].reshape(x_L.size(0), -1)

        L_log_lik = -torch.sum(self.cross_entropy(x_flat, recon_flat), dim=1)
        L_log_prior_y = self.noniso_logpdf(y_L)
        L_KLD_z = self.iso_KLD(out_L["z_mu"], out_L["z_lsgms"])

        objL = -torch.mean(L_log_lik + L_log_prior_y - L_KLD_z)
        return objL

    def _obj_U(self, x_U, out_U):
        x_flat = x_U.reshape(x_U.size(0), -1)
        recon_flat = out_U["x_recon"].reshape(x_U.size(0), -1)

        U_log_lik = -torch.sum(self.cross_entropy(x_flat, recon_flat), dim=1)
        U_KLD_y = self.noniso_KLD(out_U["y_mu"], out_U["y_lsgms"])
        U_KLD_z = self.iso_KLD(out_U["z_mu"], out_U["z_lsgms"])

        objU = -torch.mean(U_log_lik - U_KLD_y - U_KLD_z)
        return objU

    def _set_prior_from_labels(self, y):
        y = self._to_tensor(y)
        mu = y.mean(dim=0)
        yc = y - mu.unsqueeze(0)

        denom = max(y.size(0) - 1, 1)
        cov = (yc.T @ yc) / denom
        cov = cov + 1e-6 * torch.eye(self.dim_y, device=self.device)

        cov_inv = torch.linalg.inv(cov)
        cov_logdet = torch.logdet(cov)

        self.mu_prior.copy_(mu.detach())
        self.cov_prior.copy_(cov.detach())
        self.cov_prior_inv.copy_(cov_inv.detach())
        self.cov_prior_logdet.copy_(cov_logdet.detach())

    def _permute(self, *arrays):
        n = len(arrays[0])
        idx = torch.randperm(n, device=self.device)
        return [a[idx] for a in arrays]

    def fit(
        self,
        trnX_L, trnXs_L, trnY_L,
        trnX_U, trnXs_U,
        valX_L, valXs_L, valY_L,
        valX_U, valXs_U,
        lr=1e-3,
        n_epochs=100
    ):
        trnX_L = self._to_tensor(trnX_L)
        trnXs_L = self._to_tensor(trnXs_L)
        trnY_L = self._to_tensor(trnY_L)

        trnX_U = self._to_tensor(trnX_U)
        trnXs_U = self._to_tensor(trnXs_U)

        valX_L = self._to_tensor(valX_L)
        valXs_L = self._to_tensor(valXs_L)
        valY_L = self._to_tensor(valY_L)

        valX_U = self._to_tensor(valX_U)
        valXs_U = self._to_tensor(valXs_U)

        self._set_prior_from_labels(trnY_L)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        use_amp = (self.device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        batch_size_L = max(1, int(self.batch_size * len(trnX_L) / (len(trnX_L) + len(trnX_U))))
        batch_size_U = max(1, int(self.batch_size * len(trnX_U) / (len(trnX_L) + len(trnX_U))))
        n_batch = min(len(trnX_L) // batch_size_L, len(trnX_U) // batch_size_U)

        batch_size_val_L = max(1, len(valX_L) // 10)
        batch_size_val_U = max(1, len(valX_U) // 10)

        val_log = np.zeros(n_epochs, dtype=np.float32)
        
        # Guardar Valores do treino e validação para plotar depois
        train_loss_log = []
        train_mse_log = []
        val_loss_log = []   
        val_objL_log = []
        val_objU_log = []
        

        for epoch in range(n_epochs):
            self.train()

            trnX_L, trnXs_L, trnY_L = self._permute(trnX_L, trnXs_L, trnY_L)
            trnX_U, trnXs_U = self._permute(trnX_U, trnXs_U)

            last_train_cost = None

            pbar = tqdm(
                range(n_batch),
                desc=f"Epoch {epoch+1}/{n_epochs}",
                leave=True,
                ascii=True,
                ncols=120,
                dynamic_ncols=True
            )

            for i in pbar:
                start_L = i * batch_size_L
                end_L = start_L + batch_size_L

                start_U = i * batch_size_U
                end_U = start_U + batch_size_U

                xb_L = trnX_L[start_L:end_L]
                xsb_L = trnXs_L[start_L:end_L]
                yb_L = trnY_L[start_L:end_L]

                xb_U = trnX_U[start_U:end_U]
                xsb_U = trnXs_U[start_U:end_U]

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out_L = self.forward_labeled(xb_L, xsb_L, yb_L)
                    out_U = self.forward_unlabeled(xb_U, xsb_U)

                    objL = self._obj_L(xb_L, yb_L, out_L)
                    objU = self._obj_U(xb_U, out_U)
                    objYpred_MSE = torch.mean(torch.sum((yb_L - out_L["y_mu"]) ** 2, dim=1))

                    cost = (
                        (objL * float(batch_size_L) + objU * float(batch_size_U)) / float(batch_size_L + batch_size_U)
                        + float(batch_size_L) / float(batch_size_L + batch_size_U) * (self.beta * objYpred_MSE)
                    )

                scaler.scale(cost).backward()
                scaler.step(optimizer)
                scaler.update()

                last_train_cost = cost.item()

                pbar.set_postfix_str(
                    f"loss={cost.item():.2f} mse={objYpred_MSE.item():.2f}"
                )
                
                train_loss_log.append(float(cost.item()))
                train_mse_log.append(float(objYpred_MSE.item()))

            self.eval()
            val_res = []

            with torch.no_grad():
                for i in range(10):
                    start_L = i * batch_size_val_L
                    end_L = len(valX_L) if i == 9 else min((i + 1) * batch_size_val_L, len(valX_L))

                    start_U = i * batch_size_val_U
                    end_U = len(valX_U) if i == 9 else min((i + 1) * batch_size_val_U, len(valX_U))

                    xb_L = valX_L[start_L:end_L]
                    xsb_L = valXs_L[start_L:end_L]
                    yb_L = valY_L[start_L:end_L]

                    xb_U = valX_U[start_U:end_U]
                    xsb_U = valXs_U[start_U:end_U]

                    if len(xb_L) == 0 or len(xb_U) == 0:
                        continue

                    out_L = self.forward_labeled(xb_L, xsb_L, yb_L)
                    out_U = self.forward_unlabeled(xb_U, xsb_U)

                    xL_flat = xb_L.reshape(xb_L.size(0), -1)
                    xDL_flat = out_L["x_det_recon"].reshape(xb_L.size(0), -1)

                    xU_flat = xb_U.reshape(xb_U.size(0), -1)
                    xDU_flat = out_U["x_det_recon"].reshape(xb_U.size(0), -1)

                    objL_val = torch.mean(torch.sum(self.cross_entropy(xL_flat, xDL_flat), dim=1))
                    objU_val = torch.mean(torch.sum(self.cross_entropy(xU_flat, xDU_flat), dim=1))
                    cost_val = torch.mean(torch.sum((yb_L - out_L["y_mu"]) ** 2, dim=1))

                    val_res.append([
                        cost_val.item(),
                        objL_val.item(),
                        objU_val.item(),
                        cost_val.item()
                    ])

            val_res = np.mean(val_res, axis=0)
            val_log[epoch] = val_res[0]
            
            val_loss_log.append(float(val_res[0]))  
            val_objL_log.append(float(val_res[1]))
            val_objU_log.append(float(val_res[2]))
            
            if epoch > 20 and np.min(val_log[0:epoch-10]) * 0.99 < np.min(val_log[epoch-10:epoch+1]):
                print('---termination condition is met', flush=True)
                break
            
        # fim do for epoca
        return {
            "train_loss": train_loss_log,
            "train_mse": train_mse_log,
            "val_loss": val_loss_log,
            "val_objL": val_objL_log,
            "val_objU": val_objU_log,
        }

    def predict(self, x_input):
        x_input = self._to_tensor(x_input)
        self.eval()
        with torch.no_grad():
            out = self.forward_unlabeled(x_input, torch.zeros_like(x_input))
        return out["y_mu"].cpu().numpy()

    def latent(self, x_input, y_input):
        x_input = self._to_tensor(x_input)
        y_input = self._to_tensor(y_input)
        self.eval()
        with torch.no_grad():
            encoder_out = self._rnnencoder(x_input, y_input)
            z_mu, _ = torch.split(encoder_out, self.dim_z, dim=1)
        return z_mu.cpu().numpy()

    def _decode_probs(self, xs_input, z_sample, y_input):
        self.eval()
        with torch.no_grad():
            st = torch.cat([z_sample, y_input], dim=1)
            logits = self._rnndecoder(xs_input, st)
            return torch.softmax(logits, dim=-1)

    def sampling_unconditional(self):
        self.eval()
        with torch.no_grad():
            sample_z = torch.randn(1, self.dim_z, device=self.device)
            mvn = MultivariateNormal(self.mu_prior, covariance_matrix=self.cov_prior)
            sample_y = mvn.sample((1,))
            sample_smiles = self.beam_search(sample_z, sample_y, k=5)
        return sample_smiles

    def sampling_conditional(self, yid, ytarget):
        self.eval()
        with torch.no_grad():
            sample_z = torch.randn(1, self.dim_z, device=self.device)
            sample_y = self._random_cond_normal(yid, ytarget)
            sample_smiles = self.beam_search(sample_z, sample_y, k=5)
        return sample_smiles

    def _random_cond_normal(self, yid, ytarget):
        all_ids = torch.arange(self.dim_y, device=self.device)
        id2 = torch.tensor([yid], device=self.device)
        mask = torch.ones(self.dim_y, dtype=torch.bool, device=self.device)
        mask[yid] = False
        id1 = all_ids[mask]

        mu1 = self.mu_prior[id1]
        mu2 = self.mu_prior[id2]

        cov11 = self.cov_prior[id1][:, id1]
        cov12 = self.cov_prior[id1][:, id2]
        cov22 = self.cov_prior[id2][:, id2]
        cov21 = self.cov_prior[id2][:, id1]

        ytarget_t = torch.tensor(float(ytarget), device=self.device)

        cond_mu = mu1 + (cov12 @ torch.linalg.inv(cov22)).squeeze(-1) * (ytarget_t - mu2.squeeze())
        cond_cov = cov11 - cov12 @ torch.linalg.inv(cov22) @ cov21
        cond_cov = cond_cov + 1e-6 * torch.eye(cond_cov.size(0), device=self.device)

        marginal_sampled = MultivariateNormal(cond_mu, covariance_matrix=cond_cov).sample()

        out = torch.zeros(self.dim_y, device=self.device)
        out[id1] = marginal_sampled
        out[id2] = ytarget_t

        return out.unsqueeze(0)

    def beam_search(self, z_input, y_input, k=5):
        self.eval()
        with torch.no_grad():
            cands = [torch.zeros((1, self.seqlen_x, self.dim_x), dtype=torch.float32, device=self.device)]
            cands_score = [100.0]

            for i in range(self.seqlen_x - 1):
                cands2 = []
                cands2_score = []

                for j, samplevec in enumerate(cands):
                    o = self._decode_probs(samplevec, z_input, y_input)
                    topk = torch.topk(o[0, i], k=min(k, self.dim_x)).indices

                    for sampleidx in topk:
                        samplevectt = samplevec.clone()
                        samplevectt[0, i + 1, sampleidx.item()] = 1.0

                        cands2.append(samplevectt)
                        cands2_score.append(cands_score[j] * o[0, i, sampleidx].item())

                kbestid = np.argsort(-np.asarray(cands2_score))[:k]
                cands = [cands2[idx] for idx in kbestid]
                cands_score = [cands2_score[idx] for idx in kbestid]

                stop_sum = sum(int(torch.argmax(c[0, i + 1]).item()) for c in cands)
                if stop_sum == 0:
                    break

            sampletxt = ''.join(
                self.int_to_char[int(torch.argmax(t).item())]
                for t in cands[0][0]
            ).strip()

        return sampletxt
