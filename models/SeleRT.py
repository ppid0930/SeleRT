import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model, GPT2Tokenizer
import transformers
from layers.StandardNorm import Normalize
from layers.Embed import PatchEmbedding

transformers.logging.set_verbosity_error()


class StatAwareDynamicLayerFusion(nn.Module):
    def __init__(self, num_layers, stat_dim=10, d_llm=768):
        """
        stat_dim: 10 = [min, max, median, mean, std, lag1, lag2, lag3, lag4, lag5]
        """
        super().__init__()
        self.num_layers = num_layers
        self.stat_norm = nn.LayerNorm(stat_dim)

        self.layer_gate = nn.Sequential(
            nn.Linear(stat_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_layers)
        )
        self.fusion_norm = nn.LayerNorm(d_llm)

    def forward(self, all_hidden_states, stat_vectors):
        stacked_hiddens = torch.stack(all_hidden_states, dim=1)

        stat_vectors_normed = self.stat_norm(stat_vectors)
        gate_logits = self.layer_gate(stat_vectors_normed)
        layer_weights = F.softmax(gate_logits, dim=-1)

        weights_expanded = layer_weights.unsqueeze(-1).unsqueeze(-1)
        fused_hidden = torch.sum(stacked_hiddens * weights_expanded, dim=1)
        fused_hidden = self.fusion_norm(fused_hidden)

        return fused_hidden, layer_weights


class UniformLayerFusion(nn.Module):
    """Non-adaptive control: fixed uniform average over all LLM layers."""

    def __init__(self, num_layers, d_llm=768):
        super().__init__()
        self.num_layers = num_layers
        self.fusion_norm = nn.LayerNorm(d_llm)

    def forward(self, all_hidden_states, stat_vectors=None):
        stacked_hiddens = torch.stack(all_hidden_states, dim=1)
        fused_hidden = self.fusion_norm(torch.mean(stacked_hiddens, dim=1))
        layer_weights = torch.full(
            (stacked_hiddens.shape[0], self.num_layers),
            1.0 / self.num_layers,
            device=stacked_hiddens.device,
            dtype=stacked_hiddens.dtype,
        )
        return fused_hidden, layer_weights


class Model(nn.Module):
    def __init__(self, configs, patch_len=16, stride=None):
        super(Model, self).__init__()

        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        self.d_llm = configs.llm_dim
        self.patch_len = configs.patch_len if hasattr(configs, 'patch_len') else patch_len
        self.top_k = 5
        self.stride = configs.stride
        self.seed = configs.seed
        self.llm_model_name = configs.llm_model
        self.llm_init = getattr(configs, "llm_init", "pretrained")
        self.layer_fusion_mode = getattr(configs, "layer_fusion_mode", "sadlf")
        self.dropout_val = configs.dropout
        self.reg_weight = configs.reg_weight

        self.data_path = configs.data_path if hasattr(configs, 'data_path') else 'ETTh1'
        self.num_patches = int((configs.seq_len - self.patch_len) / self.stride + 2)

        # 1. Initialize LLM
        if self.llm_init not in {"pretrained", "random", "no_llm"}:
            raise ValueError(
                f"Unknown llm_init={self.llm_init!r}. "
                "Choose from: pretrained, random, no_llm."
            )
        if self.layer_fusion_mode not in {"sadlf", "uniform"}:
            raise ValueError(
                f"Unknown layer_fusion_mode={self.layer_fusion_mode!r}. "
                "Choose from: sadlf, uniform."
            )

        if configs.llm_model == "GPT2" and self.llm_init != "no_llm":
            self.gpt2_config = GPT2Config.from_pretrained("openai-community/gpt2")
            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = True
            self.gpt2_config.output_hidden_states = True

            if self.llm_init == "pretrained":
                self.llm_model = GPT2Model.from_pretrained(
                    "openai-community/gpt2",
                    config=self.gpt2_config,
                )
            else:
                # Architecture/tokenizer control: same six-layer GPT-2, but
                # without any pretrained weights.
                self.llm_model = GPT2Model(self.gpt2_config)
            self.tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
        elif configs.llm_model == "GPT2" and self.llm_init == "no_llm":
            # Zero-context control. The time-series/PLQR path is kept intact,
            # while no tokenizer or language-model representation is used.
            self.gpt2_config = None
            self.llm_model = None
            self.tokenizer = None
        else:
            raise Exception("LLM model is not defined")

        if self.tokenizer is not None:
            if self.tokenizer.eos_token:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.pad_token = "[PAD]"

        if self.llm_model is not None:
            for param in self.llm_model.parameters():
                param.requires_grad = False

        # Keep every trainable downstream module identically initialized in
        # all knowledge-isolation variants. Model construction consumes a
        # different number of random draws in the no-LLM condition.
        if hasattr(configs, "llm_init"):
            torch.manual_seed(self.seed)

        self.normalize_layers = Normalize(self.enc_in, affine=False)

        # 2. Time Series Patch Embedding
        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout
        )
        self.tsproj = nn.Linear(self.d_model, self.d_llm)

        # 3. Stat-Aware Dynamic Layer Fusion
        if self.layer_fusion_mode == "uniform":
            self.layer_fusion = UniformLayerFusion(
                num_layers=configs.llm_layers + 1,
                d_llm=self.d_llm,
            )
        else:
            self.layer_fusion = StatAwareDynamicLayerFusion(
                num_layers=configs.llm_layers + 1,
                stat_dim=10,
                d_llm=self.d_llm
            )

        # SADLF has an additional gate MLP whereas uniform fusion does not.
        # Reset before PLQR so all shared downstream modules start identically
        # in the 2x2 pretraining-by-layer-selection experiment.
        if hasattr(configs, "layer_fusion_mode"):
            torch.manual_seed(self.seed)

        # 4. Patch Alignment
        self.patch_alignment = PatchWiseCrossModalityAlignment(
            d_llm=self.d_llm,
            num_patches=self.num_patches,
            num_heads=configs.n_heads if hasattr(configs, 'n_heads') else 8,
            num_layers=configs.e_layers if hasattr(configs, 'e_layers') else 2,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout
        )

        # 5. Final Projection
        self.output_projection = nn.Linear(self.num_patches * self.d_llm, self.pred_len)


    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, epoch=None, batch=None, mode='train', mask=None, batch_y=None):
        if self.task_name in ["long_term_forecast", "short_term_forecast"]:
            dec_out, aux_loss = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)

            if mode == 'train':
                return dec_out[:, -self.pred_len:, :], aux_loss
            else:
                return dec_out[:, -self.pred_len:, :]
        return None

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        B, T, N = x_enc.size()

        # Build prompts from the input before instance normalization.
        x_enc_original = x_enc.clone()

        # Normalization
        x_enc = self.normalize_layers(x_enc, "norm")

        # --- Step 1: LLM Feature Extraction ---
        x_for_llm = x_enc_original.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        if self.llm_init == "no_llm":
            llm_embeddings = x_enc.new_zeros(B * N, 1, self.d_llm)
        else:
            llm_embeddings, _ = self._generate_fused_llm_embeddings(
                x_for_llm, B, N, x_mark_enc
            )

        # --- Step 2: Time Series Patch Embedding ---
        x_enc_perm = x_enc.permute(0, 2, 1).contiguous()
        enc_out, n_vars = self.patch_embedding(x_enc_perm.to(torch.float32))

        ts = self.tsproj(enc_out)

        # --- Step 3: Patch-wise Alignment ---
        queries, aligned_embeddings = self.patch_alignment(
            patch_embeddings=ts,
            llm_embeddings=llm_embeddings
        )

        # --- Step 4: Consistency Regularization ---
        align_loss = F.mse_loss(queries, ts.detach()) * self.reg_weight

        # --- Step 5: Final Prediction ---
        final_features = aligned_embeddings.reshape(B * N, -1)
        predictions = self.output_projection(final_features)

        predictions = predictions.reshape(B, N, self.pred_len).permute(0, 2, 1)
        predictions = self.normalize_layers(predictions, "denorm")

        return predictions, align_loss

    def _calculate_lags(self, x, top_k=5):
        if x.dim() == 3:
            x = x.squeeze(-1)

        x_centered = x - x.mean(dim=-1, keepdim=True)
        q_fft = torch.fft.rfft(x_centered, dim=-1)
        autocorr = torch.fft.irfft(q_fft * torch.conj(q_fft), dim=-1)

        autocorr = autocorr / (autocorr[:, 0:1] + 1e-8)
        autocorr = autocorr[:, 1:]

        top_k = min(top_k, autocorr.shape[-1])
        _, top_lags = torch.topk(autocorr, top_k, dim=-1)
        top_lags = top_lags + 1

        return top_lags

    def _generate_fused_llm_embeddings(self, x_enc, batch_size, num_variables, x_mark=None):
        x_flat = x_enc.squeeze(-1)
        seq_len = x_flat.shape[1]

        min_values = torch.min(x_flat, dim=1)[0]
        max_values = torch.max(x_flat, dim=1)[0]
        medians = torch.median(x_flat, dim=1).values
        means = torch.mean(x_flat, dim=1)
        stds = torch.std(x_flat, dim=1)
        trends = x_flat.diff(dim=1).sum(dim=1)
        lags = self._calculate_lags(x_flat, top_k=self.top_k)

        stat_vectors = torch.cat([
            min_values.unsqueeze(-1),
            max_values.unsqueeze(-1),
            medians.unsqueeze(-1),
            means.unsqueeze(-1),
            stds.unsqueeze(-1),
            lags.float()
        ], dim=-1)

        freq_templates = {
            'FRED': 'every month',
            'ETTh1': 'every hour',
            'ETTh2': 'every hour',
            'ECL': 'every hour',
            'electricity': 'every hour',
            'ETTm1': 'every 15 minutes',
            'ETTm2': 'every 15 minutes',
            'Weather': 'every 10 minutes',
            'weather': 'every 10 minutes',
            'Exchange': 'every day',
            'exchange_rate': 'every day',
        }
        freq_str = freq_templates.get(self.data_path, 'periodically')

        prompts = []
        for idx in range(x_flat.shape[0]):
            values = x_flat[idx].tolist()

            values_str = ", ".join([f"{v:.1f}" for v in values])

            trend_val = trends[idx].item()

            if x_mark is not None:
                b_idx = idx // num_variables
                mark_dim = x_mark.shape[-1]

                try:
                    if mark_dim >= 6:
                        start_date = f"{int(x_mark[b_idx, 0, 2]):02d}/{int(x_mark[b_idx, 0, 1]):02d}/{int(x_mark[b_idx, 0, 0]):04d} {int(x_mark[b_idx, 0, 4]):02d}:{int(x_mark[b_idx, 0, 5]):02d}"
                        end_date = f"{int(x_mark[b_idx, -1, 2]):02d}/{int(x_mark[b_idx, -1, 1]):02d}/{int(x_mark[b_idx, -1, 0]):04d} {int(x_mark[b_idx, -1, 4]):02d}:{int(x_mark[b_idx, -1, 5]):02d}"
                    elif mark_dim >= 5:
                        start_date = f"{int(x_mark[b_idx, 0, 2]):02d}/{int(x_mark[b_idx, 0, 1]):02d}/{int(x_mark[b_idx, 0, 0]):04d} {int(x_mark[b_idx, 0, 4]):02d}:00"
                        end_date = f"{int(x_mark[b_idx, -1, 2]):02d}/{int(x_mark[b_idx, -1, 1]):02d}/{int(x_mark[b_idx, -1, 0]):04d} {int(x_mark[b_idx, -1, 4]):02d}:00"
                    elif mark_dim >= 3:
                        start_date = f"{int(x_mark[b_idx, 0, 2]):02d}/{int(x_mark[b_idx, 0, 1]):02d}/{int(x_mark[b_idx, 0, 0]):04d}"
                        end_date = f"{int(x_mark[b_idx, -1, 2]):02d}/{int(x_mark[b_idx, -1, 1]):02d}/{int(x_mark[b_idx, -1, 0]):04d}"
                    else:
                        start_date = "t1"
                        end_date = f"t{seq_len}"
                except:
                    start_date = "t1"
                    end_date = f"t{seq_len}"
            else:
                start_date = "t1"
                end_date = f"t{seq_len}"

            prompt = (
                f"From {start_date} to {end_date}, "
                f"the values were {values_str} {freq_str}. "
                f"The total trend was {trend_val:.2f}"
            )
            prompts.append(prompt)

        prompt_tokens = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).input_ids.to(x_enc.device)

        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt_tokens)

        llm_output = self.llm_model(inputs_embeds=prompt_embeddings)
        all_hidden_states = llm_output.hidden_states

        fused_llm_emb, layer_weights = self.layer_fusion(all_hidden_states, stat_vectors)

        return fused_llm_emb, stat_vectors


class PatchWiseCrossModalityAlignment(nn.Module):
    def __init__(self, d_llm, num_patches, num_heads, num_layers, dim_feedforward, dropout):
        super().__init__()
        self.d_llm = d_llm
        self.num_patches = num_patches

        self.patch_queries = nn.Parameter(torch.randn(num_patches, d_llm))
        nn.init.normal_(self.patch_queries, std=0.02)

        self.alignment_blocks = nn.ModuleList([
            PatchAlignmentBlock(d_llm, num_heads, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

        self.fusion_linear = nn.Linear(d_llm * 2, d_llm)
        self.dropout = nn.Dropout(dropout)

    def forward(self, patch_embeddings, llm_embeddings):
        batch_size = patch_embeddings.shape[0]
        queries = self.patch_queries.unsqueeze(0).expand(batch_size, -1, -1)

        patch_self_mask = self._create_patch_self_mask().to(queries.device)

        for block in self.alignment_blocks:
            queries = block(queries, patch_embeddings, llm_embeddings, patch_self_mask)

        combined = torch.cat([patch_embeddings, queries], dim=-1)
        fused_embedding = self.fusion_linear(combined)
        fused_embedding = self.dropout(fused_embedding)

        return queries, fused_embedding

    def _create_patch_self_mask(self):
        seq_len = 2 * self.num_patches
        mask = torch.full((seq_len, seq_len), float('-inf'))
        for i in range(self.num_patches):
            start = i * 2
            mask[start:start+2, start:start+2] = 0.0
        return mask


class PatchAlignmentBlock(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)

        self.query_self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.norm4 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, patch_embeddings, llm_embeddings, self_mask):
        # 1. Query-Patch Self Attention
        combined = torch.stack([queries, patch_embeddings], dim=2).view(queries.shape[0], -1, self.d_model)
        attn_out, _ = self.self_attn(combined, combined, combined, attn_mask=self_mask)
        queries_updated = attn_out[:, 0::2, :]
        queries = self.norm1(queries + self.dropout(queries_updated))

        # 2. Cross-attention over the full token sequence
        cross_out, _ = self.cross_attn(queries, llm_embeddings, llm_embeddings)
        queries = self.norm2(queries + self.dropout(cross_out))

        # 3. Query Self Attention
        query_attn_output, _ = self.query_self_attn(queries, queries, queries)
        queries = self.norm3(queries + self.dropout(query_attn_output))

        # 4. FFN
        queries = self.norm4(queries + self.ffn(queries))

        return queries
