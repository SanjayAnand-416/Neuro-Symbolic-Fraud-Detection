"""
HYDRA-MuleNet Branch B: Daily Temporal Encoder
================================================
Primary: TFTLite (PyTorch) -- causal TCN + multi-head attention over
         daily aggregated feature calendars.
Fallback: LightGBM on rolling-window aggregate features when PyTorch
          is unavailable or training fails.
"""

import os
import math
import pickle
import logging
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

# --------------- Optional PyTorch import ---------------
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "artifacts", "models", "temporal"
)


# ======================================================================
# PyTorch sub-modules
# ======================================================================
if HAS_TORCH:

    class GatedResidualNetwork(nn.Module):
        """GRN with GLU gating and a skip / residual connection."""

        def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)  # for GLU
            self.skip = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
            self.layer_norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            skip = self.skip(x)
            h = F.elu(self.fc1(x))
            h = self.dropout(h)
            gate_input = self.fc2(h)
            h, gate = gate_input.chunk(2, dim=-1)
            h = h * torch.sigmoid(gate)           # GLU
            return self.layer_norm(h + skip)       # residual

    class CausalTCNBlock(nn.Module):
        """
        Three parallel 1-D causal convolutions (kernel sizes 3, 5, 7)
        followed by concatenation, projection, and residual add.
        """

        def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1):
            super().__init__()
            ks = [3, 5, 7]
            self.convs = nn.ModuleList()
            for k in ks:
                # causal padding = kernel_size - 1 on the left
                self.convs.append(
                    nn.Conv1d(in_channels, out_channels, kernel_size=k, padding=k - 1)
                )
            self.proj = nn.Linear(out_channels * len(ks), out_channels)
            self.layer_norm = nn.LayerNorm(out_channels)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            # x: (batch, seq, channels)
            xt = x.transpose(1, 2)  # (batch, channels, seq)
            parts = []
            for conv in self.convs:
                c = conv(xt)
                # trim future (right side) to enforce causality
                c = c[:, :, :xt.size(2)]
                parts.append(c)
            cat = torch.cat(parts, dim=1)  # (batch, 3*out, seq)
            cat = cat.transpose(1, 2)      # (batch, seq, 3*out)
            h = self.dropout(F.gelu(self.proj(cat)))
            return self.layer_norm(h + x)  # residual

    class TFTLite(nn.Module):
        """
        Lightweight Temporal Fusion Transformer variant.

        Outputs
        -------
        account_logit : (batch, 1)
        daily_logits  : (batch, n_days)
        start_logits  : (batch, n_days)
        end_logits    : (batch, n_days)
        """

        def __init__(self, input_dim: int = 72, hidden_dim: int = 64,
                     n_heads: int = 4, n_days: int = 120):
            super().__init__()
            self.input_proj = GatedResidualNetwork(input_dim, hidden_dim)
            self.tcn = CausalTCNBlock(hidden_dim, hidden_dim)
            self.attention = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True)

            # Account-level pooling head
            self.pool_gate = nn.Linear(hidden_dim, 1)
            self.account_classifier = nn.Sequential(
                nn.Linear(hidden_dim, 32), nn.GELU(), nn.Linear(32, 1)
            )

            # Per-day heads
            self.daily_head = nn.Sequential(
                nn.Linear(hidden_dim, 32), nn.GELU(), nn.Linear(32, 1)
            )
            self.start_head = nn.Linear(hidden_dim, 1)
            self.end_head = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            # x: (batch, n_days, input_dim)
            h = self.input_proj(x)         # (batch, n_days, hidden_dim)
            h = self.tcn(h)                # (batch, n_days, hidden_dim)
            h_att, _ = self.attention(h, h, h)
            h = h + h_att                  # residual

            # Attention pooling for account-level prediction
            weights = torch.softmax(self.pool_gate(h).squeeze(-1), dim=1)  # (batch, n_days)
            pooled = (h * weights.unsqueeze(-1)).sum(dim=1)                # (batch, hidden_dim)
            account_logit = self.account_classifier(pooled)                # (batch, 1)

            daily_logits = self.daily_head(h).squeeze(-1)   # (batch, n_days)
            start_logits = self.start_head(h).squeeze(-1)   # (batch, n_days)
            end_logits = self.end_head(h).squeeze(-1)        # (batch, n_days)

            return account_logit, daily_logits, start_logits, end_logits


# ======================================================================
# Main class
# ======================================================================
class DailyTemporalEncoder:
    """Branch B of the HYDRA pipeline -- daily temporal patterns."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.n_folds = self.config.get("n_folds", 5)
        self.n_days = self.config.get("n_days", 120)
        self.input_dim = self.config.get("input_dim", 72)
        self.hidden_dim = self.config.get("hidden_dim", 64)
        self.n_heads = self.config.get("n_heads", 4)
        self.epochs = self.config.get("epochs", 8)
        self.batch_size = self.config.get("batch_size", 128)
        self.lr = self.config.get("lr", 5e-4)
        self.weight_decay = self.config.get("weight_decay", 1e-4)
        self.pos_weight = self.config.get("pos_weight", 35.0)
        self.halflife = self.config.get("halflife", 14)
        self.use_torch = HAS_TORCH and self.config.get("use_torch", True)

        logger.info("DailyTemporalEncoder  |  PyTorch=%s  use_torch=%s", HAS_TORCH, self.use_torch)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train_cv(
        self,
        calendar_data: np.ndarray,
        y_train: np.ndarray,
        fold_assignments: np.ndarray,
        calendar_test: np.ndarray,
        flag_dates: np.ndarray | None = None,
    ):
        """
        Parameters
        ----------
        calendar_data  : (N_train, n_days, input_dim)  daily feature tensor.
        y_train        : (N_train,) binary labels.
        fold_assignments: (N_train,) fold ids.
        calendar_test  : (N_test, n_days, input_dim) daily feature tensor.
        flag_dates     : (N_train,) day-index of mule flag (0-based) or -1 / NaN for negatives.

        Returns
        -------
        oof_preds, test_preds, daily_curves_oof, daily_curves_test, start_probs, end_probs
        """
        os.makedirs(ARTIFACT_DIR, exist_ok=True)

        if self.use_torch:
            try:
                return self._train_cv_torch(
                    calendar_data, y_train, fold_assignments, calendar_test, flag_dates
                )
            except Exception as e:
                logger.warning("PyTorch training failed (%s). Falling back to LightGBM.", e)

        # Fallback path
        return self._train_cv_lgb_fallback(
            calendar_data, y_train, fold_assignments, calendar_test
        )

    # ------------------------------------------------------------------
    # PyTorch path
    # ------------------------------------------------------------------
    def _train_cv_torch(self, calendar_data, y_train, fold_assignments, calendar_test, flag_dates):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_train = len(y_train)
        n_test = calendar_test.shape[0]
        n_days = calendar_data.shape[1]

        oof_preds = np.zeros(n_train, dtype=np.float64)
        test_preds_accum = np.zeros(n_test, dtype=np.float64)
        daily_oof = np.zeros((n_train, n_days), dtype=np.float32)
        daily_test_accum = np.zeros((n_test, n_days), dtype=np.float32)
        start_probs_oof = np.zeros((n_train, n_days), dtype=np.float32)
        end_probs_oof = np.zeros((n_train, n_days), dtype=np.float32)

        # Build auxiliary labels
        daily_labels, start_labels, end_labels = self._build_daily_labels(
            y_train, flag_dates, n_days
        )

        cal_test_t = torch.tensor(calendar_test, dtype=torch.float32)
        test_ds = TensorDataset(cal_test_t)
        test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)

        unique_folds = sorted(np.unique(fold_assignments))
        pos_weight_t = torch.tensor([self.pos_weight], dtype=torch.float32, device=device)

        for fold_i in unique_folds:
            logger.info("===== Temporal Encoder  |  Fold %d / %d =====", fold_i + 1, self.n_folds)
            trn_idx = np.where(fold_assignments != fold_i)[0]
            val_idx = np.where(fold_assignments == fold_i)[0]

            model = TFTLite(
                input_dim=self.input_dim, hidden_dim=self.hidden_dim,
                n_heads=self.n_heads, n_days=n_days,
            ).to(device)

            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=3)

            # Datasets
            trn_ds = TensorDataset(
                torch.tensor(calendar_data[trn_idx], dtype=torch.float32),
                torch.tensor(y_train[trn_idx], dtype=torch.float32),
                torch.tensor(daily_labels[trn_idx], dtype=torch.float32),
                torch.tensor(start_labels[trn_idx], dtype=torch.float32),
                torch.tensor(end_labels[trn_idx], dtype=torch.float32),
            )
            val_ds = TensorDataset(
                torch.tensor(calendar_data[val_idx], dtype=torch.float32),
                torch.tensor(y_train[val_idx], dtype=torch.float32),
            )
            trn_loader = DataLoader(trn_ds, batch_size=self.batch_size, shuffle=True, drop_last=True)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

            best_auc = 0.0
            best_state = None

            for epoch in range(self.epochs):
                model.train()
                epoch_loss = 0.0
                for batch in trn_loader:
                    x_b, y_b, daily_b, start_b, end_b = [t.to(device) for t in batch]
                    account_logit, daily_logits, start_logits, end_logits = model(x_b)

                    loss_account = F.binary_cross_entropy_with_logits(
                        account_logit.squeeze(-1), y_b, pos_weight=pos_weight_t
                    )
                    loss_daily = F.binary_cross_entropy_with_logits(daily_logits, daily_b)
                    # Use KL divergence for soft Gaussian boundary labels
                    loss_start = F.kl_div(
                        F.log_softmax(start_logits, dim=1),
                        start_b, reduction='batchmean'
                    )
                    loss_end = F.kl_div(
                        F.log_softmax(end_logits, dim=1),
                        end_b, reduction='batchmean'
                    )

                    # IoU-aware boundary distance loss (only for positive samples)
                    pos_mask = y_b > 0.5
                    if pos_mask.any():
                        pred_start_peak = torch.argmax(start_logits[pos_mask], dim=1).float()
                        pred_end_peak = torch.argmax(end_logits[pos_mask], dim=1).float()
                        true_start_peak = torch.argmax(start_b[pos_mask], dim=1).float()
                        true_end_peak = torch.argmax(end_b[pos_mask], dim=1).float()
                        boundary_dist = (
                            torch.abs(pred_start_peak - true_start_peak)
                            + torch.abs(pred_end_peak - true_end_peak)
                        ) / float(start_logits.size(1))
                        loss_boundary_dist = boundary_dist.mean()
                    else:
                        loss_boundary_dist = torch.tensor(0.0, device=device)

                    loss = (1.0 * loss_account
                            + 0.75 * loss_daily
                            + 0.6 * loss_start
                            + 0.6 * loss_end
                            + 0.3 * loss_boundary_dist)

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    epoch_loss += loss.item()

                scheduler.step(epoch)

                # Validate
                model.eval()
                val_preds_list = []
                val_y_list = []
                with torch.no_grad():
                    for vx, vy in val_loader:
                        vx = vx.to(device)
                        acc_logit, _, _, _ = model(vx)
                        val_preds_list.append(torch.sigmoid(acc_logit.squeeze(-1)).cpu().numpy())
                        val_y_list.append(vy.numpy())
                val_preds_arr = np.concatenate(val_preds_list)
                val_y_arr = np.concatenate(val_y_list)
                val_auc = roc_auc_score(val_y_arr, val_preds_arr)
                logger.info(
                    "  Epoch %d  loss=%.4f  val_AUC=%.5f  lr=%.2e",
                    epoch, epoch_loss / len(trn_loader), val_auc,
                    optimizer.param_groups[0]["lr"],
                )
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            # Restore best
            model.load_state_dict(best_state)
            model.eval()

            # OOF predictions for val fold
            with torch.no_grad():
                val_x_t = torch.tensor(calendar_data[val_idx], dtype=torch.float32).to(device)
                acc_logit, daily_logit, start_logit, end_logit = model(val_x_t)
                oof_preds[val_idx] = torch.sigmoid(acc_logit.squeeze(-1)).cpu().numpy()
                daily_oof[val_idx] = torch.sigmoid(daily_logit).cpu().numpy()
                start_probs_oof[val_idx] = torch.softmax(start_logit, dim=1).cpu().numpy()
                end_probs_oof[val_idx] = torch.softmax(end_logit, dim=1).cpu().numpy()

            # Test predictions
            fold_test_preds = []
            fold_daily_test = []
            with torch.no_grad():
                for (tx,) in test_loader:
                    tx = tx.to(device)
                    acc_l, daily_l, _, _ = model(tx)
                    fold_test_preds.append(torch.sigmoid(acc_l.squeeze(-1)).cpu().numpy())
                    fold_daily_test.append(torch.sigmoid(daily_l).cpu().numpy())
            test_preds_accum += np.concatenate(fold_test_preds)
            daily_test_accum += np.concatenate(fold_daily_test)

            # Save model
            torch.save(best_state, os.path.join(ARTIFACT_DIR, f"fold_{fold_i}_tft.pt"))
            logger.info("  Fold %d best val AUC=%.5f", fold_i, best_auc)

        test_preds = test_preds_accum / self.n_folds
        daily_curves_test = daily_test_accum / self.n_folds

        overall_auc = roc_auc_score(y_train, oof_preds)
        logger.info("Temporal Encoder  |  Overall OOF AUC = %.5f", overall_auc)

        return oof_preds, test_preds, daily_oof, daily_curves_test, start_probs_oof, end_probs_oof

    # ------------------------------------------------------------------
    # LightGBM fallback
    # ------------------------------------------------------------------
    def _train_cv_lgb_fallback(self, calendar_data, y_train, fold_assignments, calendar_test):
        logger.info("Temporal Encoder  |  Using LightGBM fallback")

        n_train = len(y_train)
        n_test = calendar_test.shape[0]
        n_days = calendar_data.shape[1]

        # Build temporal aggregate features
        X_train_agg = self._build_temporal_aggregates(calendar_data)
        X_test_agg = self._build_temporal_aggregates(calendar_test)
        n_feats = X_train_agg.shape[1]

        lgb_params = dict(
            objective="binary", metric="auc", boosting_type="gbdt",
            n_estimators=600, learning_rate=0.03, num_leaves=63,
            max_depth=7, min_child_samples=50, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
            scale_pos_weight=35.0, verbose=-1,
        )

        oof_preds = np.zeros(n_train, dtype=np.float64)
        test_preds_accum = np.zeros(n_test, dtype=np.float64)

        unique_folds = sorted(np.unique(fold_assignments))
        for fold_i in unique_folds:
            logger.info("===== Temporal LGB Fallback  |  Fold %d / %d =====", fold_i + 1, self.n_folds)
            trn_idx = np.where(fold_assignments != fold_i)[0]
            val_idx = np.where(fold_assignments == fold_i)[0]

            model = lgb.LGBMClassifier(**lgb_params)
            model.fit(
                X_train_agg[trn_idx], y_train[trn_idx],
                eval_set=[(X_train_agg[val_idx], y_train[val_idx])],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=50, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
            val_pred = model.predict_proba(X_train_agg[val_idx])[:, 1]
            oof_preds[val_idx] = val_pred
            test_preds_accum += model.predict_proba(X_test_agg)[:, 1]

            auc = roc_auc_score(y_train[val_idx], val_pred)
            logger.info("  LGB fallback fold %d AUC=%.5f", fold_i, auc)

            with open(os.path.join(ARTIFACT_DIR, f"fold_{fold_i}_lgb_fallback.pkl"), "wb") as f:
                pickle.dump(model, f)

        test_preds = test_preds_accum / self.n_folds

        # Fake daily curves (heuristic: use raw feature energy)
        daily_oof = self._heuristic_daily_curves(calendar_data, oof_preds)
        daily_test = self._heuristic_daily_curves(calendar_test, test_preds)
        start_probs = np.zeros((n_train, n_days), dtype=np.float32)
        end_probs = np.zeros((n_train, n_days), dtype=np.float32)

        overall_auc = roc_auc_score(y_train, oof_preds)
        logger.info("Temporal Encoder (fallback)  |  Overall OOF AUC = %.5f", overall_auc)

        return oof_preds, test_preds, daily_oof, daily_test, start_probs, end_probs

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _build_daily_labels(self, y_train, flag_dates, n_days):
        """
        Build weak daily labels, start labels, and end labels.

        - daily labels: exponential decay centred on flag_date (halflife=14).
        - start label: soft Gaussian centred at flag_date - 14 (sigma=3).
        - end label: soft Gaussian centred at flag_date (sigma=3).

        Soft Gaussian labels give the boundary heads a smooth gradient
        landscape instead of a single spike, improving convergence and
        tolerance for label noise in the flag_date annotation.
        """
        n = len(y_train)
        daily_labels = np.zeros((n, n_days), dtype=np.float32)
        start_labels = np.zeros((n, n_days), dtype=np.float32)
        end_labels = np.zeros((n, n_days), dtype=np.float32)

        decay_rate = math.log(2) / self.halflife
        boundary_sigma = 3.0  # Gaussian spread for soft boundary labels

        if flag_dates is None:
            flag_dates = np.full(n, n_days - 1, dtype=np.int64)

        days = np.arange(n_days, dtype=np.float32)

        for i in range(n):
            if y_train[i] <= 0:
                continue
            fd = int(flag_dates[i])
            if fd < 0 or np.isnan(fd):
                fd = n_days - 1
            fd = min(fd, n_days - 1)

            # Exponential decay centred on flag_date
            daily_labels[i] = np.exp(-decay_rate * np.abs(days - fd))

            # Soft Gaussian start label centred at flag_date - 14
            start_day = max(0, fd - 14)
            start_gauss = np.exp(-0.5 * ((days - start_day) / boundary_sigma) ** 2)
            start_labels[i] = start_gauss / (start_gauss.sum() + 1e-8)

            # Soft Gaussian end label centred at flag_date
            end_gauss = np.exp(-0.5 * ((days - fd) / boundary_sigma) ** 2)
            end_labels[i] = end_gauss / (end_gauss.sum() + 1e-8)

        return daily_labels, start_labels, end_labels

    def _build_temporal_aggregates(self, calendar_data: np.ndarray) -> np.ndarray:
        """
        Collapse (N, n_days, D) calendar into (N, ~60) aggregate features
        using rolling windows of 7, 14, 30, 60, 90 days.
        """
        n_samples = calendar_data.shape[0]
        windows = [7, 14, 30, 60, 90]
        feats_list = []

        # Mean across feature dims for each day -> (N, n_days)
        day_energy = calendar_data.mean(axis=2)

        for w in windows:
            # Rolling mean
            if day_energy.shape[1] >= w:
                rolling = np.stack([
                    day_energy[:, max(0, t - w):t].mean(axis=1) if t > 0 else np.zeros(n_samples)
                    for t in [day_energy.shape[1]]  # just use the last window
                ], axis=1)
                feats_list.append(day_energy[:, -w:].mean(axis=1, keepdims=True))
                feats_list.append(day_energy[:, -w:].std(axis=1, keepdims=True))
                feats_list.append(day_energy[:, -w:].max(axis=1, keepdims=True))
            else:
                feats_list.append(day_energy.mean(axis=1, keepdims=True))
                feats_list.append(day_energy.std(axis=1, keepdims=True))
                feats_list.append(day_energy.max(axis=1, keepdims=True))

        # Also add per-feature-dim aggregates for more signal
        # Mean and std across all days, for the first 15 feature dims
        n_feat_dims = min(calendar_data.shape[2], 15)
        for d in range(n_feat_dims):
            feats_list.append(calendar_data[:, :, d].mean(axis=1, keepdims=True))
            feats_list.append(calendar_data[:, :, d].std(axis=1, keepdims=True))

        agg = np.hstack(feats_list)
        # Replace NaN/Inf
        agg = np.nan_to_num(agg, nan=0.0, posinf=0.0, neginf=0.0)
        logger.info("Temporal aggregates shape: %s", agg.shape)
        return agg

    def _heuristic_daily_curves(
        self, calendar_data: np.ndarray, account_preds: np.ndarray
    ) -> np.ndarray:
        """
        Heuristic daily risk curves based on per-day feature energy
        scaled by the account-level prediction.
        """
        # (N, n_days) energy
        day_energy = calendar_data.mean(axis=2)
        # normalise per account to [0, 1]
        mins = day_energy.min(axis=1, keepdims=True)
        maxs = day_energy.max(axis=1, keepdims=True)
        denom = maxs - mins + 1e-8
        normed = (day_energy - mins) / denom
        # scale by account prediction
        curves = normed * account_preds[:, np.newaxis]
        return curves.astype(np.float32)
