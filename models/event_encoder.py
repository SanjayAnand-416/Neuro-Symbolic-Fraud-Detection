"""
HYDRA-MuleNet Branch C: Event Encoder
=======================================
Primary: Bidirectional GRU with attention over variable-length event
         sequences (PyTorch).
Fallback: LightGBM on hand-crafted event-level aggregate features.
"""

import os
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
    from torch.utils.data import DataLoader, Dataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ARTIFACT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "artifacts", "models", "event"
)


# ======================================================================
# PyTorch model
# ======================================================================
if HAS_TORCH:

    class EventBiGRU(nn.Module):
        """
        Bidirectional GRU with learned attention pooling.

        Outputs
        -------
        account_logit : (batch, 1)
        step_logits   : (batch, max_events)
        """

        def __init__(self, input_dim: int = 28, hidden_dim: int = 64,
                     n_layers: int = 2, dropout: float = 0.2):
            super().__init__()
            self.gru = nn.GRU(
                input_dim, hidden_dim, n_layers,
                batch_first=True, bidirectional=True, dropout=dropout,
            )
            self.attention = nn.Linear(hidden_dim * 2, 1)
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim * 2, 32), nn.GELU(), nn.Linear(32, 1)
            )
            self.step_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, 16), nn.GELU(), nn.Linear(16, 1)
            )

        def forward(self, x, lengths):
            # x: (batch, max_events, input_dim)
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            output, _ = self.gru(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
            # output: (batch, max_events, hidden_dim*2)

            # Attention pooling (mask padded positions)
            attn_scores = self.attention(output).squeeze(-1)  # (batch, max_events)
            # Create mask: 1 for valid, 0 for padded
            max_len = output.size(1)
            mask = torch.arange(max_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
            attn_scores = attn_scores.masked_fill(~mask, float("-inf"))
            attn_weights = torch.softmax(attn_scores, dim=1)           # (batch, max_events)
            pooled = (output * attn_weights.unsqueeze(-1)).sum(dim=1)  # (batch, hidden*2)

            account_logit = self.classifier(pooled)                     # (batch, 1)
            step_logits = self.step_head(output).squeeze(-1)            # (batch, max_events)
            return account_logit, step_logits

    class EventDataset(Dataset):
        """Wraps padded event sequences, labels, and lengths."""

        def __init__(self, events, labels, lengths, step_labels=None):
            self.events = torch.tensor(events, dtype=torch.float32)
            self.labels = torch.tensor(labels, dtype=torch.float32)
            self.lengths = torch.tensor(lengths, dtype=torch.long)
            if step_labels is not None:
                self.step_labels = torch.tensor(step_labels, dtype=torch.float32)
            else:
                self.step_labels = torch.zeros(events.shape[0], events.shape[1], dtype=torch.float32)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return self.events[idx], self.labels[idx], self.lengths[idx], self.step_labels[idx]


# ======================================================================
# Main class
# ======================================================================
class EventEncoder:
    """Branch C of the HYDRA pipeline -- event-sequence modelling."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.n_folds = self.config.get("n_folds", 5)
        self.input_dim = self.config.get("input_dim", 28)
        self.hidden_dim = self.config.get("hidden_dim", 64)
        self.n_layers = self.config.get("n_layers", 2)
        self.dropout = self.config.get("dropout", 0.2)
        self.epochs = self.config.get("epochs", 8)
        self.batch_size = self.config.get("batch_size", 128)
        self.lr = self.config.get("lr", 5e-4)
        self.pos_weight = self.config.get("pos_weight", 35.0)
        self.use_torch = HAS_TORCH and self.config.get("use_torch", True)

        logger.info("EventEncoder  |  PyTorch=%s  use_torch=%s", HAS_TORCH, self.use_torch)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train_cv(
        self,
        event_data: np.ndarray,
        event_lengths: np.ndarray,
        y_train: np.ndarray,
        fold_assignments: np.ndarray,
        event_test: np.ndarray,
        event_lengths_test: np.ndarray,
        step_labels: np.ndarray | None = None,
    ):
        """
        Parameters
        ----------
        event_data        : (N_train, max_events, input_dim) padded event features.
        event_lengths     : (N_train,) actual sequence lengths.
        y_train           : (N_train,) binary labels.
        fold_assignments  : (N_train,) fold ids.
        event_test        : (N_test, max_events, input_dim)
        event_lengths_test: (N_test,)
        step_labels       : (N_train, max_events) optional per-step binary labels.

        Returns
        -------
        oof_preds, test_preds
        """
        os.makedirs(ARTIFACT_DIR, exist_ok=True)

        if self.use_torch:
            try:
                return self._train_cv_torch(
                    event_data, event_lengths, y_train, fold_assignments,
                    event_test, event_lengths_test, step_labels,
                )
            except Exception as e:
                logger.warning("PyTorch training failed (%s). Falling back to LightGBM.", e)

        return self._train_cv_lgb_fallback(
            event_data, event_lengths, y_train, fold_assignments,
            event_test, event_lengths_test,
        )

    # ------------------------------------------------------------------
    # PyTorch path
    # ------------------------------------------------------------------
    def _train_cv_torch(
        self, event_data, event_lengths, y_train, fold_assignments,
        event_test, event_lengths_test, step_labels,
    ):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_train = len(y_train)
        n_test = event_test.shape[0]
        pos_weight_t = torch.tensor([self.pos_weight], dtype=torch.float32, device=device)

        oof_preds = np.zeros(n_train, dtype=np.float64)
        test_preds_accum = np.zeros(n_test, dtype=np.float64)

        # Build step labels if not provided: all zeros for negatives, all ones for positives
        if step_labels is None:
            step_labels = np.zeros_like(event_data[:, :, 0], dtype=np.float32)
            for i in range(n_train):
                if y_train[i] > 0:
                    step_labels[i, :event_lengths[i]] = 1.0

        unique_folds = sorted(np.unique(fold_assignments))

        for fold_i in unique_folds:
            logger.info("===== Event Encoder  |  Fold %d / %d =====", fold_i + 1, self.n_folds)
            trn_idx = np.where(fold_assignments != fold_i)[0]
            val_idx = np.where(fold_assignments == fold_i)[0]

            model = EventBiGRU(
                input_dim=self.input_dim, hidden_dim=self.hidden_dim,
                n_layers=self.n_layers, dropout=self.dropout,
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

            trn_ds = EventDataset(
                event_data[trn_idx], y_train[trn_idx],
                event_lengths[trn_idx], step_labels[trn_idx],
            )
            val_ds = EventDataset(
                event_data[val_idx], y_train[val_idx], event_lengths[val_idx],
            )
            trn_loader = DataLoader(trn_ds, batch_size=self.batch_size, shuffle=True, drop_last=True)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

            best_auc = 0.0
            best_state = None

            for epoch in range(self.epochs):
                model.train()
                epoch_loss = 0.0
                for x_b, y_b, len_b, step_b in trn_loader:
                    x_b, y_b, len_b, step_b = (
                        x_b.to(device), y_b.to(device), len_b.to(device), step_b.to(device)
                    )
                    account_logit, step_logits = model(x_b, len_b)

                    loss_account = F.binary_cross_entropy_with_logits(
                        account_logit.squeeze(-1), y_b, pos_weight=pos_weight_t
                    )
                    # Mask step loss to valid positions
                    max_len = step_logits.size(1)
                    mask = torch.arange(max_len, device=device).unsqueeze(0) < len_b.unsqueeze(1)
                    step_loss_raw = F.binary_cross_entropy_with_logits(
                        step_logits, step_b[:, :max_len], reduction="none"
                    )
                    loss_step = (step_loss_raw * mask.float()).sum() / mask.float().sum().clamp(min=1)

                    loss = 1.0 * loss_account + 0.3 * loss_step

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    epoch_loss += loss.item()

                scheduler.step()

                # Validate
                model.eval()
                val_preds_list, val_y_list = [], []
                with torch.no_grad():
                    for vx, vy, vl, _ in val_loader:
                        vx, vl = vx.to(device), vl.to(device)
                        acc_logit, _ = model(vx, vl)
                        val_preds_list.append(torch.sigmoid(acc_logit.squeeze(-1)).cpu().numpy())
                        val_y_list.append(vy.numpy())
                val_p = np.concatenate(val_preds_list)
                val_y = np.concatenate(val_y_list)
                val_auc = roc_auc_score(val_y, val_p)
                logger.info(
                    "  Epoch %d  loss=%.4f  val_AUC=%.5f",
                    epoch, epoch_loss / len(trn_loader), val_auc,
                )
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            # Restore best checkpoint
            model.load_state_dict(best_state)
            model.eval()

            # OOF
            with torch.no_grad():
                vx_t = torch.tensor(event_data[val_idx], dtype=torch.float32).to(device)
                vl_t = torch.tensor(event_lengths[val_idx], dtype=torch.long).to(device)
                acc_logit, _ = model(vx_t, vl_t)
                oof_preds[val_idx] = torch.sigmoid(acc_logit.squeeze(-1)).cpu().numpy()

            # Test
            test_ds = EventDataset(
                event_test, np.zeros(n_test), event_lengths_test,
            )
            test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)
            fold_test = []
            with torch.no_grad():
                for tx, _, tl, _ in test_loader:
                    tx, tl = tx.to(device), tl.to(device)
                    acc_l, _ = model(tx, tl)
                    fold_test.append(torch.sigmoid(acc_l.squeeze(-1)).cpu().numpy())
            test_preds_accum += np.concatenate(fold_test)

            torch.save(best_state, os.path.join(ARTIFACT_DIR, f"fold_{fold_i}_bigru.pt"))
            logger.info("  Fold %d best val AUC=%.5f", fold_i, best_auc)

        test_preds = test_preds_accum / self.n_folds
        overall_auc = roc_auc_score(y_train, oof_preds)
        logger.info("Event Encoder  |  Overall OOF AUC = %.5f", overall_auc)

        return oof_preds, test_preds

    # ------------------------------------------------------------------
    # LightGBM fallback
    # ------------------------------------------------------------------
    def _train_cv_lgb_fallback(
        self, event_data, event_lengths, y_train, fold_assignments,
        event_test, event_lengths_test,
    ):
        logger.info("Event Encoder  |  Using LightGBM fallback")

        X_train_agg = self._build_event_aggregates(event_data, event_lengths)
        X_test_agg = self._build_event_aggregates(event_test, event_lengths_test)

        n_train = len(y_train)
        n_test = event_test.shape[0]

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
            logger.info("===== Event LGB Fallback  |  Fold %d / %d =====", fold_i + 1, self.n_folds)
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
        overall_auc = roc_auc_score(y_train, oof_preds)
        logger.info("Event Encoder (fallback)  |  Overall OOF AUC = %.5f", overall_auc)

        return oof_preds, test_preds

    # ------------------------------------------------------------------
    # Feature engineering helpers
    # ------------------------------------------------------------------
    def _build_event_aggregates(
        self, event_data: np.ndarray, event_lengths: np.ndarray
    ) -> np.ndarray:
        """
        Collapse (N, max_events, D) into ~40 aggregate features per account.

        Features include:
        - Inter-arrival time statistics (mean, std, min, max, p10, p50, p90)
        - Burst count (inter-arrival < 60 seconds, assuming first feature is timestamp)
        - Amount statistics per event-position quartile
        - Overall per-feature aggregates (mean, std, max)
        """
        n_samples = event_data.shape[0]
        feat_list = []

        for i in range(n_samples):
            length = int(event_lengths[i])
            seq = event_data[i, :max(length, 1), :]  # (length, D)
            row = []

            # Inter-arrival times (assuming feature 0 is a timestamp or time-delta)
            if seq.shape[1] > 0 and length > 1:
                timestamps = seq[:, 0]
                inter_arrival = np.diff(timestamps)
                if len(inter_arrival) > 0:
                    row.extend([
                        np.mean(inter_arrival),
                        np.std(inter_arrival),
                        np.min(inter_arrival),
                        np.max(inter_arrival),
                        np.percentile(inter_arrival, 10),
                        np.percentile(inter_arrival, 50),
                        np.percentile(inter_arrival, 90),
                    ])
                    # Burst count: inter-arrival < 60 (assume unit is seconds)
                    row.append(float(np.sum(inter_arrival < 60)))
                else:
                    row.extend([0.0] * 8)
            else:
                row.extend([0.0] * 8)

            # Amount stats per quartile (assuming feature 1 is amount)
            if seq.shape[1] > 1 and length > 0:
                amounts = seq[:, 1]
                quartile_size = max(1, length // 4)
                for q in range(4):
                    start = q * quartile_size
                    end = min((q + 1) * quartile_size, length)
                    q_amounts = amounts[start:end]
                    if len(q_amounts) > 0:
                        row.extend([np.mean(q_amounts), np.std(q_amounts), np.max(q_amounts)])
                    else:
                        row.extend([0.0, 0.0, 0.0])
            else:
                row.extend([0.0] * 12)

            # Overall per-feature aggregates for first 6 feature dims
            n_feat_dims = min(seq.shape[1], 6)
            for d in range(n_feat_dims):
                vals = seq[:, d]
                row.extend([np.mean(vals), np.std(vals), np.max(vals)])
            # Pad if fewer than 6 dims
            for _ in range(6 - n_feat_dims):
                row.extend([0.0, 0.0, 0.0])

            # Length and log-length
            row.append(float(length))
            row.append(float(np.log1p(length)))

            feat_list.append(row)

        agg = np.array(feat_list, dtype=np.float32)
        agg = np.nan_to_num(agg, nan=0.0, posinf=0.0, neginf=0.0)
        logger.info("Event aggregates shape: %s", agg.shape)
        return agg
