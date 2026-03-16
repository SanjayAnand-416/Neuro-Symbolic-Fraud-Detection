"""
HYDRA-MuleNet Behavior Signal Builder
======================================
Computes 13 behaviour-pattern scores per account, each in [0, 1].
These scores serve as engineered meta-features for the static backbone and
as interpretability anchors for downstream localization.

Signals
-------
 1. dormant_activation         6. new_account_high_value    11. salary_cycle_exploit
 2. structuring                7. income_mismatch           12. branch_collusion
 3. rapid_pass_through         8. post_mobile_change_spike  13. mcc_amount_anomaly
 4. fan_in_fan_out             9. round_amount
 5. geographic_anomaly        10. layered_subtle
"""

import logging
import os
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_PATH = Path("/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi")
ARTIFACTS_DIR = BASE_PATH / "hydra_mulenet" / "artifacts" / "features"


def _sigmoid(x: np.ndarray, k: float = 1.0, x0: float = 0.0) -> np.ndarray:
    """Numerically-stable sigmoid mapping into [0, 1]."""
    z = k * (x - x0)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def _minmax_clip(s: pd.Series) -> pd.Series:
    """Min-max scale then clip to [0, 1]."""
    mn, mx = s.min(), s.max()
    if mx - mn < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return ((s - mn) / (mx - mn)).clip(0, 1)


class BehaviorSignalBuilder:
    """
    Compute 13 behaviour-pattern scores per account.

    Parameters
    ----------
    base_path : Path, optional
        Project root directory.
    conn : duckdb.DuckDBPyConnection, optional
        Existing DuckDB connection with raw views already created.
        If *None* a fresh connection is opened and views are set up.
    reference_date : str
        Cut-off / reference date for time-relative calculations.
    """

    SIGNAL_NAMES = [
        "dormant_activation",
        "structuring",
        "rapid_pass_through",
        "fan_in_fan_out",
        "geographic_anomaly",
        "new_account_high_value",
        "income_mismatch",
        "post_mobile_change_spike",
        "round_amount",
        "layered_subtle",
        "salary_cycle_exploit",
        "branch_collusion",
        "mcc_amount_anomaly",
    ]

    def __init__(
        self,
        base_path: Optional[Path] = None,
        conn: Optional[duckdb.DuckDBPyConnection] = None,
        reference_date: str = "2025-06-30",
    ):
        self.base_path = base_path or BASE_PATH
        self.reference_date = reference_date
        self.artifacts_dir = self.base_path / "hydra_mulenet" / "artifacts" / "features"
        os.makedirs(self.artifacts_dir, exist_ok=True)

        if conn is not None:
            self.conn = conn
            self._owns_conn = False
        else:
            self.conn = self._create_conn()
            self._owns_conn = True

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------
    def _create_conn(self) -> duckdb.DuckDBPyConnection:
        from hydra_mulenet.data.ingestion import DataIngestion

        ing = DataIngestion(base_path=self.base_path)
        conn = ing.connect_duckdb()
        ing.create_raw_views(conn)
        return conn

    # ------------------------------------------------------------------
    # Heavy-lifting: DuckDB aggregation
    # ------------------------------------------------------------------
    def _compute_account_stats(self) -> pd.DataFrame:
        """
        Aggregate per-account transaction statistics and master-data signals
        in a single wide DuckDB query.
        """
        sql = f"""
        WITH txn_agg AS (
            SELECT
                t.account_id,
                COUNT(*)                                           AS total_txn,
                SUM(ABS(t.amount))                                 AS total_amount,
                SUM(CASE WHEN t.txn_type = 'C' THEN t.amount ELSE 0 END) AS total_credit,
                SUM(CASE WHEN t.txn_type = 'D' THEN ABS(t.amount) ELSE 0 END) AS total_debit,
                COUNT(DISTINCT t.counterparty_id)                  AS unique_cp,
                COUNT(DISTINCT CAST(t.transaction_timestamp AS DATE)) AS active_days,
                MIN(CAST(t.transaction_timestamp AS DATE))         AS first_txn_date,
                MAX(CAST(t.transaction_timestamp AS DATE))         AS last_txn_date,
                -- structuring signals
                COUNT(CASE WHEN ABS(t.amount) BETWEEN 45000 AND 55000 THEN 1 END)
                    * 1.0 / GREATEST(COUNT(*), 1)                  AS near_50k_pct,
                COUNT(CASE WHEN CAST(t.amount AS BIGINT) % 1000 = 0 THEN 1 END)
                    * 1.0 / GREATEST(COUNT(*), 1)                  AS round_pct,
                -- pass-through
                LEAST(
                    SUM(CASE WHEN t.txn_type = 'C' THEN t.amount ELSE 0 END),
                    SUM(CASE WHEN t.txn_type = 'D' THEN ABS(t.amount) ELSE 0 END)
                ) / GREATEST(
                    GREATEST(
                        SUM(CASE WHEN t.txn_type = 'C' THEN t.amount ELSE 0 END),
                        SUM(CASE WHEN t.txn_type = 'D' THEN ABS(t.amount) ELSE 0 END)
                    ), 1
                ) AS pass_through_ratio,
                -- fan-in / fan-out
                COUNT(DISTINCT CASE WHEN t.txn_type = 'C' THEN t.counterparty_id END) AS fan_in,
                COUNT(DISTINCT CASE WHEN t.txn_type = 'D' THEN t.counterparty_id END) AS fan_out,
                -- temporal
                COUNT(CASE WHEN EXTRACT(HOUR FROM CAST(t.transaction_timestamp AS TIMESTAMP))
                      BETWEEN 22 AND 23
                      OR EXTRACT(HOUR FROM CAST(t.transaction_timestamp AS TIMESTAMP))
                      BETWEEN 0 AND 5 THEN 1 END)                 AS night_txn,
                -- amount variation per account
                STDDEV_POP(ABS(t.amount))                          AS amount_std,
                AVG(ABS(t.amount))                                 AS amount_mean,
                -- MCC-level amount CV (approx via max-MCC std)
                MAX(mcc_std.mcc_amount_cv)                         AS max_mcc_amount_cv,
                -- day-of-month distribution for salary-cycle
                COUNT(CASE WHEN EXTRACT(DAY FROM CAST(t.transaction_timestamp AS DATE))
                      BETWEEN 28 AND 31
                      OR EXTRACT(DAY FROM CAST(t.transaction_timestamp AS DATE))
                      BETWEEN 1 AND 3 THEN 1 END)
                    * 1.0 / GREATEST(COUNT(*), 1)                  AS month_boundary_pct
            FROM transactions t
            LEFT JOIN (
                SELECT account_id, mcc_code,
                       COALESCE(STDDEV_POP(ABS(amount)) / GREATEST(AVG(ABS(amount)), 1), 0)
                           AS mcc_amount_cv
                FROM transactions
                GROUP BY account_id, mcc_code
            ) mcc_std
                ON t.account_id = mcc_std.account_id
               AND t.mcc_code  = mcc_std.mcc_code
            GROUP BY t.account_id
        ),
        acct AS (
            SELECT
                a.account_id,
                a.account_opening_date,
                a.avg_balance,
                a.branch_code,
                a.branch_pin,
                a.last_mobile_update_date,
                DATE '{self.reference_date}' - CAST(a.account_opening_date AS DATE) AS account_age_days
            FROM accounts a
        ),
        dormancy AS (
            SELECT
                account_id,
                -- max gap between consecutive transaction dates (proxy for dormancy)
                MAX(gap_days) AS max_inactive_gap
            FROM (
                SELECT account_id,
                       CAST(transaction_timestamp AS DATE) AS txn_date,
                       CAST(transaction_timestamp AS DATE)
                         - LAG(CAST(transaction_timestamp AS DATE))
                           OVER (PARTITION BY account_id ORDER BY transaction_timestamp)
                           AS gap_days
                FROM transactions
            ) sub
            GROUP BY account_id
        )
        SELECT
            txn_agg.*,
            acct.account_age_days,
            acct.avg_balance,
            acct.branch_code,
            acct.branch_pin,
            acct.last_mobile_update_date,
            COALESCE(dormancy.max_inactive_gap, 0) AS max_inactive_gap
        FROM txn_agg
        JOIN acct ON txn_agg.account_id = acct.account_id
        LEFT JOIN dormancy ON txn_agg.account_id = dormancy.account_id
        """
        logger.info("BehaviorSignalBuilder: running account-level aggregation via DuckDB")
        df = self.conn.execute(sql).fetchdf()
        logger.info("BehaviorSignalBuilder: aggregation returned %d accounts", len(df))
        return df

    def _get_branch_mule_rates(self) -> pd.DataFrame:
        """Return branch-level mule rate computed on train data only."""
        sql = """
        SELECT
            a.branch_code,
            AVG(CAST(tl.is_mule AS DOUBLE)) AS branch_mule_rate
        FROM train_labels tl
        JOIN accounts a ON tl.account_id = a.account_id
        GROUP BY a.branch_code
        """
        try:
            return self.conn.execute(sql).fetchdf()
        except Exception as exc:
            logger.warning("Could not compute branch mule rates: %s", exc)
            return pd.DataFrame(columns=["branch_code", "branch_mule_rate"])

    # ------------------------------------------------------------------
    # Signal scoring
    # ------------------------------------------------------------------
    def build(self) -> pd.DataFrame:
        """
        Compute all 13 behaviour scores and return a DataFrame with
        ``account_id`` + 13 score columns + ``max_behavior_score`` +
        ``n_behaviors_triggered``.
        """
        df = self._compute_account_stats()

        scores = pd.DataFrame({"account_id": df["account_id"]})

        # 1. dormant_activation
        #    High if account was inactive 30+ days then suddenly active recently
        raw = (df["max_inactive_gap"].fillna(0).astype(float) - 30.0) / 30.0
        scores["dormant_activation"] = _sigmoid(raw.values, k=2.0, x0=0.0)

        # 2. structuring
        #    High if near_50k_pct > 0.1 or round_amount_pct > 0.3
        s = (df["near_50k_pct"].fillna(0) / 0.1 + df["round_pct"].fillna(0) / 0.3) / 2.0
        scores["structuring"] = s.clip(0, 1).values

        # 3. rapid_pass_through
        #    High if pass_through_ratio > 0.7 and txn_per_day > 5
        txn_per_day = df["total_txn"].fillna(0) / df["active_days"].clip(lower=1).fillna(1)
        pt = df["pass_through_ratio"].fillna(0)
        raw_rp = (pt / 0.7) * 0.5 + (txn_per_day / 5.0) * 0.5
        scores["rapid_pass_through"] = raw_rp.clip(0, 1).values

        # 4. fan_in_fan_out
        #    High if fan_in > 10 and fan_out > 10
        fi = df["fan_in"].fillna(0).astype(float)
        fo = df["fan_out"].fillna(0).astype(float)
        raw_fio = (np.minimum(fi, fo) / 10.0)
        scores["fan_in_fan_out"] = _sigmoid(raw_fio.values, k=3.0, x0=0.5)

        # 5. geographic_anomaly (placeholder -- use branch_pin mismatch as proxy)
        #    We flag when branch_pin is null or differs from expected pattern
        bp = df["branch_pin"].fillna(-1).astype(float)
        scores["geographic_anomaly"] = np.where(bp < 0, 0.5, 0.0).astype(float)

        # 6. new_account_high_value
        #    High if account_age < 180 and total_amount > 500000
        age = df["account_age_days"].fillna(9999).astype(float)
        amt = df["total_amount"].fillna(0).astype(float)
        age_score = np.clip(1.0 - age / 180.0, 0, 1)
        amt_score = _sigmoid(amt, k=1e-5, x0=500000)
        scores["new_account_high_value"] = (age_score * amt_score).clip(0, 1).values

        # 7. income_mismatch
        #    High if total_amount > 10 * avg_balance
        avg_bal = df["avg_balance"].fillna(1).astype(float).clip(lower=1)
        ratio = amt / (10.0 * avg_bal)
        scores["income_mismatch"] = _sigmoid(ratio.values, k=2.0, x0=1.0)

        # 8. post_mobile_change_spike
        #    High if days_since_mobile_update < 30 and txn_per_day > 3
        mobile_dt = pd.to_datetime(df["last_mobile_update_date"], errors="coerce")
        ref = pd.Timestamp(self.reference_date)
        days_since_mobile = (ref - mobile_dt).dt.days.fillna(9999).astype(float)
        mobile_score = np.clip(1.0 - days_since_mobile / 30.0, 0, 1)
        txn_score = _sigmoid(txn_per_day.values, k=1.0, x0=3.0)
        scores["post_mobile_change_spike"] = (mobile_score.values * txn_score).clip(0, 1)

        # 9. round_amount
        #    High if round_amount_pct > 0.5
        scores["round_amount"] = _sigmoid(
            df["round_pct"].fillna(0).values, k=5.0, x0=0.5
        )

        # 10. layered_subtle
        #     High if pass_through > 0.5 and amount_cv < 0.3 (consistent amounts)
        amount_cv = (
            df["amount_std"].fillna(0).astype(float)
            / df["amount_mean"].clip(lower=1).fillna(1).astype(float)
        )
        cv_score = np.clip(1.0 - amount_cv.values / 0.3, 0, 1)
        pt_score = _sigmoid(pt.values, k=5.0, x0=0.5)
        scores["layered_subtle"] = (pt_score * cv_score).clip(0, 1)

        # 11. salary_cycle_exploit
        #     High if periodic spikes near month boundaries
        scores["salary_cycle_exploit"] = _sigmoid(
            df["month_boundary_pct"].fillna(0).values, k=5.0, x0=0.3
        )

        # 12. branch_collusion
        #     High if branch has > 5% mule rate (train-only)
        branch_rates = self._get_branch_mule_rates()
        if not branch_rates.empty:
            df_br = df[["account_id", "branch_code"]].merge(
                branch_rates, on="branch_code", how="left"
            )
            br_rate = df_br["branch_mule_rate"].fillna(0).astype(float)
            scores["branch_collusion"] = _sigmoid(br_rate.values, k=20.0, x0=0.05)
        else:
            scores["branch_collusion"] = 0.0

        # 13. mcc_amount_anomaly
        #     High if max_mcc_amount_cv is high
        scores["mcc_amount_anomaly"] = _sigmoid(
            df["max_mcc_amount_cv"].fillna(0).astype(float).values, k=2.0, x0=1.0
        )

        # ---- Aggregate meta-features ----
        signal_cols = self.SIGNAL_NAMES
        scores["max_behavior_score"] = scores[signal_cols].max(axis=1)
        scores["n_behaviors_triggered"] = (scores[signal_cols] > 0.5).sum(axis=1).astype(int)

        # ---- Persist ----
        out_path = self.artifacts_dir / "behavior_scores.parquet"
        scores.to_parquet(out_path, index=False, engine="pyarrow")
        logger.info(
            "BehaviorSignalBuilder: saved %d accounts x %d columns -> %s",
            len(scores), len(scores.columns), out_path,
        )
        return scores


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    builder = BehaviorSignalBuilder()
    result = builder.build()
    print(f"Behavior scores shape: {result.shape}")
    print(result.describe())
