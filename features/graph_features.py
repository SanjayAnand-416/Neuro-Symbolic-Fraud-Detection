"""
HYDRA-MuleNet: Graph Feature Engineering
Builds 89 graph features using DuckDB + NetworkX.
"""
import os
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger('hydra_mulenet')


class GraphFeatureBuilder:
    """Build graph features from transaction counterparty relationships."""

    def __init__(self, base_path, config=None):
        self.base_path = base_path
        self.config = config or {}
        self.artifacts_path = os.path.join(base_path, 'hydra_mulenet', 'artifacts')
        self.min_shared_cp = self.config.get('graph_min_shared_cp', 2)
        self.max_cp_frequency = self.config.get('graph_max_cp_frequency', 100)
        self.pagerank_alpha = self.config.get('graph_pagerank_alpha', 0.85)
        self.betweenness_k = self.config.get('graph_betweenness_k', 500)

    def build(self, conn, account_ids, cutoff_dates=None):
        """Build all graph features. Returns DataFrame with account_id + graph features."""
        logger.info("Building graph features...")

        # Step 1: DuckDB edge aggregation
        edge_features = self._build_edge_features(conn, account_ids, cutoff_dates)
        logger.info(f"Edge features built: {edge_features.shape}")

        # Step 2: Per-account DuckDB features
        account_graph_features = self._build_account_graph_features(conn, account_ids, cutoff_dates)
        logger.info(f"Account graph features built: {account_graph_features.shape}")

        # Step 3: NetworkX features (optional)
        nx_features = self._build_networkx_features(conn, account_ids, cutoff_dates)
        if nx_features is not None:
            logger.info(f"NetworkX features built: {nx_features.shape}")

        # Step 4: Temporal graph features
        temporal_graph = self._build_temporal_graph_features(conn, account_ids, cutoff_dates)
        logger.info(f"Temporal graph features built: {temporal_graph.shape}")

        # Merge all
        result = pd.DataFrame({'account_id': account_ids})
        for df in [edge_features, account_graph_features, temporal_graph]:
            if df is not None and len(df) > 0:
                result = result.merge(df, on='account_id', how='left')
        if nx_features is not None and len(nx_features) > 0:
            result = result.merge(nx_features, on='account_id', how='left')

        result = result.fillna(0)

        # Save
        out_path = os.path.join(self.artifacts_path, 'features', 'graph_dataset.parquet')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        result.to_parquet(out_path, index=False)
        logger.info(f"Graph features saved: {result.shape} -> {out_path}")

        return result

    def _build_edge_features(self, conn, account_ids, cutoff_dates=None):
        """Step 1: Per-account edge aggregate features from DuckDB."""
        account_list = "','".join(str(a) for a in account_ids[:50000])

        # Process in chunks to avoid oversized SQL
        chunk_size = 10000
        all_results = []

        for i in range(0, len(account_ids), chunk_size):
            chunk_ids = account_ids[i:i+chunk_size]
            id_list = "','".join(str(a) for a in chunk_ids)

            query = f"""
            WITH edges AS (
                SELECT
                    account_id,
                    counterparty_id,
                    COUNT(*) as edge_txn_count,
                    SUM(CASE WHEN txn_type='C' THEN 1 ELSE 0 END) as edge_credit_count,
                    SUM(CASE WHEN txn_type='D' THEN 1 ELSE 0 END) as edge_debit_count,
                    SUM(ABS(amount)) as edge_amount_sum,
                    COUNT(DISTINCT CAST(transaction_timestamp AS DATE)) as edge_active_days
                FROM transactions
                WHERE account_id IN ('{id_list}')
                  AND counterparty_id IS NOT NULL
                GROUP BY account_id, counterparty_id
            )
            SELECT
                account_id,
                COUNT(DISTINCT counterparty_id) as total_unique_cp,
                COUNT(DISTINCT CASE WHEN edge_credit_count > 0 THEN counterparty_id END) as fan_in_degree,
                COUNT(DISTINCT CASE WHEN edge_debit_count > 0 THEN counterparty_id END) as fan_out_degree,
                COUNT(DISTINCT CASE WHEN edge_credit_count > 0 AND edge_debit_count > 0 THEN counterparty_id END) as reciprocal_cp_count,
                MAX(edge_txn_count) * 1.0 / NULLIF(SUM(edge_txn_count), 0) as max_edge_concentration,
                STDDEV(edge_amount_sum) / NULLIF(AVG(edge_amount_sum), 0) as edge_amount_cv,
                AVG(edge_active_days) as avg_edge_active_days,
                SUM(CASE WHEN edge_txn_count = 1 THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(*), 0) as single_txn_cp_pct,
                MAX(edge_txn_count) as max_edge_txn_count,
                MIN(edge_txn_count) as min_edge_txn_count,
                AVG(edge_txn_count) as avg_edge_txn_count,
                SUM(edge_amount_sum) as total_edge_amount,
                AVG(edge_amount_sum) as avg_edge_amount,
                MAX(edge_amount_sum) as max_edge_amount
            FROM edges
            GROUP BY account_id
            """
            try:
                chunk_df = conn.execute(query).fetchdf()
                all_results.append(chunk_df)
            except Exception as e:
                logger.warning(f"Edge feature chunk {i} failed: {e}")

        if all_results:
            return pd.concat(all_results, ignore_index=True)
        return pd.DataFrame({'account_id': account_ids})

    def _build_account_graph_features(self, conn, account_ids, cutoff_dates=None):
        """Step 2: Higher-level per-account graph stats."""
        chunk_size = 10000
        all_results = []

        for i in range(0, len(account_ids), chunk_size):
            chunk_ids = account_ids[i:i+chunk_size]
            id_list = "','".join(str(a) for a in chunk_ids)

            query = f"""
            WITH cp_stats AS (
                SELECT
                    account_id,
                    counterparty_id,
                    COUNT(*) as txn_count,
                    SUM(ABS(amount)) as total_amount
                FROM transactions
                WHERE account_id IN ('{id_list}')
                  AND counterparty_id IS NOT NULL
                GROUP BY account_id, counterparty_id
            ),
            ranked AS (
                SELECT *,
                    ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY txn_count DESC) as rn,
                    SUM(txn_count) OVER (PARTITION BY account_id) as account_total_txn
                FROM cp_stats
            )
            SELECT
                account_id,
                SUM(CASE WHEN rn <= 3 THEN txn_count ELSE 0 END) * 1.0 / NULLIF(MAX(account_total_txn), 0) as top3_cp_concentration,
                SUM(CASE WHEN rn <= 5 THEN txn_count ELSE 0 END) * 1.0 / NULLIF(MAX(account_total_txn), 0) as top5_cp_concentration,
                SUM(CASE WHEN rn <= 1 THEN total_amount ELSE 0 END) * 1.0 / NULLIF(SUM(total_amount), 0) as top1_amount_concentration,
                COUNT(DISTINCT counterparty_id) as cp_diversity,
                CASE WHEN COUNT(DISTINCT counterparty_id) > 0
                     THEN -SUM((txn_count * 1.0 / NULLIF(MAX(account_total_txn), 0)) *
                              LN(txn_count * 1.0 / NULLIF(MAX(account_total_txn), 0) + 1e-10))
                     ELSE 0 END as cp_entropy
            FROM ranked
            GROUP BY account_id
            """
            try:
                chunk_df = conn.execute(query).fetchdf()
                all_results.append(chunk_df)
            except Exception as e:
                logger.warning(f"Account graph feature chunk {i} failed: {e}")

        if all_results:
            return pd.concat(all_results, ignore_index=True)
        return pd.DataFrame({'account_id': account_ids})

    def _build_networkx_features(self, conn, account_ids, cutoff_dates=None):
        """Step 3: NetworkX graph features - multi-hop, community, centrality."""
        try:
            import networkx as nx
            from networkx.algorithms.community import louvain_communities
        except ImportError:
            logger.warning("NetworkX not available. Skipping graph topology features.")
            return None

        logger.info("Building NetworkX projected graph...")

        try:
            # Get counterparty-to-accounts mapping
            query = """
            SELECT account_id, counterparty_id, COUNT(*) as txn_count
            FROM transactions
            WHERE counterparty_id IS NOT NULL
            GROUP BY account_id, counterparty_id
            """
            edges_df = conn.execute(query).fetchdf()

            # Count how many accounts each counterparty serves
            cp_account_counts = edges_df.groupby('counterparty_id')['account_id'].nunique()
            valid_cps = cp_account_counts[
                (cp_account_counts >= 2) & (cp_account_counts <= self.max_cp_frequency)
            ].index

            filtered = edges_df[edges_df['counterparty_id'].isin(valid_cps)]
            logger.info(f"Filtered to {len(valid_cps)} valid counterparties for graph projection")

            # Build projected account-account graph via shared counterparties
            from collections import defaultdict
            cp_to_accounts = filtered.groupby('counterparty_id')['account_id'].apply(set).to_dict()

            edge_weights = defaultdict(int)
            for cp_id, accounts in cp_to_accounts.items():
                accounts_list = sorted(accounts)
                for ii in range(len(accounts_list)):
                    for jj in range(ii + 1, min(len(accounts_list), ii + 30)):
                        pair = (accounts_list[ii], accounts_list[jj])
                        edge_weights[pair] += 1

            # Filter: keep edges with >= min_shared_cp shared counterparties
            G = nx.Graph()
            for (a, b), w in edge_weights.items():
                if w >= self.min_shared_cp:
                    G.add_edge(a, b, weight=w)

            logger.info(f"Projected graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

            # Compute features
            features = {}
            account_set = set(account_ids)

            # Multi-hop features
            for acc_id in account_ids:
                if acc_id not in G:
                    features[acc_id] = {
                        'graph_degree': 0, 'graph_weighted_degree': 0,
                        'graph_2hop_reach': 0, 'graph_3hop_reach': 0,
                        'graph_avg_neighbor_degree': 0, 'graph_max_neighbor_degree': 0,
                        'graph_neighbor_degree_std': 0, 'graph_avg_neighbor_weight': 0,
                    }
                    continue

                neighbors_1 = set(G.neighbors(acc_id))
                degree = len(neighbors_1)
                weighted_degree = sum(G[acc_id][n].get('weight', 1) for n in neighbors_1)

                # 2-hop
                neighbors_2 = set()
                for n in neighbors_1:
                    neighbors_2.update(G.neighbors(n))
                neighbors_2 -= neighbors_1
                neighbors_2.discard(acc_id)

                # 3-hop (capped)
                neighbors_3 = set()
                for n in list(neighbors_2)[:500]:
                    if len(neighbors_3) > 5000:
                        break
                    neighbors_3.update(G.neighbors(n))
                neighbors_3 -= neighbors_1 | neighbors_2
                neighbors_3.discard(acc_id)

                neighbor_degrees = [G.degree(n) for n in neighbors_1] if neighbors_1 else [0]
                neighbor_weights = [G[acc_id][n].get('weight', 1) for n in neighbors_1] if neighbors_1 else [0]

                features[acc_id] = {
                    'graph_degree': degree,
                    'graph_weighted_degree': weighted_degree,
                    'graph_2hop_reach': len(neighbors_2),
                    'graph_3hop_reach': len(neighbors_3),
                    'graph_avg_neighbor_degree': np.mean(neighbor_degrees),
                    'graph_max_neighbor_degree': max(neighbor_degrees),
                    'graph_neighbor_degree_std': np.std(neighbor_degrees) if len(neighbor_degrees) > 1 else 0,
                    'graph_avg_neighbor_weight': np.mean(neighbor_weights),
                }

            # PageRank
            logger.info("Computing PageRank...")
            try:
                pagerank = nx.pagerank(G, alpha=self.pagerank_alpha, weight='weight', max_iter=100)
            except Exception:
                pagerank = {}

            # Betweenness centrality (approximate)
            logger.info("Computing betweenness centrality...")
            try:
                k = min(self.betweenness_k, G.number_of_nodes())
                betweenness = nx.betweenness_centrality(G, k=k, weight='weight')
            except Exception:
                betweenness = {}

            # Eigenvector centrality
            logger.info("Computing eigenvector centrality...")
            try:
                eigenvector = nx.eigenvector_centrality_numpy(G, weight='weight')
            except Exception:
                eigenvector = {}

            # Community detection (Louvain)
            logger.info("Running Louvain community detection...")
            try:
                communities = louvain_communities(G, weight='weight', resolution=1.0, seed=42)
                account_to_community = {}
                for comm_id, members in enumerate(communities):
                    for member in members:
                        account_to_community[member] = comm_id
                community_sizes = {i: len(m) for i, m in enumerate(communities)}
            except Exception:
                account_to_community = {}
                communities = []
                community_sizes = {}

            # Assemble features
            for acc_id in account_ids:
                if acc_id not in features:
                    features[acc_id] = {
                        'graph_degree': 0, 'graph_weighted_degree': 0,
                        'graph_2hop_reach': 0, 'graph_3hop_reach': 0,
                        'graph_avg_neighbor_degree': 0, 'graph_max_neighbor_degree': 0,
                        'graph_neighbor_degree_std': 0, 'graph_avg_neighbor_weight': 0,
                    }

                features[acc_id]['pagerank'] = pagerank.get(acc_id, 0.0)
                features[acc_id]['betweenness_centrality'] = betweenness.get(acc_id, 0.0)
                features[acc_id]['eigenvector_centrality'] = eigenvector.get(acc_id, 0.0)

                comm_id = account_to_community.get(acc_id, -1)
                features[acc_id]['community_id'] = comm_id
                features[acc_id]['community_size'] = community_sizes.get(comm_id, 0)

                if comm_id >= 0 and acc_id in G and comm_id < len(communities):
                    comm_members = communities[comm_id]
                    neighbors = set(G.neighbors(acc_id))
                    intra = len(neighbors & comm_members)
                    features[acc_id]['intra_community_edge_ratio'] = intra / max(len(neighbors), 1)
                    comm_subgraph = G.subgraph(comm_members)
                    features[acc_id]['community_density'] = nx.density(comm_subgraph) if len(comm_members) > 1 else 0
                else:
                    features[acc_id]['intra_community_edge_ratio'] = 0
                    features[acc_id]['community_density'] = 0

            result = pd.DataFrame.from_dict(features, orient='index').reset_index()
            result.rename(columns={'index': 'account_id'}, inplace=True)
            logger.info(f"NetworkX features complete: {result.shape}")
            return result

        except Exception as e:
            logger.error(f"NetworkX graph build failed: {e}. Proceeding without topology features.")
            return None

    def _build_temporal_graph_features(self, conn, account_ids, cutoff_dates=None):
        """Step 4: Temporal graph evolution features from DuckDB."""
        chunk_size = 10000
        all_results = []

        for i in range(0, len(account_ids), chunk_size):
            chunk_ids = account_ids[i:i+chunk_size]
            id_list = "','".join(str(a) for a in chunk_ids)

            query = f"""
            WITH monthly_edges AS (
                SELECT
                    account_id,
                    DATE_TRUNC('month', CAST(transaction_timestamp AS TIMESTAMP)) AS txn_month,
                    COUNT(DISTINCT counterparty_id) AS monthly_unique_cp,
                    COUNT(*) AS monthly_edge_count
                FROM transactions
                WHERE account_id IN ('{id_list}')
                  AND counterparty_id IS NOT NULL
                GROUP BY account_id, txn_month
            ),
            lagged AS (
                SELECT
                    *,
                    LAG(monthly_unique_cp) OVER (PARTITION BY account_id ORDER BY txn_month) AS prev_unique_cp,
                    LAG(monthly_edge_count) OVER (PARTITION BY account_id ORDER BY txn_month) AS prev_edge_count
                FROM monthly_edges
            ),
            growth AS (
                SELECT
                    account_id,
                    AVG(CASE WHEN prev_unique_cp > 0 THEN (monthly_unique_cp - prev_unique_cp) * 1.0 / prev_unique_cp ELSE 0 END) AS avg_cp_growth_rate,
                    MAX(CASE WHEN prev_unique_cp > 0 THEN (monthly_unique_cp - prev_unique_cp) * 1.0 / prev_unique_cp ELSE 0 END) AS max_cp_growth_rate,
                    STDDEV(monthly_edge_count) / NULLIF(AVG(monthly_edge_count), 0) AS edge_count_cv,
                    COUNT(DISTINCT txn_month) AS active_months
                FROM lagged
                GROUP BY account_id
            ),
            recency AS (
                SELECT
                    account_id,
                    COUNT(DISTINCT counterparty_id) AS total_cp,
                    SUM(CASE WHEN CAST(transaction_timestamp AS TIMESTAMP) >= TIMESTAMP '2025-04-01' THEN 1 ELSE 0 END) AS recent_txn_count,
                    COUNT(DISTINCT CASE WHEN CAST(transaction_timestamp AS TIMESTAMP) >= TIMESTAMP '2025-04-01' THEN counterparty_id END) AS recent_cp_count
                FROM transactions
                WHERE account_id IN ('{id_list}')
                  AND counterparty_id IS NOT NULL
                GROUP BY account_id
            )
            SELECT
                g.account_id,
                g.avg_cp_growth_rate,
                g.max_cp_growth_rate,
                g.edge_count_cv,
                g.active_months,
                r.recent_cp_count * 1.0 / NULLIF(r.total_cp, 0) AS recent_cp_fraction,
                r.recent_txn_count * 1.0 / NULLIF(r.total_cp, 0) AS recent_txn_per_cp,
                r.total_cp AS graph_total_cp
            FROM growth g
            LEFT JOIN recency r ON g.account_id = r.account_id
            """
            try:
                chunk_df = conn.execute(query).fetchdf()
                all_results.append(chunk_df)
            except Exception as e:
                logger.warning(f"Temporal graph feature chunk {i} failed: {e}")

        if all_results:
            return pd.concat(all_results, ignore_index=True)
        return pd.DataFrame({'account_id': account_ids})
