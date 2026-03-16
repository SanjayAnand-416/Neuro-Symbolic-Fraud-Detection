# HYDRA-MuleNet Architecture Report

## Architecture
**Heterogeneous Yielding Detection with Robust Adaptation — Mule Network**

### Branches
- **Static Backbone**: LightGBM + XGBoost + CatBoost ensemble on 150+ features
- **Temporal**: LightGBM on monthly temporal aggregates
- **Graph**: LightGBM on 60+ graph features (DuckDB + NetworkX)
- **Fusion**: Meta-learner stacking with rank-normalization + gamma sharpening

### Why this is a credible competitor to MuleHunter.AI
1. AI/ML-based: Multi-branch ensemble
2. Faster: Dense daily scoring
3. Constant learning: Drift monitoring hooks
4. Centralized intelligence: Cross-entity graph
5. Production-grade: Checkpoint-resume self-heal pipeline
