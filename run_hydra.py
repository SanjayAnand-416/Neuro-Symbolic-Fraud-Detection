"""
HYDRA-MuleNet: Heterogeneous Yielding Detection with Robust Adaptation — Mule Network
Main entry point for the pipeline.
"""
import argparse
import sys
import os

# Ensure project root is on path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    # We want to be able to import 'core' etc. directly or as 'hydra_mulenet.core'
    sys.path.insert(0, PROJECT_ROOT)
    # Also add parent to allow 'import hydra_mulenet'
    sys.path.insert(0, os.path.dirname(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(description='HYDRA-MuleNet Pipeline')
    parser.add_argument('--config', type=str, default='hydra_mulenet/configs/default.yaml',
                        help='Path to config YAML file')
    parser.add_argument('--resume', action='store_true', default=True,
                        help='Resume from checkpoint (default: True)')
    parser.add_argument('--no-resume', dest='resume', action='store_false',
                        help='Start fresh, ignore checkpoints')
    parser.add_argument('--stage', type=int, default=None,
                        help='Run only a specific stage')
    parser.add_argument('--safe-mode', action='store_true', default=False,
                        help='Run in safe mode with fallbacks')
    args = parser.parse_args()

    # Import after path setup
    from hydra_mulenet.core.config import HydraConfig
    from hydra_mulenet.core.pipeline import HydraPipeline

    # Load config
    config = HydraConfig.from_yaml(args.config)
    if args.safe_mode:
        config._cfg.setdefault('pipeline', {})['safe_mode'] = True

    # Create and run pipeline
    pipeline = HydraPipeline(config, resume=args.resume)

    if args.stage is not None:
        pipeline.run_single_stage(args.stage)
    else:
        pipeline.run()


if __name__ == '__main__':
    main()
