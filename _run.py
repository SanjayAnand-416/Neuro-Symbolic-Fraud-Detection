#!/usr/bin/env python
import sys
sys.path.insert(0, '/Users/tejeshwarcdr/Desktop/IIT_Delhi/IIT_Delhi')
from hydra_mulenet.core.pipeline import HydraPipeline
from hydra_mulenet.core.config import HydraConfig
config = HydraConfig.from_yaml('hydra_mulenet/configs/default.yaml')
pipeline = HydraPipeline(config=config, resume=True)
results = pipeline.run()
