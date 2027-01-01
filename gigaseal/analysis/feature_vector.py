"""
This script is a partial port of the legacy "_legacy/run_APisolation_ipfx_fv_ic1.py" analysis script.
This code is a work in progress and is not yet fully functional. It is intended to be used as a reference for future development of the analysis framework.
The goal of this analysis is to pull feature "vectors" A la Gouwens et al. 2019, and to use them to cluster sweeps and/or cells based on their electrophysiological properties.
In this case, it wrangles heavily the old ipfx featureExtractor code, and is not yet fully integrated into the new analysis framework. It is intended to be used as a reference for future development of the analysis framework.
"""
import logging

from ipfx import feature_vectors
import numpy as np

from .core.base import AnalysisBase

logger = logging.getLogger(__name__)

class FeatureVectorAnalysis(AnalysisBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def analyze(self, x,y,c, celldata=None, **kwargs):
        raise NotImplementedError("FeatureVectorAnalysis is not yet implemented")