"""Waveform tree segmentation (FAST_TREEWAVE): a self-contained feature package.

Ported from the FAST-GC QGIS/CloudCompare plugin, where it was prototyped and iterated on against
real benchmark plots before being formalised here as part of the engine proper. Every module in
this package is numpy/scipy-only (treewave_algo, treemetrics, crownshp, cdm, treemaps); ``stage.py``
is the only module that also needs laspy, and it is the only entry point the rest of fastgc calls
(see ``fastgc.treewave.run_treewave_from_processed_root``).
"""
