"""LiteUrbanNet: lightweight land-cover segmentation and its evaluation protocol.

Package layout
    utils       seeding, environment capture, atomic JSON
    data        dataset index, splits, class weights, tile dataset
    models      model zoo (one registry used by train / eval / benchmark)
    losses      Dice + class-weighted cross-entropy (+ auxiliary head)
    metrics     confusion matrices, IoU family, Boundary IoU, calibration
    evaluation  native-resolution inference and evaluation loop
    tta         test-time adaptation (AdaBN, TENT) for the domain-shift study
    stats       paired bootstrap, Pareto frontier
    experiments the experiment grid of the paper
    runner      helpers shared by the scripts (paths, loaders, checkpoints)
"""
__version__ = "1.0.0"
