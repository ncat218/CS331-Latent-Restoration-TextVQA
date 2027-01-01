# Locked experiment plan

Seed 20261127; reserve 120 TextOCR recognition-development images before TextVQA allocation; image-disjoint development/confirmation; one question per image. Exclude all Notebook 03/04 images and 02b train/holdout images. Development 300; confirmation up to 1000 remaining. Scales 0,.25,.5,.75,1. Primary: development TextVQA accuracy. Eligible nonzero scale must retain >=50% of capped macro CER gain of scale 1 over scale 0. Within 0.2 pp of best eligible accuracy choose smallest scale. Confirmation is never used to reselect. Cluster bootstrap by image.
