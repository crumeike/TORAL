"""Class order of the TORAL dataset and its mapping to damage rank.

The label files and data.yaml store the damage states in this order:

    index:  0           1             2              3             4
    name:   DS1-Slight  DS2-Moderate  DS3-Extensive  DS4-Complete  DS0-Undamaged

so the model's class index is NOT the damage rank. The ordinal losses use MODEL_TO_RANK
to compute distances on the damage scale, and evaluation uses RANK_TO_MODEL to reorder
the confusion matrix to DS0..DS4.
"""

import torch

NUM_CLASSES = 5

CLASS_NAMES_MODEL = ['DS1-Slight', 'DS2-Moderate', 'DS3-Extensive', 'DS4-Complete', 'DS0-Undamaged']
CLASS_NAMES_ORDINAL = ['DS0-Undamaged', 'DS1-Slight', 'DS2-Moderate', 'DS3-Extensive', 'DS4-Complete']

# Damage rank (DS number) of each model class index.
MODEL_TO_RANK = [1, 2, 3, 4, 0]

# Model class index of each damage rank (DS0..DS4).
RANK_TO_MODEL = [4, 0, 1, 2, 3]


def rank_tensor(device=None):
    """MODEL_TO_RANK as a float tensor, for indexing and expectations inside the losses."""
    return torch.tensor(MODEL_TO_RANK, dtype=torch.float32, device=device)
