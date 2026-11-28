"""
lead_subsets.py. Which leads carry the CAD/CHD information? (lead-subset study)
The subsets were fixed before any training.

Each subset is a set of channels of the 12-lead cache (channel order = ecg_preprocess.EXPECT_LEADS:
I, II, III, aVR, aVF, aVL, V1-V6). Models are trained with train.py --which 12lead --leads <name>. Everything
else (architecture, hyperparameters, folds, seeds, patients, preprocessing) is identical to rebuild1.
"""
from ecg_preprocess import EXPECT_LEADS

SINGLE = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SUBSETS = {**{f"single_{l}": (l,) for l in SINGLE},
           "pair_I_II": ("I", "II"),
           "limb6": ("I", "II", "III", "aVR", "aVL", "aVF"),
           "precordial6": ("V1", "V2", "V3", "V4", "V5", "V6")}


def channels(name):
    """Channel indices into the 12-lead cache, in the order the subset lists them."""
    return [EXPECT_LEADS.index(l) for l in SUBSETS[name]]
