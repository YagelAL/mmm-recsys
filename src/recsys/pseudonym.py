"""Published files never carry raw Amazon reviewer ids: a user is written as "u<index>"."""
import numpy as np


def pseudonyms(user_index):
    """Array of "u<index>" strings for an array of internal user indices."""
    return np.char.add("u", np.asarray(user_index).astype(str))
