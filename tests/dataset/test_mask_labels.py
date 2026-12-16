"""Check exact recovery of mask classes and owners without a graphics context."""

import numpy as np
import pytest
from dataset.labels.masks import mask_label_map, split_mask_labels


def test_label_ids_preserve_classes_slots_and_weapon_colors():
    colors = np.arange(30, dtype=np.uint8).reshape(10, 3) + 30
    labels = mask_label_map({7: 0, 255: 9}, colors, np.array([110, 118, 130], dtype=np.uint8))
    image = np.array([[0, 1, 2, 11, 12, 21, 22]], dtype=np.uint8)
    recovered = split_mask_labels(image, dict(label_map=labels))
    np.testing.assert_array_equal(recovered["fp_viewmodel"], [[0, 1, 0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(recovered["other_players"], [[0, 0, 7, 255, 0, 0, 0]])
    np.testing.assert_array_equal(recovered["weapons"][0, 4:], [colors[0] // 2, colors[9] // 2, [110, 118, 130]])
    regions = [recovered["fp_viewmodel"] > 0, recovered["other_players"] > 0, recovered["weapons"].any(axis=2)]
    assert all(not (a & b).any() for i, a in enumerate(regions) for b in regions[i + 1:])
    with pytest.raises(ValueError, match="Unknown mask"):
        split_mask_labels(np.array([[23]], dtype=np.uint8), dict(label_map=labels))
