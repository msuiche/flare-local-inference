# SPDX-License-Identifier: Apache-2.0

"""Export covers the declared scratch bytes shared by serial graph variants."""

import torch

from ignition.preparation.disposable import storage_ranges
from ignition.preparation.scratch import scratch_views


def test_disposable_ranges_keep_the_longest_declared_scratch_prefix():
    backing = torch.empty(1024, dtype=torch.float32, device="cpu")
    (large,) = scratch_views(backing, ((8, 64),))
    (small,) = scratch_views(backing, ((2, 64),))

    expected = ((backing.data_ptr(), large.nbytes),)
    assert storage_ranges((large, small)) == expected
    assert storage_ranges((small, large)) == expected
