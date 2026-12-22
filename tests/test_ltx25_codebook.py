import torch
from torch.testing import assert_close

from examples.ltx25_codebook import attend


def test_full_coverage_matches_dense_with_empty_buckets():
    q = torch.tensor([[1.0, 1.0], [-2.0, 0.0]])
    k = torch.tensor([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]])
    centers = torch.cat((torch.eye(2), -torch.eye(2)))
    v = k.flip(1)
    expected = ((q @ k.T) / 2**0.5).softmax(-1) @ v
    assert_close(attend(q, k, v, centers, 4), expected)


def test_whole_bucket_and_counted_tail_with_correction():
    q = torch.tensor([[2.0, 0.0]])
    k = torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    v = torch.tensor([[1.0, 2.0], [2.0, -1.0], [3.0, 4.0], [1.0, 2.0]])
    # A target of one expands both keys of the first bucket.
    # The other two keys enter through one mean with multiplicity two.
    gain, bias = torch.tensor([0.1, 0.2]), torch.tensor([-0.3, 0.4])
    actual = attend(q, k, v, torch.eye(2), 2, (gain, bias), support=1)
    mass = torch.tensor([[2.0, 6.0, 0.0, 0.0]]).div(2**0.5).softmax(-1)
    compressed = torch.tensor([[4.0, 4.0, 0.0, 0.0]]).div(2**0.5).softmax(-1) @ v
    assert_close(actual, mass @ v + compressed * (q * gain + bias))
