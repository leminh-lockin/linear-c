from lc import whose as W


def test_donor_is_the_page_before_in_the_batch():
    import torch
    for first in (240, 300):
      ids = list(range(first, first + 60))
      for k in range(0, 60, 8): b = ids[k:k + 8]; assert [W.donor(i, ids) for i in b] == torch.tensor(b).roll(1, 0).tolist()


def test_counts(): assert W.counts("abcd", "axcz", "qxqq") == (2, 1)
