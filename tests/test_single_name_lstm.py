"""A batch of one must score; torch 2.16's oneDNN LSTM failed on it on macOS."""

import torch

from ethnicolr2.models import LSTM


def test_batch_of_one_matches_its_row_in_a_batch():
    torch.manual_seed(0)
    model = LSTM(input_size=40, hidden_size=16, output_size=4).eval()
    names = torch.randint(1, 40, (3, 10))
    with torch.no_grad():
        one = model(names[:1])
        batch = model(names)
    torch.testing.assert_close(one, batch[:1])
