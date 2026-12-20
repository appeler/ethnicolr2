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


def test_scoring_leaves_torch_backend_flags_alone():
    # The flag is process-wide; toggling it raced with other threads.
    torch.manual_seed(0)
    model = LSTM(input_size=40, hidden_size=16, output_size=4).eval()
    seen = []
    model.lstm.register_forward_pre_hook(
        lambda *_: seen.append(torch.backends.mkldnn.enabled)
    )
    before = torch.backends.mkldnn.enabled
    with torch.no_grad():
        model(torch.randint(1, 40, (1, 10)))
    assert seen
    assert all(flag == before for flag in seen)
    assert torch.backends.mkldnn.enabled == before
