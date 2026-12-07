import io

import numpy as np
import pandas as pd

from edgesentinel.data.download import count_csv_rows, stride_for, stride_sample


def test_stride_for_respects_cap():
    assert stride_for(100, 10) == 10
    assert stride_for(101, 10) == 11
    assert stride_for(5, 10) == 1
    assert stride_for(0, 10) == 1
    for total in (1, 99, 1000, 12345):
        assert len(range(0, total, stride_for(total, 50))) <= 50


def test_stride_sample_keeps_order_across_chunks():
    df = pd.DataFrame({"x": np.arange(25, dtype=np.float32)})
    chunks = [df.iloc[i:i + 7] for i in range(0, 25, 7)]  # chunk size not a multiple of stride
    out = stride_sample(chunks, stride=4)
    assert out["row_idx"].tolist() == list(range(0, 25, 4))
    assert out["x"].tolist() == list(range(0, 25, 4))


def test_count_csv_rows_with_and_without_trailing_newline():
    assert count_csv_rows(io.BytesIO(b"a,b\n1,2\n3,4\n")) == 2
    assert count_csv_rows(io.BytesIO(b"a,b\n1,2\n3,4")) == 2
    assert count_csv_rows(io.BytesIO(b"a,b\n")) == 0
