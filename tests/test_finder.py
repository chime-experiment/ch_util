"""Tests for loading data intervals without a database connection."""

import numpy as np
import pytest

from ch_util import andata, finder
import data_paths


@pytest.fixture
def interval():
    files = data_paths.paths2_2
    times = andata.CorrReader(files).time
    return finder.CorrDataInterval((files, (times[1], times[6])))


@pytest.mark.parametrize("datasets", ["gain", ["gain"]])
def test_load_gain(interval, datasets):
    selection = {"freq_sel": [1], "prod_sel": [1, 3, 14]}
    data = interval.as_loaded_data(datasets=datasets, **selection)
    expected = andata.CorrData.from_acq_h5(
        data_paths.paths2_2, start=1, stop=6, datasets=["gain"], **selection
    )
    assert "vis" not in data.datasets
    np.testing.assert_array_equal(data.time, expected.time)
    np.testing.assert_array_equal(data.gain, expected.gain)


def test_load_no_datasets(interval):
    data = interval.as_loaded_data(datasets=[])
    assert not data.datasets
    assert data.ntime == 5
