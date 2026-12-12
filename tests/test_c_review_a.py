"""A-13 regression checks for the reviewed C integration."""
import pandas as pd
import pytest

from data.c_dataset import validate_samples
from scripts.smoke_c import fixture_frames


@pytest.mark.parametrize("date", ["2017-12-29", "2022-01-03"])
def test_target_outside_experimental_period_is_rejected(date):
    headlines, samples = fixture_frames(count=2)
    sample = samples.iloc[:1].copy()
    sample.loc[sample.index[0], "T"] = date
    sample.loc[sample.index[0], "split"] = "train" if date < "2018" else "test"
    with pytest.raises(ValueError, match="outside course data range"):
        validate_samples(sample, headlines)
