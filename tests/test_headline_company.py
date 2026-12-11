import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.build_dataset import (HEADLINE_SCHEMA, clean_headlines, save_samples,
                                build_samples, validate_headlines)


def test_source_company_and_original_date_split_at_all_boundaries(tmp_path):
    directory = tmp_path / "news/raw"
    directory.mkdir(parents=True)
    dates = ["2020-12-31", "2021-01-01", "2021-05-31", "2021-06-01"]
    pd.DataFrame({"date": dates, "ticker": "AAPL", "name": "Apple Inc.",
                  "title": ["Apple releases detailed quarterly guidance"] * 4,
                  "created_at": "2099-01-01"}).to_csv(directory / "AAPL.csv", sep="\t", index=False)
    frame, _ = clean_headlines(tmp_path, "US")
    assert frame.company.tolist() == ["Apple Inc."] * 4
    assert frame.hid.tolist() == [f"US_{i:06d}" for i in range(1, 5)]
    assert frame.split.tolist() == ["train", "val", "val", "test"]
    validate_headlines(frame, "US")
    wrong = frame.copy()
    wrong.loc[0, "split"] = "val"
    with pytest.raises(ValueError, match="original headline date"):
        validate_headlines(wrong, "US")


@pytest.mark.parametrize("name", [None, "", "   "])
def test_company_never_silently_substitutes_ticker(tmp_path, name):
    directory = tmp_path / "news/raw"
    directory.mkdir(parents=True)
    row = {"date": "2020-12-31", "ticker": "AAPL", "title": "Apple releases detailed quarterly guidance"}
    if name is not None:
        row["name"] = name
    pd.DataFrame([row]).to_csv(directory / "AAPL.csv", sep="\t", index=False)
    with pytest.raises(ValueError, match="name|company"):
        clean_headlines(tmp_path, "US")


def test_serialized_sample_hids_and_mask_are_actual_ten_element_lists(tmp_path, price_frame, headline_frame):
    rows, audit, _ = build_samples(headline_frame, price_frame, "US")
    save_samples(tmp_path, "samples.parquet", rows, audit)
    table = pq.read_table(tmp_path / "samples.parquet")
    for name in ("hids", "mask"):
        field = table.schema.field(name)
        assert pa.types.is_fixed_size_list(field.type) and field.type.list_size == 10
        assert all(isinstance(value, list) and len(value) == 10 for value in table[name].to_pylist())
    assert table.schema.field("hids").type.value_type == pa.string()
    assert table.schema.field("mask").type.value_type == pa.int8()


def test_headline_validator_rejects_missing_company_and_cn_code_instead_of_name(headline_frame):
    with pytest.raises(ValueError, match="columns"):
        validate_headlines(headline_frame.drop(columns="company"), "US")
    cn = headline_frame.copy()
    cn["ticker"] = "贵州茅台"
    with pytest.raises(ValueError, match="short name"):
        validate_headlines(cn, "CN")
    cn["company"] = "贵州茅台"
    validate_headlines(cn, "CN")
