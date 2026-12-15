"""Uji `pipeline/gdc.py` (opsional, artefak sudah ada -- lihat modul).
HTTP di-mock SELURUHNYA -- tidak ada uji ini yang benar-benar memanggil
`api.gdc.cancer.gov` (uji harus deterministik dan tidak bergantung jaringan)."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from pipeline.gdc import GDC_FIELDS, build_query, fetch_gdc_file_metadata, update_gdc_metadata_cache


def test_build_query_structure_matches_documented_request():
    file_ids = ["a", "b", "c"]
    query = build_query(file_ids)
    assert query["filters"] == {"op": "in", "content": {"field": "file_id", "value": file_ids}}
    assert query["fields"] == GDC_FIELDS
    assert query["format"] == "TSV"
    assert query["size"] == 3


def test_build_query_fields_is_comma_joined_string_not_list():
    """Jebakan yang sudah ditemukan fase riset: `fields` GDC harus STRING
    dipisah koma, bukan senarai Python -- regresi eksplisit."""
    query = build_query(["x"])
    assert isinstance(query["fields"], str)
    assert "," in query["fields"]
    assert "cases.samples.preservation_method" in query["fields"]


def test_build_query_size_at_least_one_for_empty_list():
    query = build_query([])
    assert query["size"] == 1


def test_fetch_gdc_file_metadata_parses_tsv_response():
    fake_tsv = "file_id\tanalysis.workflow_type\na\tSTAR - Counts\nb\tSTAR - Counts\n"
    mock_response = MagicMock()
    mock_response.text = fake_tsv
    mock_response.raise_for_status = MagicMock()

    with patch("pipeline.gdc.requests.post", return_value=mock_response) as mock_post:
        df = fetch_gdc_file_metadata(["a", "b"])

    assert list(df.columns) == ["file_id", "analysis.workflow_type"]
    assert len(df) == 2
    mock_post.assert_called_once()
    _args, kwargs = mock_post.call_args
    assert kwargs["json"]["filters"]["content"]["value"] == ["a", "b"]


def test_fetch_gdc_file_metadata_raises_on_http_error():
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = Exception("HTTP 500")
    with patch("pipeline.gdc.requests.post", return_value=mock_response):
        with pytest.raises(Exception, match="HTTP 500"):
            fetch_gdc_file_metadata(["a"])


def test_update_gdc_metadata_cache_writes_query_and_tsv(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame({"file_id": ["a", "b"]}).to_csv(manifest_path, index=False)

    fake_tsv = "file_id\tanalysis.workflow_type\na\tSTAR - Counts\nb\tSTAR - Counts\n"
    mock_response = MagicMock()
    mock_response.text = fake_tsv
    mock_response.raise_for_status = MagicMock()

    with patch("pipeline.gdc.requests.post", return_value=mock_response):
        out_path = update_gdc_metadata_cache(manifest_path=manifest_path, out_dir=tmp_path)

    assert out_path == tmp_path / "gdc_file_metadata.tsv"
    assert out_path.exists()
    written = pd.read_csv(out_path, sep="\t")
    assert len(written) == 2

    query_path = tmp_path / "gdc_file_metadata_query.json"
    assert query_path.exists()
    query = json.loads(query_path.read_text(encoding="utf-8"))
    assert query["filters"]["content"]["value"] == ["a", "b"]
