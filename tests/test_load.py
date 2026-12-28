"""
Tests for finding data files.
"""

import pytest

from paradigma.load import get_data_file_paths


@pytest.fixture
def data_dir(tmp_path):
    """Directory with supported files, an uppercase extension and another file."""
    for name in ["a.parquet", "b.PARQUET", "c.csv", "notes.txt"]:
        (tmp_path / name).touch()
    return tmp_path


class TestGetDataFilePaths:
    """Tests for the file patterns of get_data_file_paths."""

    @pytest.mark.parametrize(
        "pattern", ["parquet", ".parquet", "*.parquet", "PARQUET", "*.PARQUET"]
    )
    def test_pattern_notations_find_same_files(self, data_dir, pattern):
        """All notations of an extension select the same files."""
        files = get_data_file_paths(data_dir, pattern)

        assert sorted(f.name for f in files) == ["a.parquet", "b.PARQUET"]

    def test_list_of_patterns(self, data_dir):
        """Notations can be mixed in a list, which is not modified."""
        patterns = ["*.parquet", ".CSV"]

        files = get_data_file_paths(data_dir, patterns)

        assert sorted(f.name for f in files) == ["a.parquet", "b.PARQUET", "c.csv"]
        assert patterns == ["*.parquet", ".CSV"]

    def test_no_pattern_finds_supported_files(self, data_dir):
        """Without a pattern, all supported formats are found."""
        files = get_data_file_paths(data_dir)

        assert sorted(f.name for f in files) == ["a.parquet", "b.PARQUET", "c.csv"]
