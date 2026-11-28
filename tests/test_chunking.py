import pytest
from src.ingest import chunk_text


def test_chunks_overlap_by_the_requested_amount():
    chunks = chunk_text("a" * 2500, size=1000, overlap=200)
    assert len(chunks) == 4  # starts at 0, 800, 1600, 2400
    assert len(chunks[0]) == 1000
    assert chunks[0][-200:] == chunks[1][:200]


def test_short_text_gives_a_single_chunk():
    assert chunk_text("short text", size=1000, overlap=200) == ["short text"]


@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_blank_text_gives_no_chunks(text):
    assert chunk_text(text, size=100, overlap=10) == []


@pytest.mark.parametrize("size", [0, -5])
def test_non_positive_size_is_rejected(size):
    with pytest.raises(ValueError, match="greater than zero"):
        chunk_text("text", size=size, overlap=0)


@pytest.mark.parametrize("overlap", [-1, 100, 150])
def test_invalid_overlap_is_rejected(overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("text", size=100, overlap=overlap)
