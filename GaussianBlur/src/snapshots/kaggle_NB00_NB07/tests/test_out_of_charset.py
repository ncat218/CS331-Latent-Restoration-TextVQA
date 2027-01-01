"""Hồi quy cho lỗi Gate_1b trên Kaggle: nhãn '£23m.' bị encode bỏ '£' -> nhãn huấn luyện lệch với ảnh."""
from src.charset import decode, encode, is_encodable, normalize


def test_is_encodable_rejects_lossy_labels():
    assert not is_encodable("£23m.")
    assert not is_encodable("中文")
    assert not is_encodable(".")          # illegible
    assert is_encodable("DUCATI")
    assert is_encodable("Arcade!")
    assert is_encodable("café")           # é -> e là normalize hợp lệ, không bỏ ký tự


def test_encodable_labels_round_trip():
    for t in ["DUCATI", "Pages|", "by:", "CO2", "café"]:
        assert is_encodable(t)
        assert decode(encode(t)) == normalize(t)
