"""Fixed charset for recognition labels (CTC / attention).

Index layout: 0 = <blank> (CTC), 1..N = printable characters,
then <eos> and <pad> (attention).
"""
import logging
import string
import unicodedata

logger = logging.getLogger(__name__)

BLANK = "<blank>"
EOS = "<eos>"
PAD = "<pad>"

# Characters (case-sensitive): lowercase, uppercase, digits, common punctuation.
CHARSET: str = (
    string.ascii_lowercase
    + string.ascii_uppercase
    + string.digits
    + " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)

BLANK_ID = 0
_CHAR_OFFSET = 1
EOS_ID = _CHAR_OFFSET + len(CHARSET)
PAD_ID = EOS_ID + 1
NUM_CLASSES = PAD_ID + 1

ILLEGIBLE_LABEL = "."  # TextOCR marks illegible / non-English words as "."

_CHAR2ID = {c: i + _CHAR_OFFSET for i, c in enumerate(CHARSET)}
_ID2CHAR = {i: c for c, i in _CHAR2ID.items()}

# Simple normalization of common look-alike characters.
_NORMALIZE = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
}


def is_illegible(text: str) -> bool:
    """True if the label is the illegible marker "." and must not be supervised."""
    return text.strip() == ILLEGIBLE_LABEL


def normalize(text: str) -> str:
    """Normalize look-alikes, strip accents; unknown characters are kept for encode() to drop."""
    out = []
    for ch in text:
        if ch in _CHAR2ID:
            out.append(ch)
            continue
        ch = _NORMALIZE.get(ch, ch)
        if ch not in _CHAR2ID:
            # e.g. 'é' -> 'e'
            base = unicodedata.normalize("NFKD", ch)
            ch = "".join(c for c in base if not unicodedata.combining(c))
        out.append(ch)
    return "".join(out)


def is_encodable(text: str) -> bool:
    """True nếu MỌI ký tự (sau normalize) nằm trong CHARSET, tức encode() không bỏ ký tự nào.

    Dùng để loại khỏi supervision các từ như '£23m.' — nếu giữ, nhãn huấn luyện sẽ là '23m.' trong khi ảnh có '£'.
    """
    if is_illegible(text):
        return False
    return all(ch in _CHAR2ID for ch in normalize(text))


def encode(text: str) -> list:
    """Encode text to ids. Out-of-charset characters are normalized or dropped (logged).

    Illegible labels (".") return [] so they carry no supervision.
    """
    if is_illegible(text):
        return []
    ids, dropped = [], []
    for ch in normalize(text):
        if ch in _CHAR2ID:
            ids.append(_CHAR2ID[ch])
        else:
            dropped.append(ch)
    if dropped:
        logger.warning("charset: dropped out-of-charset chars %r from %r", "".join(dropped), text)
    return ids


def decode(ids) -> str:
    """Decode ids to text. Stops at <eos>; skips <blank> and <pad>. No CTC collapsing."""
    chars = []
    for i in ids:
        i = int(i)
        if i == EOS_ID:
            break
        if i in _ID2CHAR:
            chars.append(_ID2CHAR[i])
    return "".join(chars)
