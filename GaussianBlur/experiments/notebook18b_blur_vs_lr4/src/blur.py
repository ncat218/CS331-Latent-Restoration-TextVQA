"""Blur_Operator xác định (deterministic Gaussian blur) cho TextVQA blurred."""
from PIL import Image, ImageFilter


def blur_image(img: Image.Image, radius: float = 2.0) -> Image.Image:
    """Áp GaussianBlur lên TOÀN ảnh; kích thước ảnh được giữ nguyên.

    Apply PIL GaussianBlur to the whole image. Deterministic (no randomness),
    output size == input size. Ảnh được đổi sang RGB trước khi blur.
    """
    if radius < 0:
        raise ValueError(f"radius phải >= 0, nhận {radius}")
    out = img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))
    assert out.size == img.size
    return out
