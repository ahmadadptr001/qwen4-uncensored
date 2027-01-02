"""Only accept bounded inline PNG and JPEG data for llama.cpp. No URL fetches."""

import base64
import binascii
import re
import struct

from chat import ApiError

MAX_IMAGE = 2 * 1024 * 1024
MAX_IMAGES = 6


def dimensions(raw, kind):
    if kind == "png":
        if not raw.startswith(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        ) or not raw.endswith(b"IEND\xaeB\x60\x82"):
            raise ValueError
        return struct.unpack_from(">II", raw, 16)
    if not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
        raise ValueError
    pos = 2
    while pos + 9 < len(raw) and raw[pos] == 255:
        pos += 1
        if raw[pos] == 255:
            continue
        tag = raw[pos]
        length = struct.unpack_from(">H", raw, pos + 1)[0]
        if length < 2 or pos + length >= len(raw):
            raise ValueError
        if tag in (192, 193, 194) and length >= 8:
            height, width = struct.unpack_from(">HH", raw, pos + 4)
            return width, height
        if tag == 218:
            break
        pos += 1 + length
    raise ValueError


def image_part(part):
    source = part.get("image_url")
    url = source.get("url") if isinstance(source, dict) else None
    if not isinstance(url, str) or not re.match(r"^data:image/(jpeg|png);base64,", url):
        raise ApiError(
            400, "Gunakan data URL JPEG atau PNG. Alamat eksternal tidak diizinkan."
        )
    if len(url) > MAX_IMAGE * 4 // 3 + 64:
        raise ApiError(413, "Gambar melebihi 2 MiB.")
    prefix, encoded = url.split(",", 1)
    try:
        raw = base64.b64decode(encoded, validate=True)
        width, height = dimensions(raw, "png" if "png" in prefix else "jpeg")
    except (ValueError, binascii.Error, struct.error) as exc:
        raise ApiError(400, "Berkas gambar tidak valid.") from exc
    if not (
        1 <= width <= 4096
        and 1 <= height <= 4096
        and width * height <= 8_388_608
        and len(raw) <= MAX_IMAGE
    ):
        raise ApiError(413, "Ukuran atau resolusi gambar terlalu besar.")
    return {"type": "image_url", "image_url": {"url": url}}
