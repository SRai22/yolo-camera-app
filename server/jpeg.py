"""Cheap JPEG header parsing so oversized images are rejected BEFORE they are decoded."""


def size(data):
    """(width, height) from the first SOF marker, or None if `data` is not a parsable JPEG."""
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    i = 2
    while i + 3 < n:
        if data[i] != 0xFF:
            return None
        while i < n and data[i] == 0xFF:      # skip fill bytes
            i += 1
        if i >= n:
            return None
        m = data[i]; i += 1
        if m in (0x01, 0xD8) or 0xD0 <= m <= 0xD7:
            continue
        if m == 0xD9 or m == 0xDA:            # EOI / start of scan before any SOF
            return None
        if i + 2 > n:
            return None
        seg = (data[i] << 8) | data[i + 1]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            if i + 7 > n:
                return None
            return (data[i + 5] << 8) | data[i + 6], (data[i + 3] << 8) | data[i + 4]
        i += seg
    return None
