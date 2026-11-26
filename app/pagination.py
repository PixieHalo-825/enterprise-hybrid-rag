import base64
import binascii
import json


def encode_cursor(values: list) -> str:
    raw = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(cursor: str) -> list:
    try:
        raw = base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True)
        values = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error) as exc:
        raise ValueError("文档分页位置无效") from exc
    if not isinstance(values, list) or len(values) != 2 or not isinstance(values[1], str):
        raise ValueError("文档分页位置无效")
    return values

