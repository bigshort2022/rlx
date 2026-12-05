"""Bind benchmark metadata to the owned launcher's loaded-model receipt."""
import hashlib
from pathlib import Path
from urllib.parse import urlsplit

from rlx.inference.data import _read
from rlx.inference.transport import strict_json


def bind_serving_receipt(path, endpoint, model):
    raw = _read(path, maximum=65536)
    receipt = strict_json(raw.decode('utf-8'))
    if not isinstance(receipt, dict):
        raise ValueError('Serving receipt must be an object')
    args = receipt.get('server_args')
    key = receipt.get('model_key')
    address = urlsplit(endpoint)
    if (not isinstance(args, dict) or not isinstance(key, list) or not key
            or receipt.get('model') != model or key[0] != model or args.get('model') != model
            or address.scheme != 'http' or address.hostname != args.get('host')
            or (address.port or 80) != args.get('port')
            or type(receipt.get('pid')) is not int or receipt['pid'] <= 0):
        raise ValueError('Serving receipt does not match the requested endpoint/model')
    for field in ('repo', 'revision', 'launcher_sha256', 'config_sha256'):
        if not isinstance(receipt.get(field), str) or not receipt[field]:
            raise ValueError('Serving receipt lacks loaded-snapshot provenance')
    return {'path': str(Path(path).resolve()),
            'sha256': 'sha256:' + hashlib.sha256(raw).hexdigest(), 'receipt': receipt,
            'qualification': 'Owned launcher receipt; response labels alone do not attest weights'}
