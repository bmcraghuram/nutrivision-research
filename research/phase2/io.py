"""Atomic recovery writes tolerant of short Windows reader/antivirus file locks."""
import json
import os
from pathlib import Path
import time


def read_json(path):
    """Readers can also meet Windows rename/share locks during atomic replacement."""
    for attempt in range(100):
        try:return json.loads(Path(path).read_text(encoding='utf-8'))
        except (PermissionError,FileNotFoundError):
            if attempt==99:raise
            time.sleep(.1)


def replace_with_retry(temporary, destination):
    for attempt in range(100):
        try:
            os.replace(temporary,destination)
            return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.1)


def atomic_json(path,payload):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    replace_with_retry(temporary,path)


def atomic_save(payload,path):
    import torch
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,temporary);replace_with_retry(temporary,path)
