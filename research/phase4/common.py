from pathlib import Path
from research.phase3.common import read,write,sha,frozen_identity,CANDIDATE
ROOT=Path('runs/phase4_v1')
PUBLIC=Path('research/results/phase4_v1')
HANDOFF=Path('technical_handoff')


def seal(path,data):
    path=Path(path)
    if path.exists():
        if read(path)!=data:raise ValueError('Refusing to change sealed configuration: '+str(path))
    else:write(path,data)


def arrays(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as source:return {k:source[k] for k in source.files}
