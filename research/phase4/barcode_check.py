"""Targeted execution of the corrected OpenCV fallback, retaining the first failure."""
from pathlib import Path
import sys
from unittest.mock import patch
from PIL import Image
from research.phase4.common import ROOT,write


def run():
    from nutrivision.barcode import decode_barcodes
    with Image.open(ROOT/'application/barcode_fixture.png') as image,patch.dict(sys.modules,{'pyzbar.pyzbar':None}):codes=decode_barcodes(image)
    if codes!=['3017620422003']:raise ValueError('Actual fallback decoder failed')
    write(ROOT/'application/barcode_cv_validation.json',dict(status='passed',codes=codes,change='Typed barcode decoder with a bounded image pyramid',
        scope='Actual OpenCV decoding of a generated standards-compliant EAN-13 software fixture; not a camera-package benchmark. The initial failure remains in service_validation.json.'))
    print('Actual corrected OpenCV fallback passed',flush=True)


if __name__=='__main__':run()
