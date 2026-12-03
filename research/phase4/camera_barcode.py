"""One licensed camera-photo functional check, not a barcode accuracy benchmark."""
import sys
from unittest.mock import patch
from PIL import Image
from nutrivision.barcode import decode_barcodes
from research.phase4.common import ROOT,PUBLIC,read,write,sha


def run():
    candidates=read(ROOT/'barcode_photos/candidates.json')
    row=next(r for r in candidates if r['sample_id']=='commons:199092270')
    # Purposive photo chosen after visual review for its readable package symbols.
    # This record is retrospective, not a prospectively blinded decoder benchmark.
    expected='8885011233881'
    with Image.open(row['path']) as image:
        default=decode_barcodes(image)
        with patch.dict(sys.modules,{'pyzbar.pyzbar':None}):fallback=decode_barcodes(image)
    result=dict(status='passed' if expected in default and expected in fallback else 'failed',
        expected_visible_code=expected,default_codes=default,opencv_fallback_codes=fallback,
        photo=row,candidate_count=len(candidates),image_sha256=sha(row['path']),
        scope='One purposively chosen genuine package photograph with visible text; observed decoder output corroborated visually. Retrospective functional check, not a blinded accuracy study, independent food cohort or camera-device acquisition test. Most title-query candidates were unrelated Oslo buildings.')
    write(ROOT/'application/camera_barcode_validation.json',result)
    write(PUBLIC/'application/camera_barcode_validation.json',result)
    write(PUBLIC/'application/barcode_acquisition_candidates.json',candidates)
    if result['status']!='passed':raise ValueError('Actual camera-photo barcode not decoded')
    print('Actual licensed package photograph decoded by both backends',flush=True)


if __name__=='__main__':run()
