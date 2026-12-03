"""Optional optical barcode decoding; product selection stays explicit."""
def decode_barcodes(image):
    try:
        from pyzbar.pyzbar import decode
    except (ImportError, OSError) as exc:
        # The optional OpenCV wheel carries its decoder on systems without ZBar.
        try:
            import cv2
            import numpy as np
            pixels=np.asarray(image.convert('RGB'))[:,:,::-1].copy()
            if min(pixels.shape[:2])<32:return []
            if max(pixels.shape[:2])>1600:
                scale=1600/max(pixels.shape[:2]);pixels=cv2.resize(pixels,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            detector=cv2.barcode_BarcodeDetector()
            detector.setDetectorScales([.01,.03,.06,.08,.12,.2,.3,.4])
            # Detection is resolution sensitive, including for perfectly sharp symbols.
            for scale in (1.,.5,1.5):
                view=pixels if scale==1. else cv2.resize(pixels,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
                _,values,_,_=detector.detectAndDecodeWithType(view)
                codes=list(dict.fromkeys(value for value in values if value.isascii() and value.isdigit() and len(value) in (8,12,13,14)))
                if codes:return codes
            return []
        except (ImportError,AttributeError) as fallback:
            raise RuntimeError('Install the barcode extra and ZBar or the OpenCV barcode runtime, or enter the product code manually.') from fallback
    codes = []
    for item in decode(image):
        value = item.data.decode('ascii', errors='ignore')
        if value.isdigit() and len(value) in (8,12,13,14) and value not in codes:
            codes.append(value)
    return codes
