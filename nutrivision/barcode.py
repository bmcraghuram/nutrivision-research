"""Optional optical barcode decoding; product selection stays explicit."""
def decode_barcodes(image):
    try:
        from pyzbar.pyzbar import decode
    except (ImportError, OSError) as exc:
        raise RuntimeError('Install the barcode extra and the ZBar runtime, or enter the product code manually.') from exc
    codes = []
    for item in decode(image):
        value = item.data.decode('ascii', errors='ignore')
        if value.isdigit() and 8 <= len(value) <= 14 and value not in codes:
            codes.append(value)
    return codes
