"""Bounded licensed camera-barcode retrieval for software validation, not food ML."""
import json
from pathlib import Path
import urllib.parse
from research.phase3.acquire_external import fetch,metadata_eligibility,fingerprints
from research.phase4.common import ROOT,read,write


def run():
    folder=ROOT/'barcode_photos';folder.mkdir(exist_ok=True);destination=Path('data/phase4_barcodes');destination.mkdir(exist_ok=True);rows=[];seen=set()
    for query in ('intitle:"barcode" filetype:bitmap','intitle:"bar code" filetype:bitmap','intitle:"EAN" filetype:bitmap'):
        params=dict(action='query',format='json',generator='search',gsrsearch=query,gsrnamespace=6,gsrlimit=50,gsrsort='create_timestamp_desc',prop='imageinfo',iiprop='url|extmetadata|metadata|sha1|timestamp|mime|size',iiurlwidth=1600)
        response=json.loads(fetch('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(params)))
        write(folder/('api_'+str(len(seen))+'.json'),response)
        for page in response.get('query',{}).get('pages',{}).values():
            if page['pageid'] in seen:continue
            seen.add(page['pageid'])
            try:
                m=metadata_eligibility(page,read(ROOT/'protocol.json')['acquisition']['licenses'])
                if not m['camera_metadata'].get('Make') and not m['camera_metadata'].get('Model'):continue
                path=destination/(str(page['pageid'])+'.jpg');raw=fetch(m['download_url']);fp=fingerprints(raw)
                if min(fp['width'],fp['height'])<256 or len(raw)>8*1024*1024:continue
                path.write_bytes(raw);rows.append(dict(path=path.as_posix(),sample_id='commons:'+str(page['pageid']),sha256=fp['sha256'],provenance=m))
            except Exception:continue
            if len(rows)>=12:break
        if len(rows)>=12:break
    write(folder/'candidates.json',rows);print('Camera-supported licensed barcode candidates',len(rows),flush=True)


if __name__=='__main__':run()
