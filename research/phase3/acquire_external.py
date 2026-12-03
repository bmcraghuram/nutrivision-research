"""License/date-first Commons acquisition. No model or prediction access."""
import argparse
from datetime import datetime,timezone
import hashlib
import html
import io
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
from PIL import Image,ImageOps
import numpy as np
from research.phase3.common import ROOT,read,write,sha

QUERIES={
 'apple_pie':['"apple pie"'],'caesar_salad':['"Caesar salad"'],'chicken_curry':['"chicken curry"','"butter chicken"'],
 'french_fries':['"French fries"'],'hamburger':['hamburger','cheeseburger'],'ice_cream':['"ice cream"'],
 'omelette':['omelette','omelet'],'pizza':['pizza'],'spaghetti_bolognese':['"spaghetti bolognese"','"spaghetti alla bolognese"'],'sushi':['sushi'],
 'croissant':['croissant'],'donut':['doughnut','donut'],'greek_salad':['"Greek salad"'],'hot_dog':['"hot dog"'],
 'ramen':['ramen'],'sashimi':['sashimi'],'spaghetti_carbonara':['"spaghetti carbonara"'],'frozen_yogurt':['"frozen yogurt"'],
 'dog':['"domestic dog"'],'cat':['"domestic cat"'],'flower':['flower'],'car':['automobile'],'building':['building'],'bicycle':['bicycle']}
KNOWN=list(QUERIES)[:10];NONFOOD=list(QUERIES)[-6:]
AGENT='NutriVisionResearch/phase3 (https://github.com/bmcraghuram/nutrivision-research)'
LAST_REQUEST=0.


def strip(value):return html.unescape(re.sub('<[^>]*>','',value)).strip()


def fetch(url):
    global LAST_REQUEST
    time.sleep(max(0,1.05-(time.monotonic()-LAST_REQUEST)));LAST_REQUEST=time.monotonic()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':AGENT}),timeout=45) as response:return response.read()
        except Exception:
            if attempt==3:raise
            time.sleep(2*(attempt+1))


def fingerprints(raw):
    with Image.open(io.BytesIO(raw)) as source:
        if source.format not in ('JPEG','PNG','WEBP'):raise ValueError('Not a supported natural-photo format')
        image=ImageOps.exif_transpose(source).convert('RGB');width,height=image.size
        pixels=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
        gray=np.asarray(image.convert('L').resize((9,8),Image.Resampling.LANCZOS));value=sum(int(v)<<i for i,v in enumerate((gray[:,1:]>gray[:,:-1]).ravel()))
        return dict(sha256=hashlib.sha256(raw).hexdigest(),pixel_sha256=pixels,dhash=str(value),width=width,height=height)


class DuplicateIndex:
    def __init__(self,rows):
        self.hashes=set();self.pixels=set();self.buckets={}
        for row in rows:self.add(row)
    def add(self,row):
        self.hashes.add(row['sha256']);self.pixels.add(row['pixel_sha256']);value=int(row['dhash'])
        for band in range(5):self.buckets.setdefault((band,(value>>(13*band))&8191),set()).add(value)
    def duplicate(self,row):
        value=int(row['dhash']);candidates=set().union(*(self.buckets.get((b,(value>>(13*b))&8191),set()) for b in range(5)))
        return row['sha256'] in self.hashes or row['pixel_sha256'] in self.pixels or any((value^other).bit_count()<=4 for other in candidates)


def metadata_eligibility(page,allowed):
    info=page['imageinfo'][0];m=info.get('extmetadata',{});value=lambda key:strip(m.get(key,{}).get('value',''))
    license=value('LicenseShortName');credit=value('Credit');date=value('DateTimeOriginal');artist=value('Artist')
    if license not in allowed:raise ValueError('license_not_whitelisted')
    if 'own work' not in credit.lower():raise ValueError('not_declared_own_work')
    if re.search(r'\b(ai.generated|artificial intelligence|stable diffusion|midjourney|dall.e)\b',value('ImageDescription')+' '+page['title'],re.I):raise ValueError('possible_synthetic')
    year=re.search(r'\b(20[0-9]{2})[-:]([01][0-9])[-:]([0-3][0-9])',date)
    if not year or not 2024<=int(year[1])<=2026:raise ValueError('capture_date_not_post2023')
    captured='-'.join(year.groups())
    if datetime.strptime(captured,'%Y-%m-%d').date()>datetime.now(timezone.utc).date():raise ValueError('future_capture_date')
    camera={item['name']:str(item.get('value','')) for item in info.get('metadata',[]) if item.get('name') in ('DateTimeOriginal','DateTimeDigitized','Make','Model','DateTime')}
    camera_date=camera.get('DateTimeOriginal','');camera_year=re.search('(20[0-9]{2})',camera_date)
    if camera_year and int(camera_year[1])!=int(year[1]):raise ValueError('capture_dates_conflict')
    if info.get('mime') not in ('image/jpeg','image/png','image/webp'):raise ValueError('unsupported_media')
    if not artist:raise ValueError('missing_author')
    return dict(license=license,license_url=value('LicenseUrl'),artist=artist,credit=credit,capture_date=captured,camera_metadata=camera,
                capture_evidence='matching_camera_and_page_year' if camera_year else 'page_declared_capture_date',description=value('ImageDescription'),
                page_url=info['descriptionurl'],original_url=info['url'],declared_original_sha1=info.get('sha1'),upload_timestamp=info.get('timestamp'),
                download_url=info.get('thumburl',info['url']),page_id=page['pageid'],title=page['title'])


def acquire(broad=False):
    queries_by_category={key:list(values) for key,values in QUERIES.items()}
    if broad:queries_by_category.update(dog=['dog'],cat=['cat'])
    configuration=dict(queries=queries_by_category,known=KNOWN,nonfood=NONFOOD,minimum_capture_year=2024,maximum_capture_year=2026,
                       candidate_known_per_class=12,candidate_other_per_class=6,maximum_author_session_per_class=2,
                       page_limit_per_query=4,results_per_page=50,sort='create_timestamp_desc',duplicate_hamming=4,
                       licensing=read(ROOT/'protocol.json')['external']['licenses'],maximum_image_bytes=8*1024*1024,thumbnail_width=1024,
                       labels_not_reviewed=True,model_predictions_never_used=True,search_date_operator=not broad,
                       acquisition_round='broad_retrieval_v2' if broad else 'initial_v1')
    folder=ROOT/('external_acquisition_v2' if broad else 'external_acquisition');folder.mkdir(parents=True,exist_ok=True);cache=folder/'api_cache';cache.mkdir(exist_ok=True)
    if (folder/'configuration.json').exists() and read(folder/'configuration.json')!=configuration:raise ValueError('Acquisition plan changed')
    write(folder/'configuration.json',configuration)
    audit=read('runs/cpu_pilot_v1/dataset_validation.json');index=DuplicateIndex(audit['images_manifest']);candidates=[];exclusions=[];seen=set();sessions={}
    destination=Path('data/phase3_external');destination.mkdir(parents=True,exist_ok=True)
    for category,queries in queries_by_category.items():
        target=12 if category in KNOWN else 6;count=0
        for query in queries:
            for offset in range(0,200,50):
                params=dict(action='query',format='json',generator='search',gsrsearch=query+' filetype:bitmap'+('' if broad else ' after:2024-01-01'),gsrnamespace=6,gsrlimit=50,gsroffset=offset,gsrsort='create_timestamp_desc',
                            prop='imageinfo',iiprop='url|extmetadata|metadata|sha1|timestamp|mime|size',iiurlwidth=1024)
                key=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest();snapshot=cache/(key+'.json')
                if snapshot.exists():response=read(snapshot)
                else:
                    try:response=json.loads(fetch('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(params)));write(snapshot,response)
                    except Exception as error:exclusions.append(dict(category=category,reason='api_error',detail=str(error)));continue
                if 'error' in response:raise ValueError(response['error'])
                pages=sorted(response.get('query',{}).get('pages',{}).values(),key=lambda p:p.get('index',0))
                for page in pages:
                    if count>=target:break
                    if page['pageid'] in seen:continue
                    try:
                        m=metadata_eligibility(page,configuration['licensing']);session=m['artist']+'|'+m['capture_date'];session_key=(category,session)
                        if sessions.get(session_key,0)>=2:raise ValueError('author_session_cap')
                        path=destination/(str(page['pageid'])+'.jpg')
                        if not path.exists():
                            raw=fetch(m['download_url'])
                            if len(raw)>configuration['maximum_image_bytes']:raise ValueError('image_too_large')
                            temporary=path.with_suffix('.part');temporary.write_bytes(raw);temporary.replace(path)
                        raw=path.read_bytes();fp=fingerprints(raw)
                        if min(fp['width'],fp['height'])<256:raise ValueError('Small image')
                        if index.duplicate(fp):raise ValueError('Food101_or_external_exact_pixel_dhash_duplicate')
                        row=dict(sample_id='commons:'+str(page['pageid']),path=path.as_posix(),source_class=category,label=KNOWN.index(category) if category in KNOWN else -1,
                                 kind='known' if category in KNOWN else 'nonfood' if category in NONFOOD else 'unfamiliar',group=hashlib.sha256(session.encode()).hexdigest()[:16],
                                 fingerprints=fp,sha256=fp['sha256'],provenance=m,review_status='pending_blinded_visual_review')
                        candidates.append(row);index.add(fp);seen.add(page['pageid']);sessions[session_key]=sessions.get(session_key,0)+1;count+=1
                    except Exception as error:exclusions.append(dict(category=category,page_id=page['pageid'],title=page['title'],reason=str(error)))
                write(folder/'candidates.json',candidates);write(folder/'exclusions.json',exclusions)
                if count>=target or not pages:break
            if count>=target:break
        print('External candidates',category,count,'/',target,flush=True)
    write(folder/'acquisition_summary.json',dict(status='candidates_acquired_pending_review',counts={c:sum(r['source_class']==c for r in candidates) for c in QUERIES},
                                              n=len(candidates),exclusions=len(exclusions),created_utc=datetime.now(timezone.utc).isoformat(),configuration_sha256=sha(folder/'configuration.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--broad-search',action='store_true');acquire(parser.parse_args().broad_search)
