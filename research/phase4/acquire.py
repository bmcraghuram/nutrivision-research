"""Bounded independent-source retrieval; no model access and no performance filtering."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
from research.phase3.acquire_external import fetch,metadata_eligibility,fingerprints,DuplicateIndex,KNOWN,NONFOOD
from research.phase4.common import ROOT,read,write,seal

QUERIES={
 'apple_pie':['"apple pie"'],'caesar_salad':['"caesar salad"'],'chicken_curry':['"chicken curry"','"butter chicken"'],'french_fries':['"french fries"'],
 'hamburger':['"hamburger"','"cheeseburger"'],'ice_cream':['"ice cream"'],'omelette':['"omelette"','"omelet"'],'pizza':['"pizza"'],'spaghetti_bolognese':['"spaghetti bolognese"'],'sushi':['"sushi"'],
 'croissant':['"croissant"'],'donut':['"doughnut"','"donut"'],'greek_salad':['"greek salad"'],'hot_dog':['"hot dog"'],'ramen':['"ramen"'],'sashimi':['"sashimi"'],'spaghetti_carbonara':['"spaghetti carbonara"'],'frozen_yogurt':['"frozen yogurt"'],
 'dosa':['"dosa"'],'idli':['"idli"'],'biryani':['"biryani"'],'samosa':['"samosa"'],'pad_thai':['"pad thai"'],'bibimbap':['"bibimbap"'],
 'dog':['"dog"'],'cat':['"cat"'],'flower':['"flower"'],'car':['"automobile"','"car"'],'building':['"building"'],'bicycle':['"bicycle"']}


def run():
    plan=read(ROOT/'protocol.json')['acquisition'];folder=ROOT/'acquisition';folder.mkdir(exist_ok=True);cache=folder/'api';cache.mkdir(exist_ok=True)
    configuration=dict(**plan,queries=QUERIES,search='intitle:<exact phrase> filetype:bitmap',sort='create_timestamp_desc',max_author_category_session=2,download_width=1024)
    seal(folder/'configuration.json',configuration)
    audit=read('runs/cpu_pilot_v1/dataset_validation.json');reference=list(audit['images_manifest']);prior=[]
    for old in ('external_acquisition','external_acquisition_v2'):
        prior+=read(Path('runs/phase3_v1')/old/'candidates.json')
    reference.extend(r['fingerprints'] for r in prior);index=DuplicateIndex(reference);seen={r['provenance']['page_id'] for r in prior};rows=[];excluded=[];sessions={}
    destination=Path('data/phase4_external');destination.mkdir(exist_ok=True)
    for category,queries in QUERIES.items():
        target=plan['known_target'] if category in KNOWN else plan['other_target'];count=0
        for query in queries:
            for offset in range(0,plan['max_pages']*50,50):
                params=dict(action='query',format='json',generator='search',gsrsearch='intitle:'+query+' filetype:bitmap',gsrnamespace=6,gsrlimit=50,gsroffset=offset,gsrsort='create_timestamp_desc',prop='imageinfo',iiprop='url|extmetadata|metadata|sha1|timestamp|mime|size',iiurlwidth=1024)
                key=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest();path=cache/(key+'.json')
                if path.exists():response=read(path)
                else:
                    try:response=json.loads(fetch('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(params)));write(path,response)
                    except Exception as error:excluded.append(dict(category=category,reason='api_error',detail=str(error)));continue
                if 'error' in response:raise ValueError(response['error'])
                pages=sorted(response.get('query',{}).get('pages',{}).values(),key=lambda p:p.get('index',0))
                for page in pages:
                    if count>=target:break
                    if page['pageid'] in seen:continue
                    try:
                        m=metadata_eligibility(page,plan['licenses']);session=m['artist']+'|'+m['capture_date'];session_key=(category,session)
                        if sessions.get(session_key,0)>=2:raise ValueError('author_category_session_cap')
                        local=destination/(str(page['pageid'])+'.jpg')
                        if not local.exists():
                            raw=fetch(m['download_url'])
                            if len(raw)>8*1024*1024:raise ValueError('file_too_large')
                            local.write_bytes(raw)
                        raw=local.read_bytes();fp=fingerprints(raw)
                        if min(fp['width'],fp['height'])<plan['minimum_dimension']:raise ValueError('Small image')
                        if index.duplicate(fp):raise ValueError('duplicate_prior_or_current')
                        group=hashlib.sha256((session+'|phase4_salt').encode()).hexdigest();role='development' if int(group[:8],16)%4==0 else 'confirmation'
                        rows.append(dict(sample_id='commons:'+str(page['pageid']),path=local.as_posix(),source_class=category,kind='known' if category in KNOWN else 'nonfood' if category in NONFOOD else 'unfamiliar',label=KNOWN.index(category) if category in KNOWN else -1,
                            sha256=fp['sha256'],fingerprints=fp,group=group[:16],role=role,provenance=m,annotation_status='pending_blinded_review'))
                        index.add(fp);seen.add(page['pageid']);sessions[session_key]=sessions.get(session_key,0)+1;count+=1
                    except Exception as error:excluded.append(dict(category=category,page_id=page['pageid'],title=page['title'],reason=str(error)))
                write(folder/'candidates.json',rows);write(folder/'exclusions.json',excluded)
                if count>=target or not pages:break
            if count>=target:break
        print('Phase4 acquire',category,count,'/',target,flush=True)
    write(folder/'summary.json',dict(n=len(rows),counts={c:sum(r['source_class']==c for r in rows) for c in QUERIES},exclusions=len(excluded),created_utc=datetime.now(timezone.utc).isoformat(),model_outputs_accessed=False))


if __name__=='__main__':run()
