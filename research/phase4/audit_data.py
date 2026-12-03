"""Read-only all-image integrity audit plus independent provenance/chronology checks."""
from datetime import datetime,timezone
import ast
import hashlib
from pathlib import Path
import re
import subprocess
import time
from research.phase4.common import ROOT,PUBLIC,read,write,sha,frozen_identity


def run():
    started=time.monotonic();old=read('runs/cpu_pilot_v1/dataset_validation.json');records=old['images_manifest'];checked=0
    for r in records:
        path=Path('data/food-101/images')/(r['id']+'.jpg')
        if sha(path)!=r['sha256']:raise ValueError('Official image fingerprint differs: '+r['id'])
        checked+=1
        if checked%20000==0:print('Official image byte audit',checked,'/',len(records),flush=True)
    from research.phase3.acquire_external import fingerprints,DuplicateIndex,metadata_eligibility
    # Deterministic independent fingerprint spot recomputation supplements every-file hashes.
    spot=[]
    for cls in sorted({r['id'].split('/')[0] for r in records}):spot.extend([r for r in records if r['id'].split('/')[0]==cls][:5])
    for r in spot:
        actual=fingerprints((Path('data/food-101/images')/(r['id']+'.jpg')).read_bytes())
        if any(actual[key]!=r[key] for key in ('sha256','pixel_sha256','dhash')):raise ValueError('Independent image fingerprint disagreement')
    prior=[]
    for name in ('external_acquisition','external_acquisition_v2'):prior+=read(Path('runs/phase3_v1')/name/'candidates.json')
    index=DuplicateIndex(records+[r['fingerprints'] for r in prior]);rows=read(ROOT/'external_development.json')+read(ROOT/'external_confirmation.json');classes=frozen_identity()['classes'];api={}
    for file in (ROOT/'acquisition/api').glob('*.json'):
        api.update({p['pageid']:p for p in read(file).get('query',{}).get('pages',{}).values()})
    for row in rows:
        fp=fingerprints(Path(row['path']).read_bytes())
        if any(fp[k]!=row['fingerprints'][k] for k in fp):raise ValueError('External fingerprint changed')
        if index.duplicate(fp):raise ValueError('External byte/RGB/dHash conflict with official/prior/current data')
        index.add(fp);metadata_eligibility(api[row['provenance']['page_id']],read(ROOT/'protocol.json')['acquisition']['licenses'])
        if row['label']>=0 and classes[row['label']]!=row['source_class']:raise ValueError('Known class mapping changed')
    write(PUBLIC/'included_external_api_metadata.json',[api[r['provenance']['page_id']] for r in rows])
    selection=read(ROOT/'frozen_selection.json');first=min(p.stat().st_mtime for p in (ROOT/'inference/new_external_confirmation').glob('*.npz'));selected_time=datetime.fromisoformat(selection['created_utc']).timestamp()
    if selected_time>=first:raise ValueError('Selection did not precede saved confirmation outputs')
    dev={r['group'] for r in rows if r['role']=='development'};confirm={r['group'] for r in rows if r['role']=='confirmation'}
    if dev&confirm:raise ValueError('Capture-session leakage')
    write(PUBLIC/'data_audit.json',dict(status='passed',official_images_sha256_verified=checked,independent_rgb_dhash_spot_checks=len(spot),external_photos_all_fingerprints_verified=len(rows),
        prior_external_candidate_references=len(prior),external_metadata_all_revalidated=True,capture_session_overlap=0,seconds=time.monotonic()-started,
        chronology=dict(selection_created_utc=selection['created_utc'],first_saved_confirmation_output_utc=datetime.fromtimestamp(first,timezone.utc).isoformat(),
            scope='Retrospective filesystem chronology check against a selection record actually written before inference. Not a retroactively fabricated start record or independently attested registration.'),
        identity=frozen_identity(),limitations='dHash<=4 is not exhaustive semantic deduplication; same photographer or object can recur across dates. Camera/page dates and own-work metadata are not cryptographic proof.'))
    # Inventory all tracked/new executable source; never print potential credential values.
    candidates=subprocess.check_output(['git','ls-files','-co','--exclude-standard'],text=True).splitlines();inventory=[];suspects=[];paths=[]
    extensions={'.py','.js','.html','.css','.toml','.yml','.yaml','.ipynb'}
    for name in sorted(set(candidates)):
        path=Path(name)
        if path.suffix not in extensions or 'research/results/' in name:continue
        raw=path.read_bytes();text=raw.decode('utf-8-sig');parsed=True
        if path.suffix=='.py':
            try:ast.parse(text)
            except SyntaxError:parsed=False
        inventory.append(dict(path=name,sha256=sha(path),lines=len(text.splitlines()),python_syntax_valid=parsed))
        if re.search(r'(ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{30,})',text):suspects.append(name)
        if re.search(r'[A-Z]:[/\\]+Users[/\\]+',text):paths.append(name)
    write(PUBLIC/'source_audit.json',dict(files=inventory,credential_pattern_file_matches=suspects,machine_specific_path_files=paths,
        scope='Static inventory/syntax/pattern scan plus separate executable checks, not a proof of absence of secrets or an exhaustive security audit. Historical notebook/source provenance remains preserved.'))
    if suspects or any(not r['python_syntax_valid'] for r in inventory):raise ValueError('Source audit requires investigation')
    print('Full dataset/provenance/source audit passed',flush=True)


if __name__=='__main__':run()
