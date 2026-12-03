"""Freeze a development candidate using selection fields only, never audit/test metrics."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from research.phase2.common import ROOT, ARCHITECTURES
from research.phase2.rejection import METHODS
from research.phase2.io import atomic_json
from research.fresh_benchmark.benchmark import sha


def select():
    protocol=json.loads((ROOT/'protocol.json').read_text());reports=[]
    for architecture in ARCHITECTURES:
        values=json.loads((ROOT/architecture/'heads_summary.json').read_text())
        if len(values)!=3 or {r['seed'] for r in values}!={42,43,44}:raise ValueError('Incomplete head seeds')
        reports.extend(values)
    quality={a:float(np.mean([r['results']['confidence']['select']['macro_f1'] for r in reports if r['architecture']==a])) for a in ARCHITECTURES}
    ranking=sorted(ARCHITECTURES,key=lambda a:(-quality[a],a));architecture=ranking[0]
    chosen=[r for r in reports if r['architecture']==architecture];candidates=[]
    for method in METHODS:
        rows=[r['results'][method]['select'] for r in chosen]
        mean=lambda k:float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows) else None
        row=dict(method=method,known_coverage=mean('known_coverage'),accepted_known_error=mean('accepted_known_error'),unknown_acceptance=mean('unknown_acceptance'))
        row['eligible']=row['known_coverage']>=.75 and row['accepted_known_error'] is not None and row['accepted_known_error']<=.10
        candidates.append(row)
    feasible=sorted((r for r in candidates if r['eligible']),key=lambda r:(r['unknown_acceptance'],r['accepted_known_error'],r['method']))
    selected=feasible[0] if feasible else None
    individual=min(chosen,key=lambda r:(-r['results']['confidence']['select']['macro_f1'],r['seed']))
    result=dict(status='development_candidate' if selected else 'no_feasible_policy',architecture=architecture,seed=individual['seed'],
                architecture_ranking=ranking,mean_selection_macro_f1=quality,policy_candidates=candidates,
                method=selected['method'] if selected else None,threshold=individual['thresholds'][selected['method']] if selected else None,
                temperature=individual['temperature'],source_head_sha256=individual['head_sha256'],source_encoder_sha256=individual['encoder_sha256'],
                protocol_sha256=sha(ROOT/'protocol.json'),test_used=False,audit_used_for_selection=False,
                scope='Frozen-feature development candidate only; not a final benchmark winner. Adaptation stress models are separate and not eligible without a rebuilt feature bank and full detector evaluation.')
    path=ROOT/'selection.json'
    if path.exists() and json.loads(path.read_text())!=result:raise ValueError('Refusing to overwrite a frozen selection')
    if not path.exists():atomic_json(path,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    if a.wait:
        while not all((ROOT/architecture/'heads_summary.json').exists() for architecture in ARCHITECTURES):time.sleep(5)
    select()
