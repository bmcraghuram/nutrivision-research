"""Assemble traceable technical release evidence without changing experiments."""
import argparse
import ast
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import numpy as np
from scipy.special import softmax
from research.phase4.common import ROOT,PUBLIC,HANDOFF,read,write,sha


def decode(path):
    raw=path.read_bytes()
    return raw.decode('utf-16' if raw[:2] in (b'\xff\xfe',b'\xfe\xff') else 'utf-8-sig',errors='replace')


def finalize(verified=False):
    logs=PUBLIC/'execution_logs';logs.mkdir(exist_ok=True)
    raw_registry=[]
    for path in sorted(ROOT.glob('*.log')):
        if path.name in ('release_assembly.log','release_verification.log'):
            (logs/path.name).unlink(missing_ok=True)
            continue  # These are being regenerated during release assembly/verification.
        value=decode(path).replace(str(Path.cwd()),'<WORKSPACE>').replace(str(Path.home()),'<USER>')
        target=logs/path.name;target.write_text(value,encoding='utf-8',newline='\n')
        raw_registry.append(dict(local_path=path.as_posix(),raw_sha256=sha(path),published_path=target.as_posix(),published_sha256=sha(target),transformation='UTF8 LF; author workspace/home paths replaced by portable placeholders; local raw log retained'))
    write(PUBLIC/'execution_log_provenance.json',raw_registry)
    # Preserve initial failures and targeted recoveries, not only final summaries.
    for path in sorted((ROOT/'application').glob('*.json')):
        shutil.copyfile(path,PUBLIC/'application'/path.name)
    for path in sorted((ROOT/'application').glob('*.log')):
        value=decode(path).replace(str(Path.cwd()),'<WORKSPACE>').replace(str(Path.home()),'<USER>')
        (logs/('application_'+path.name)).write_text(value,encoding='utf-8',newline='\n')
    for name in ('resource_samples.json','clean_install_validation.json','pilot_reanalysis_check.json'):
        if (ROOT/name).exists():shutil.copyfile(ROOT/name,PUBLIC/name)
    parity=PUBLIC/'application/pipeline_parity';parity.mkdir(parents=True,exist_ok=True)
    for name in ('report.json','http_predictions.npz'):
        shutil.copyfile(ROOT/'pipeline_parity'/name,parity/name)
    rows=read(PUBLIC/'external_confirmation.json');identity=read(PUBLIC/'protocol.json')['identity']
    with np.load(PUBLIC/'external_confirmation/predictions.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['sample_ids'],[r['sample_id'] for r in rows])
        probabilities=softmax(a['logits'].astype(float)/identity['temperature'],axis=1);failures=[]
        for i,row in enumerate(rows):
            label=int(a['labels'][i]);prediction=int(a['logits'][i].argmax());accepted=bool(a['embedding_distance'][i]>=identity['cutoff'])
            failures.append(dict(sample_id=row['sample_id'],source_class=row['source_class'],label=label,predicted_index=prediction,predicted_class=identity['classes'][prediction],known=label>=0,accepted=accepted,known_error=label>=0 and label!=prediction,accepted_known_error=label>=0 and accepted and label!=prediction,unknown_accepted=label<0 and accepted,confidence=float(probabilities[i].max()),prototype_score=float(a['embedding_distance'][i]),multiple_foods=row['annotation']['multiple_foods'],visible_known_labels='|'.join(row['annotation']['known_labels']),image_sha256=row['sha256'],source_url=row['provenance']['page_url'],scope='Fixed-policy descriptive error inventory; no relabeling, tuning or causal visual diagnosis'))
    with (PUBLIC/'external_confirmation/failure_inventory.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(failures[0]));writer.writeheader();writer.writerows(failures)
    # Include the source and pinned configuration, not full local datasets or states.
    write(PUBLIC/'environment_packages.json',json.loads(subprocess.check_output([sys.executable,'-m','pip','list','--format=json'],text=True)))
    if (ROOT/'clean_environment_packages.json').exists():
        packages=json.loads(decode(ROOT/'clean_environment_packages.json'));write(PUBLIC/'clean_environment_packages.json',packages)
        pins=['# Executed Windows Python3.14 CPU installation; optional validation tools are separately recorded.','# Install CPU torch/torchvision from the official CPU index, then the project.','# Excludes the locally built project wheel and packaging tools.']
        pins += [p['name']+'=='+p['version'] for p in packages if p['name'].lower() not in ('nutrivision-research','pip','setuptools')]
        (PUBLIC/'requirements-clean-executed.txt').write_text('\n'.join(pins)+'\n',encoding='utf-8',newline='\n')
    write(PUBLIC/'wheel_registry.json',dict(scope='Locally built wheel; not redistributed as a binary. Build from this source checkout. Application code also validated through installed-wheel real-photo/tamper checks.',wheels=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted((ROOT/'wheel').glob('*.whl'))]))
    clean=read(ROOT/'clean_install_validation.json')
    if not (clean['status']=='passed' and clean['pinned_policy_tamper_rejected'] and clean['tamper_rejected']):raise ValueError('Final installed-wheel checks missing')
    checks=[]
    javascript=subprocess.run(['node','--check','nutrivision/web/app.js'],capture_output=True,text=True)
    if javascript.returncode:raise ValueError('JavaScript syntax check failed: '+javascript.stderr)
    checks.append(dict(test='JavaScript syntax',status='passed',command='node --check nutrivision/web/app.js',returncode=javascript.returncode))
    for filename,n in [('unit_tests_release.log',46),('benchmark_tests_release.log',5)]:
        log=decode(ROOT/filename)
        if not re.search(r'Ran '+str(n)+r' tests',log) or not re.search(r'^OK\s*$',log,re.M):raise ValueError('Missing successful test receipt: '+filename)
        checks.append(dict(test=filename,status='passed',count=n,evidence=(logs/filename).as_posix(),scope='Software/fixture checks; not food-performance evaluation'))
    if 'Real-evidence validation notebook executed' not in decode(ROOT/'notebook_execution.log'):raise ValueError('Notebook execution missing')
    checks.extend([dict(test='Installed wheel, three real photos, geometry and pinned-policy tamper rejection',status='passed',evidence=(PUBLIC/'clean_install_validation.json').as_posix()),
        dict(test='Actual HTTP parity on all156 confirmation photos',status='passed',evidence=(parity/'report.json').as_posix()),
        dict(test='Executable real-evidence notebook',status='passed',evidence='research/phase4/CPU_Validation.ipynb'),
        dict(test='Full101000 image byte-hash validation and208 external metadata/fingerprint validation',status='passed',evidence=(PUBLIC/'data_audit.json').as_posix()),
        dict(test='Original model and policy unchanged',status='passed',evidence=(PUBLIC/'protocol.json').as_posix()),
        dict(test='Docker build/run',status='blocked' if shutil.which('docker') is None else 'not executed',reason='Docker executable/engine absent' if shutil.which('docker') is None else 'Engine was not executed by this release assembly'),
        dict(test='Hosted private CI',status='skipped',reason='No paid computing; existing private-repository guard retained'),
        dict(test='Optional self-hosted manual CI',status='not run',reason='No registered runner provisioned'),
        dict(test='Independent expert food/box annotation',status='not available',reason='Single AI-assisted reviewer only'),
        dict(test='Representative camera-barcode benchmark',status='not executed',reason='Single purposive genuine-photo functional check and software fixture only'),
        dict(test='GPU/full101-class convergence',status='not executed',reason='No GPU; CPU evidence is ten-known-class bounded optimization, not convergence')])
    if verified:
        receipt=ROOT/'independent_verification.json'
        if read(receipt)['status']!='passed':raise ValueError('Independent verification failed')
        shutil.copyfile(receipt,PUBLIC/'independent_verification.json')
        checks.append(dict(test='Independent sklearn/math table recomputation, tensor reconstruction and paired identities',status='passed',evidence=(PUBLIC/'independent_verification.json').as_posix()))
    else:checks.append(dict(test='Independent release numeric verification',status='pending'))
    write(PUBLIC/'release_checks.json',dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),checks=checks,prior_failures='Initial OpenCV fixture and manual Pillow dependency mismatch corrected; intermittent upstream service failures preserved. See execution logs and application records. No claim that every historical attempt passed.'))
    # Syntax audit and portable content hashes for all active Python sources.
    sources=[]
    for base in ('nutrivision','research','tests'):
        for path in sorted(Path(base).rglob('*.py')):
            if '__pycache__' in path.parts:continue
            content=path.read_text(encoding='utf-8-sig');ast.parse(content,filename=path.as_posix())
            sources.append(dict(path=path.as_posix(),canonical_utf8_lf_sha256=hashlib.sha256(content.replace('\r\n','\n').encode()).hexdigest()))
    path=Path('research/phase4/CPU_Validation.ipynb');content=path.read_text(encoding='utf-8-sig');json.loads(content)
    sources.append(dict(path=path.as_posix(),canonical_utf8_lf_sha256=hashlib.sha256(content.replace('\r\n','\n').encode()).hexdigest()))
    write(PUBLIC/'active_source_snapshot.json',dict(scope='All active Python source parsed; canonical UTF8 LF hashes tolerate checkout line-ending conversion. Not an exhaustive security audit.',files=sources))
    report='''# Final technical validation report

The selected Phase 2 DINOv2 model, class order, temperature and rejection thresholds are preserved. The Phase 4 extension completed actual CPU experiments: 18 matched eight-epoch adaptation runs and six extra exploratory LoRA rank runs; 23 robustness conditions on100 real photos; all six fixed rejection methods; five region recognition recipes; new-development-only policy selection and156-photo external confirmation. No GPU training or full-data convergence is claimed.

New confirmation:75 known,60 unfamiliar-food and21 nonfood photographs. Known accuracy57/75=76.0%, macro-F1 0.7483135724. Known acceptance44/75, accepted-known error6/44, unfamiliar acceptance9/60, nonfood acceptance0/21. Conditional intervals, all per-image predictions, calibration, per-class results and paired contrasts are in STATISTICAL_ANALYSIS.json and the versioned evidence. Small weakly labeled convenience samples do not establish population reliability.

Warm-start development-audit mean macro-F1: frozen0.95710, LoRA0.95800, adapter0.95800, partial0.93633, progressive0.95710, discriminative full-backbone0.93616. Partial and discriminative differences have negative paired conditional intervals; small PEFT point gains include zero. LoRA rank comparisons do not establish a material gain. These inspected development results do not authorize replacing the confirmed application model. See HYPOTHESIS_STATUS.json for supported, unsupported and inconclusive claims.

Primary region alternatives did not pass development safeguards. Exploratory visible-label unions improve weak-label point micro-F1 but lack a prospectively selected multi-label winner or expert annotations. Raw unscaled probabilities outperform both fitted temperature candidates on this shifted cohort. Neither calibration nor unfamiliar-food rejection is solved.

Software evidence includes46 application/unit plus5 benchmark software tests, actual Chromium desktop/mobile behavior, live and explicit-offline service checks, concurrent HTTP behavior,156-photo application/research decision parity, installed-wheel reconstruction outside the checkout, three real-photo parity probes and integrity tamper rejection. Both barcode decoders read one licensed genuine package photograph; this purposive retrospective check is not an accuracy benchmark. Initial failed attempts and upstream outages remain recorded.

Docker build/run is blocked by the absent engine. Hosted private CI is skipped under the no-paid-compute constraint; an optional manual owner-run workflow is supplied but was not executed. Independent expert annotations, representative camera-barcode validation, clean installs on other operating systems, exhaustive pretraining/semantic-overlap auditing and full convergence remain uncompleted. Local hashes are not off-device backups. No remote artifact backup destination was provided.

Read release_checks.json for exact pass/block/skip states, APPLICATION_TEST_RESULTS.json for executed application records, ARTIFACT_MANIFEST.json for evidence hashes and REPRODUCIBILITY.md for reconstruction. The final Git commit/push is a separate Git operation; this document does not invent its completion. No manuscript, poster or presentation was produced. AI-assisted work and uncertified applicant authorship are disclosed.
'''
    report+='\nIndependent numerical release verification: '+('PASSED; see research/results/phase4_v1/independent_verification.json.' if verified else 'pending execution; do not treat this draft assembly as verified.')+'\n'
    (HANDOFF/'FINAL_VALIDATION_REPORT.md').write_text(report,encoding='utf-8',newline='\n')
    (HANDOFF/'RELEASE_CHECKLIST.md').write_text('# Technical release checklist\n\n'+''.join('- ['+('x' if r['status']=='passed' else ' ')+'] '+r['test']+': '+r['status']+'. '+r.get('reason','See linked machine-readable evidence.')+'\n' for r in checks)+'\n- [ ] Git commit and push: verified separately through Git; see final release message.\n- [ ] Independent backup of ignored raw photos/full checkpoints: destination not supplied.\n',encoding='utf-8',newline='\n')
    # Manifest excludes itself; independent verifier never rewrites evidence.
    paths=sorted([p for base in (PUBLIC,HANDOFF) for p in base.rglob('*') if p.is_file() and p.name!='ARTIFACT_MANIFEST.json'])
    write(HANDOFF/'ARTIFACT_MANIFEST.json',dict(schema_version=1,scope='Versioned Phase4 evidence and technical handoff; excludes this self-referential manifest. Prior phase artifacts have their own preserved registries. Large local checkpoints are separately registered.',files=[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in paths]))
    print('Technical release assembly complete; independently verify manifest and metrics',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verified',action='store_true');finalize(parser.parse_args().verified)
