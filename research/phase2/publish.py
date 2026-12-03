"""Snapshot compact evidence and hash locally retained large artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from research.phase2.analyze import ARCHITECTURES, SEEDS, load, write, analyze, f1, grouped_samples, interval

ROOT=Path('runs/phase2_v1')
PUBLIC=Path('research/results/phase2_v1')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def diagnosis(public):
    results=[];rows=load(public/'pilot_diagnosis/summary.json')
    for arch in ('efficientnet_v2_s','dinov2_vits14'):
        reports=[r for r in rows if r['architecture']==arch];arrays=[]
        for seed in SEEDS:
            with np.load(public/'pilot_diagnosis'/f'{arch}_seed{seed}'/'predictions.npz',allow_pickle=False) as data:arrays.append({k:data[k] for k in data.files})
        for row in arrays:
            if not np.array_equal(row['sample_ids'],arrays[0]['sample_ids']):raise ValueError('Unpaired pilot interventions')
        methods=sorted(reports[0]['results']);boot={m:[] for m in methods};rng=np.random.default_rng(20261207)
        for _ in range(1000):
            ids=grouped_samples(arrays[0]['source_classes'],rng)
            baseline=np.mean([f1(a['labels'][ids],a['head_stage'][ids].argmax(1)) for a in arrays])
            for method in methods:boot[method].append(np.mean([f1(a['labels'][ids],a[method][ids].argmax(1)) for a in arrays])-baseline)
        baseline=np.mean([r['results']['head_stage']['macro_f1'] for r in reports])
        for method in methods:
            mean=np.mean([r['results'][method]['macro_f1'] for r in reports]);sd=np.std([r['results'][method]['macro_f1'] for r in reports],ddof=1)
            results.append(dict(architecture=arch,intervention=method,macro_f1_mean=float(mean),head_seed_sd=float(sd),
                                nll_mean=float(np.mean([r['results'][method]['nll'] for r in reports])),
                                difference_vs_head=interval(boot[method],mean-baseline)))
    write(public/'pilot_interventions.json',dict(scope='Post hoc pilot validation; fixed tensor interventions, paired image intervals, shared three head seeds; no causal population claim.',results=results))


def adaptation_analysis(public):
    rows=[]
    for architecture in ARCHITECTURES:
        reports=load(public/'adaptation'/f'{architecture}_summary.json');arrays={}
        for report in reports:
            with np.load(public/'adaptation'/f'{architecture}_{report["strategy"]}_seed42'/'predictions.npz',allow_pickle=False) as data:arrays[report['strategy']]={k:data[k] for k in data.files}
        reference=arrays['frozen'];labels=reference['labels'];classes=reference['source_classes'];rng=np.random.default_rng(20261209)
        for data in arrays.values():
            if not np.array_equal(data['sample_ids'],reference['sample_ids']):raise ValueError('Unpaired adaptation images')
            np.testing.assert_allclose(data['initial'],reference['initial'],atol=0,rtol=0)
        bootstrap={strategy:[] for strategy in arrays}
        for _ in range(1000):
            ids=grouped_samples(classes,rng);initial=f1(labels[ids],reference['initial'][ids].argmax(1));frozen=f1(labels[ids],reference['final'][ids].argmax(1))
            for strategy,data in arrays.items():
                value=f1(labels[ids],data['final'][ids].argmax(1));bootstrap[strategy].append([value-initial,value-frozen])
        initial=f1(labels,reference['initial'].argmax(1));frozen=f1(labels,reference['final'].argmax(1))
        for strategy,data in arrays.items():
            value=f1(labels,data['final'].argmax(1));samples=np.asarray(bootstrap[strategy])
            rows.append(dict(architecture=architecture,strategy=strategy,final_macro_f1=value,
                             difference_vs_initial=interval(samples[:,0],value-initial),difference_vs_frozen=interval(samples[:,1],value-frozen)))
    write(public/'adaptation_analysis.json',dict(scope='One-seed final endpoints on the inspected 100-image known selection subset; paired image intervals condition on fitted checkpoints, not training/model-selection uncertainty.',bootstraps=1000,results=rows))


def readout_analysis(public):
    results=[]
    for architecture in ('efficientnet_v2_s','dinov2_vits14'):
        arrays={}
        for condition in ('frozen','fine_seed42','fine_seed43','fine_seed44'):
            folder=public/'probe_refit'/f'{architecture}_{condition}';report=load(folder/'report.json')
            if digest(folder/'evidence.npz')!=report['evidence_sha256']:raise ValueError('Readout evidence changed')
            with np.load(folder/'evidence.npz',allow_pickle=False) as source:a={k:source[k] for k in source.files}
            train=a['training'];x=a['features'][train];targets=np.eye(10)[a['labels'][train]];centered=x-x.mean(0);target_centered=targets-targets.mean(0)
            # Independently check the primal ridge normal equation, not its dual solver.
            residual=centered.T@(centered@a['weight']-target_centered)+report['ridge_lambda']*a['weight']
            np.testing.assert_allclose(residual,0.,atol=1e-9,rtol=0)
            np.testing.assert_allclose(a['bias'],targets.mean(0)-x.mean(0)@a['weight'],atol=1e-12,rtol=0)
            z=a['features'][~train]@a['weight']+a['bias'];np.testing.assert_allclose(z,a['logits_validation'],atol=1e-12,rtol=0)
            if not np.isclose(f1(a['labels'][~train],z.argmax(1)),report['macro_f1'],atol=1e-12):raise ValueError('Readout metric mismatch')
            arrays[condition]=a
        reference=arrays['frozen'];known=~reference['training'];labels=reference['labels'][known];classes=reference['source_classes'][known]
        for data in arrays.values():
            if not np.array_equal(data['sample_ids'],reference['sample_ids']):raise ValueError('Unpaired readout images')
        frozen=f1(labels,reference['logits_validation'].argmax(1));fine=[f1(labels,arrays[f'fine_seed{s}']['logits_validation'].argmax(1)) for s in SEEDS]
        rng=np.random.default_rng(20261211);differences=[]
        for _ in range(1000):
            ids=grouped_samples(classes,rng);before=f1(labels[ids],reference['logits_validation'][ids].argmax(1))
            after=np.mean([f1(labels[ids],arrays[f'fine_seed{s}']['logits_validation'][ids].argmax(1)) for s in SEEDS]);differences.append(after-before)
        results.append(dict(architecture=architecture,frozen_ridge_macro_f1=frozen,fine_ridge_macro_f1_mean=float(np.mean(fine)),fine_encoder_seed_sd=float(np.std(fine,ddof=1)),
                            difference=interval(differences,np.mean(fine)-frozen),fine_seed_macro_f1=dict(zip(map(str,SEEDS),fine))))
    write(public/'readout_analysis.json',dict(scope='Post hoc fixed-lambda ridge fits on 100 pilot train/100 inspected validation images. Shared frozen reference, three archived fine-tuned encoders. Bootstrap pairs images and retains all encoder seeds together. Cannot prove information destruction or new-category generalization.',normal_equation_checks=8,bootstraps=1000,results=results))


def publish(wait=False):
    required=[ROOT/'selection.json',ROOT/'application_verification.json',ROOT/'data_ablation/summary.json',ROOT/'probe_refit/summary.json']+[ROOT/'adaptation'/f'{arch}_summary.json' for arch in ARCHITECTURES]
    if wait:
        while not all(p.exists() for p in required):time.sleep(5)
    if not all(p.exists() for p in required):raise ValueError('Study or application checks incomplete')
    PUBLIC.mkdir(parents=True,exist_ok=True)
    for name in ('requirements-executed.txt','hardware.json'):
        shutil.copy2(Path('research/results/verification')/name,PUBLIC/name)
    write(PUBLIC/'environment_provenance.json',dict(scope='Same workspace-local dependencies and physical CPU as the prior executed pilot; environment/hardware files copied from preserved verification evidence. No paid compute or GPU provisioned.',
                                                 requirements_sha256=digest(PUBLIC/'requirements-executed.txt'),hardware_sha256=digest(PUBLIC/'hardware.json')))
    relative=['protocol.json','selection.json','application_verification.json','evidence_verification.json','software_tests.log','benchmark_tests.log','pilot_diagnosis/summary.json','data_ablation/summary.json','probe_refit/summary.json']
    for path in (ROOT/'probe_refit').glob('*/report.json'):
        relative += [(path.parent/name).relative_to(ROOT).as_posix() for name in ('report.json','configuration.json','evidence.npz')]
    for path in (ROOT/'data_ablation').glob('*/report.json'):
        relative += [(path.parent/name).relative_to(ROOT).as_posix() for name in ('report.json','configuration.json','history.json','predictions.npz')]
    for arch in ARCHITECTURES:
        relative += [f'{arch}/cache.json',f'{arch}/heads_summary.json',f'adaptation/{arch}_summary.json']
        for seed in SEEDS:
            relative += [f'{arch}/head_seed{seed}/{name}' for name in ('history.json','report.json','predictions.npz','linear_head.npz')]
    for path in (ROOT/'pilot_diagnosis').glob('*/report.json'):
        relative += [path.relative_to(ROOT).as_posix(),path.with_name('predictions.npz').relative_to(ROOT).as_posix()]
    for path in (ROOT/'adaptation').glob('*/report.json'):
        relative += [path.relative_to(ROOT).as_posix(),path.with_name('configuration.json').relative_to(ROOT).as_posix(),path.with_name('history.json').relative_to(ROOT).as_posix(),path.with_name('predictions.npz').relative_to(ROOT).as_posix()]
        # Publish selected logits, not the large selected embedding vectors.
        source=path.with_name('selected_predictions.npz');out=PUBLIC/source.relative_to(ROOT);out.parent.mkdir(parents=True,exist_ok=True)
        with np.load(source,allow_pickle=False) as data:np.savez_compressed(out,logits=data['logits'],labels=data['labels'])
    for rel in relative:
        source=ROOT/rel;destination=PUBLIC/rel;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
    selection=load(ROOT/'selection.json');candidate=PUBLIC/'candidate';candidate.mkdir(exist_ok=True)
    for name in ('deployment.json','geometry.npz','provenance.json'):shutil.copy2(ROOT/'deployment'/name,candidate/name)
    shutil.copy2(ROOT/selection['architecture']/f'head_seed{selection["seed"]}'/'linear_head.npz',candidate/'linear_head.npz')
    write(candidate/'reconstruction.json',dict(source_deployment_sha256=digest(candidate/'deployment.json'),linear_head_sha256=digest(candidate/'linear_head.npz'),
                                               scope='Official frozen encoder downloaded separately; shipped learned linear weights and training-only geometry permit inference without Food-101 images or optimization. No final-test claim.'))
    from research.phase2.verify_reconstruction import verify as verify_reconstruction
    verify_reconstruction(PUBLIC)
    diagnosis(PUBLIC);adaptation_analysis(PUBLIC);readout_analysis(PUBLIC);analyze(PUBLIC)
    files=[]
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and path.suffix in ('.pt','.npy','.npz'):
            files.append(dict(path=path.as_posix(),bytes=path.stat().st_size,sha256=digest(path)))
    write(PUBLIC/'local_artifacts.json',dict(scope='Local ignored artifacts; hashes do not imply public availability. Back up runs and pretrained cache separately.',files=files))
    paths=list(Path('research/phase2').glob('*.py'))+[Path('nutrivision')/name for name in ('feature_inference.py','torch_inference.py','schemas.py','evaluate.py','evaluate_predictions.py')]+[Path('tests/test_phase2.py')]
    write(PUBLIC/'source_snapshot.json',dict(files={p.as_posix():digest(p) for p in paths}))
    print('Published compact evidence and local artifact registry',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');publish(p.parse_args().wait)
