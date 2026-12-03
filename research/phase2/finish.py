"""Run post-selection verification and publish only completed, actual experiments."""
import argparse
import time
from research.phase2.common import ROOT
from research.phase2.export_candidate import export
from research.phase2.verify_candidate import verify
from research.phase2.verify_evidence import verify as verify_evidence
from research.phase2.publish import publish, PUBLIC, digest
from research.phase2.figures import render
from research.phase2.report import generate
from research.phase2.analyze import write,load,ARCHITECTURES,SEEDS
from research.phase2.reanalyze import verify as verify_public


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume-verified',action='store_true');args=parser.parse_args()
    while not (ROOT/'selection.json').exists():time.sleep(5)
    if args.resume_verified:
        application=load(ROOT/'application_verification.json');evidence=load(ROOT/'evidence_verification.json');data=load(ROOT/'deployment/deployment.json');selection=load(ROOT/'selection.json')
        if (application['status']!='passed' or evidence['status']!='passed' or application['selection_sha256']!=digest(ROOT/'selection.json')
            or application['deployment_sha256']!=digest(ROOT/'deployment/deployment.json') or selection['protocol_sha256']!=digest(ROOT/'protocol.json')):raise ValueError('Verified selection/deployment identity changed')
        for name,key in [('model.pt','model_sha256'),('geometry.npz','geometry_sha256')]:
            if digest(ROOT/'deployment'/name)!=data[key]:raise ValueError('Verified deployment artifact changed')
        for architecture in ARCHITECTURES:
            folder=ROOT/architecture;cache=load(folder/'cache.json')
            if digest(folder/'features.npy')!=cache['features_sha256'] or digest(folder/'encoder.pt')!=cache['encoder_sha256']:raise ValueError('Verified frozen bank changed')
            for seed in SEEDS:
                head=folder/f'head_seed{seed}';report=load(head/'report.json')
                if digest(head/'head.pt')!=report['head_sha256'] or digest(folder/'geometry.npz')!=report['geometry_sha256']:raise ValueError('Verified head/geometry changed')
        print('Reusing passed real-image/application and official-encoder checks after artifact identity verification',flush=True)
    else:export();verify();verify_evidence()
    publish(wait=True);render(PUBLIC);generate(PUBLIC)
    write(PUBLIC/'evidence_manifest.json',dict(files={p.relative_to(PUBLIC).as_posix():digest(p) for p in sorted(PUBLIC.rglob('*')) if p.is_file() and p.name not in ('evidence_manifest.json','STATUS.json')}))
    write(PUBLIC/'reanalysis_verification.json',verify_public(PUBLIC))
    write(PUBLIC/'evidence_manifest.json',dict(files={p.relative_to(PUBLIC).as_posix():digest(p) for p in sorted(PUBLIC.rglob('*')) if p.is_file() and p.name not in ('evidence_manifest.json','STATUS.json')}))
    write(PUBLIC/'STATUS.json',dict(status='complete',scope='Executed development study; final benchmark and independent final test pending',final_test_evaluated=False))


if __name__=='__main__':main()
