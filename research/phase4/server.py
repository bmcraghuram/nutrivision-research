"""Instrumentable CPU-only local validation server; the selected model is unchanged."""
import os
from pathlib import Path


def main():
    import torch
    import uvicorn
    torch.set_num_threads(int(os.getenv('NUTRIVISION_THREADS','2')))
    os.environ.setdefault('TORCH_HOME',str(Path('data/pretrained').resolve()))
    os.environ.setdefault('NUTRIVISION_RUN','runs/phase2_v1/deployment')
    if Path(os.environ['NUTRIVISION_RUN']).resolve()==Path('runs/phase2_v1/deployment').resolve():
        from research.phase3.common import read
        expected=read('research/results/phase2_v1/candidate/reconstruction.json')['source_deployment_sha256']
        os.environ.setdefault('NUTRIVISION_EXPECTED_POLICY_SHA256',expected)
    os.environ.setdefault('NUTRIVISION_EVALUATIONS','research/results/phase4_v1/application_evaluations')
    os.environ.setdefault('OFF_USER_AGENT','NutriVisionResearch/phase4 (https://github.com/bmcraghuram/nutrivision-research)')
    from nutrivision.api import create_app
    uvicorn.run(create_app(),host='127.0.0.1',port=int(os.getenv('NUTRIVISION_PORT','18764')),log_level='warning')


if __name__=='__main__':main()
