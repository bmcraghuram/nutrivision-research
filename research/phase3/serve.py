"""Launch the preserved Phase 2 candidate with separate completed evaluations."""
import os
from pathlib import Path


def main():
    import torch
    import uvicorn
    torch.set_num_threads(4)
    os.environ.setdefault('TORCH_HOME',str(Path('data/pretrained').resolve()))
    os.environ.setdefault('NUTRIVISION_RUN','runs/phase2_v1/deployment')
    os.environ.setdefault('NUTRIVISION_EVALUATIONS','research/results/phase3_v1/application_evaluations')
    from nutrivision.api import create_app
    uvicorn.run(create_app(),host='127.0.0.1',port=int(os.getenv('NUTRIVISION_PORT','8000')),log_level='warning')


if __name__=='__main__':main()
