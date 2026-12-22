"""Usage: python run.py [--resume | --figures-only]."""
import os
for key,v in {'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'5','MKL_NUM_THREADS':'5'}.items():
    os.environ[key] = v

import argparse
from train import train_all
from evaluate import evaluate
from embedding import embedding
from figures import make_figures
from verify import verify, check_test_data
from data import get_data

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--resume',action='store_true',help='Use local fitted weights')
    modes.add_argument('--figures-only',action='store_true',help='Use existing predictions and coordinates')
    opts=parser.parse_args()
    get_data()
    if not (opts.resume or opts.figures_only):
        train_all()
    if not opts.figures_only:
        evaluate()
        embedding()
    make_figures()
    verify()
    check_test_data()

if __name__=='__main__':
    main()