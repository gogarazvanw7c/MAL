"""One entry point for the full study, a continuation, or an offline check."""
import os
import sys
import subprocess
import argparse
import json
import platform
from pathlib import Path
from importlib.metadata import version
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='5',OMP_NUM_THREADS='5')

def run(*items):
    print('Running',*items,flush=True)
    subprocess.run([sys.executable,'-u',*items],check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('full','extend','verify','base','verify-base'),default='full')
    args=parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    out = Path('results')
    out.mkdir(exist_ok=True)
    if args.mode == 'verify-base':
        run('verify.py')
        from check_head import check
        check('transfer','test_features.npy')
        return
    if args.mode!='verify':
        import torch
        from data import ROOT
        os.environ['SCENE_DATA'] = str(ROOT.resolve())
        info=dict(python=platform.python_version(),platform=platform.system(),
                  kaggle=Path('/kaggle/working').is_dir(),mode=args.mode,
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  packages={k:version(k) for k in ['numpy','scipy','scikit-learn','torch','torchvision',
                                                    'timm','pandas','Pillow','matplotlib']})
        print(json.dumps(info,indent=2),flush=True)
        (out/'runtime.json').write_text(json.dumps(info,indent=2))
    if args.mode in ('full','base'):
        run('run.py')
        if args.mode=='base':
            return
    else:
        run('verify.py')
    if args.mode!='verify':
        run('resnet224.py')
        run('dino.py')
    run('compare.py')
    run('check_head.py')
    import pandas as pd
    import numpy as np
    summary = pd.read_csv(out/'extension_summary.csv').set_index('model')
    for f in ('summary224','summary_dino'):
        for row in pd.read_csv(out/(f+'.csv')).itertuples():
            found = summary.loc[row.model]
            assert found.correct == row.correct
            assert np.allclose([row.accuracy,row.macro_f1,row.val_f1],
                               [found.accuracy,found.macro_f1,found.val_f1])
            h = pd.read_csv(out/(row.model+'_history.csv'))
            assert np.isclose(h.macro_f1.max(),found.val_f1)
            if 'iterations' in h:
                assert h.iterations.max()<3000
    blend = pd.read_csv(out/'blend_history.csv')
    assert len(blend)==9 and np.isclose(blend.macro_f1.max(), summary.loc['blend','val_f1'])
    chosen=summary[summary.selected].iloc[0]
    print('Verified all nine systems.',flush=True)
    print(f'{chosen.name} selected by validation macro-F1. Test {chosen.correct}/3000 = {chosen.accuracy:.2%}.')
    print('Strictly above 94%:',bool(chosen.over_94))

if __name__=='__main__':
    main()