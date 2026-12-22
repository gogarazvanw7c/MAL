"""Reconstruct every score of two frozen classifiers from saved test features."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax

def check(name,features):
    root = Path(__file__).parent/'results'
    with np.load(root/f'{name}.npz',allow_pickle=False) as h:
        frame = pd.read_csv(root/f'{name}_predictions.csv')
        x = np.load(root/features,allow_pickle=False)
        assert len(frame)==len(x)==3000
        if name=='dino':
            assert x.shape[1]==768
            x = {'cls':x[:,:384], 'mean':x[:,384:], 'both':x}[str(h['pool'])]
        assert x.shape[1] == len(h['mean'])
        z = (x.astype('float64')-h['mean'])/h['scale']
        p = softmax(z@h['coef'].T+h['intercept'],axis=1)
        np.testing.assert_allclose(frame[h['classes']].values,p,atol=1e-10,rtol=1e-10)
        pred = h['classes'][p.argmax(axis=1)]
        assert (pred==frame.prediction).all()
        print(name,f'{(pred==frame.label).sum()} correct out of 3000. All six scores agree on every row.')

if __name__=='__main__':
    check('transfer','test_features.npy')
    check('dino','dino_test_features.npy')