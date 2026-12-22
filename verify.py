"""Cross-check exported values and split integrity without loading a neural network."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix,accuracy_score
from data import NAMES, OUT, ROOT

def verify():
    d = pd.read_csv(OUT/'audit.csv')
    assert d.split.value_counts().to_dict()=={
        'test':3000,'validation':2802,'train':11204,'train_conflict':20,
        'train_copy_of_test':3,'train_duplicate':5}
    retained=d[d.split.isin(['test','validation','train'])]
    assert len(retained)==retained.rgb_hash.nunique()
    test=d.loc[d.split=='test'].reset_index(drop=True)
    s=pd.read_csv(OUT/'summary.csv')
    assert set(s.model)=={'cnn','vit','random','transfer','rgb'} and len(s)==5
    for row in s.itertuples():
        t=pd.read_csv(OUT/f'{row.model}_predictions.csv')
        assert t.file.equals(test.file) and t.label.equals(test.label)
        p=t[NAMES].to_numpy(dtype=float)
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        assert np.allclose(p.sum(axis=1),1,atol=1e-5,rtol=0)
        assert row.correct==int((t.label==t.prediction).sum())
        assert t[NAMES].idxmax(axis=1).equals(t.prediction)
        assert np.isclose(accuracy_score(t.label,t.prediction),row.accuracy)
        assert np.isclose(f1_score(t.label,t.prediction,average='macro'),row.macro_f1)
        cm=pd.read_csv(OUT/f'{row.model}_confusion.csv',index_col=0)
        assert np.array_equal(confusion_matrix(t.label,t.prediction,labels=NAMES),cm)
        h=pd.read_csv(OUT/f'{row.model}_history.csv')
        assert np.isclose(h.macro_f1.max(),row.val_f1)
        if 'iterations' in h:
            assert h.iterations.max()<3000
        else:
            assert len(h)==12
    val=d.loc[d.split=='validation',['file','label']].reset_index(drop=True)
    for name in ('cnn','vit'):
        path = OUT/f'{name}_val.csv'
        if path.exists():
            table = pd.read_csv(path)
            assert table[['file','label']].equals(val)
            assert table[NAMES].idxmax(axis=1).equals(table.prediction)
            scores=table[NAMES].to_numpy(dtype=float)
            assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1
            assert np.allclose(scores.sum(axis=1),1,atol=1e-5,rtol=0)
            assert np.isclose(f1_score(val.label,table.prediction,average='macro'),
                              s.set_index('model').loc[name,'val_f1'])
    import json
    p=pd.read_csv(OUT/'transfer_predictions.csv')
    cutoff=json.loads((OUT/'threshold.json').read_text())['threshold']
    r=pd.read_csv(OUT/'review.csv').iloc[-1]
    mask=p[NAMES].max(axis=1)<cutoff
    assert mask.sum()==r.review and r.keep+r.review==3000
    assert (p.label!=p.prediction)[mask].sum()==r.review_wrong
    assert (p.label!=p.prediction)[~mask].sum()==r.keep_wrong
    ts=pd.read_csv(OUT/'tsne.csv')
    assert len(ts)==1200 and set(ts.file)<=set(d[d.split=='validation'].file)
    assert ts.file.is_unique and np.isfinite(ts[['x','y']].to_numpy()).all()
    assert ts.label.equals(ts.file.map(d.set_index('file').label))
    assert ts.label.value_counts().eq(200).all()
    if (OUT/'feature_comparison.csv').exists():
        quality=pd.read_csv(OUT/'feature_comparison.csv').set_index('model')
        assert quality.dimensions.to_dict()=={'cnn':128, 'vit':64, 'transfer':512}
        for col in ('agreement_original','agreement_2d','trustworthiness'):
            assert quality[col].between(0,1).all()
        for key in ('cnn','vit'):
            other=pd.read_csv(OUT/f'tsne_{key}.csv')
            assert other[['file','label']].equals(ts[['file','label']])
            assert np.isfinite(other[['x','y']].to_numpy()).all()
    pairs=pd.read_csv(OUT/'paired.csv')
    f1=s.set_index('model').macro_f1
    for row in pairs.itertuples():
        assert row.first_only+row.second_only+row.both_right+row.both_wrong==3000
        assert np.isclose(f1[row.first]-f1[row.second],row.delta)
    print('Checks passed for the audit, five prediction files, confusion matrices, '
          'checkpoint selection, paired differences, review counts and projection sample.')

def check_test_data():
    """Verify every test row against its decoded pixels in the original archive."""
    from PIL import Image
    d = pd.read_csv(OUT/'audit.csv')
    for row in d[d.split=='test'].itertuples():
        with Image.open(ROOT / row.file) as src:
            im = src.convert('RGB')
            assert hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==row.rgb_hash
    print('All 3,000 test photographs match the audit manifest.')

if __name__ == '__main__':
    verify()