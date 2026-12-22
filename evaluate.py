"""Validation threshold and one final evaluation of five locked classifiers."""
import json
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from data import OUT, NAMES, SEED
from models import setup, compact, TinyViT, extract, DEVICE
from train import metrics, arrays, infer

ORDER = ['rgb','random','vit','cnn','transfer']

def predict_probe(name,x):
    raw = extract(name,x,torch.arange(len(x)))
    with np.load(OUT/f'{name}.npz') as h:
        assert list(h['classes']) == NAMES
        scaled = (raw - h['mean'])/h['scale']
        return softmax(scaled @ h['coef'].T + h['intercept'],axis=1), raw

def save_validation_scores(va, pixels, y):
    """Export the two scratch classifiers' review distributions on validation only."""
    if not va.split.eq('validation').all():
        raise ValueError('Only validation rows may determine a review cutoff.')
    for name, create in [('cnn',compact),('vit',TinyViT)]:
        model = create()
        model.load_state_dict(torch.load(OUT/f'{name}.pt',map_location='cpu',weights_only=True))
        probs = infer(model.to(DEVICE),pixels,torch.arange(len(va)))
        f1 = metrics(y.numpy(),probs)['macro_f1']
        assert np.isclose(f1,pd.read_csv(OUT/f'{name}_history.csv').macro_f1.max())
        frame = va[['file','label']].copy()
        frame['prediction'] = np.array(NAMES)[probs.argmax(axis=1)]
        frame[NAMES] = probs
        frame.to_csv(OUT/f'{name}_val.csv',index=False)

def fit_threshold(df):
    """Retain about 90% on validation. Do not use any test scores for the cutoff."""
    setup()
    va = df.loc[df.split=='validation'].reset_index(drop=True)
    pixels, y = arrays(va)
    save_validation_scores(va, pixels, y)
    probs, _ = predict_probe('transfer',pixels)
    conf = probs.max(1)
    cutoff = float(np.quantile(conf,.1,method='linear'))
    keep = conf>=cutoff
    actual = metrics(y.numpy(),probs)['macro_f1']
    assert np.isclose(actual,pd.read_csv(OUT/'transfer_history.csv').macro_f1.max())
    setting = dict(threshold=cutoff,validation_size=len(y),retained=int(keep.sum()),
                   validation_macro_f1=actual)
    (OUT/'threshold.json').write_text(json.dumps(setting,indent=2))
    print(setting,flush=True)
    return cutoff

def macro(y,pred):
    counts = np.bincount(y*6+pred,minlength=36).reshape(6,6)
    return (2*counts.diagonal()/np.maximum(1,counts.sum(0)+counts.sum(1))).mean()

def paired(y,all_pred):
    """Keep the original six class counts in every paired resample."""
    rng = np.random.default_rng(SEED)
    parts = [np.flatnonzero(y==k) for k in range(6)]
    draws = []
    for _ in range(2000):
        ix = np.concatenate([rng.choice(v,len(v),replace=True) for v in parts])
        draws.append([macro(y[ix],all_pred[m][ix]) for m in ORDER])
    draws = pd.DataFrame(draws,columns=ORDER)
    rows=[]
    for a,b in [('transfer','cnn'),('transfer','random'),('cnn','vit')]:
        diff = draws[a]-draws[b]
        u,v = all_pred[a]==y, all_pred[b]==y
        rows.append(dict(first=a,second=b,delta=macro(y,all_pred[a])-macro(y,all_pred[b]),
                         low=diff.quantile(.025), high=diff.quantile(.975),
                         first_only=int((u&~v).sum()),second_only=int((v&~u).sum()),
                         both_right=int((u&v).sum()),both_wrong=int((~u&~v).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'paired.csv',index=False)
    print(df.to_string(index=False))

def review_table(pred,threshold):
    kept = pred[NAMES].max(axis=1)>=threshold
    wrong = pred.prediction!=pred.label
    rows=[]
    for label in NAMES+['All']:
        group = (pred.label==label) if label!='All' else pred.label.notna()
        rows.append(dict(label=label,total=group.sum(),keep=(group&kept).sum(),
                         keep_wrong=(group&kept&wrong).sum(),review=(group&~kept).sum(),
                         review_wrong=(group&~kept&wrong).sum()))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'review.csv',index=False)
    print(result.to_string(index=False))

def evaluate():
    setup()
    df = pd.read_csv(OUT/'audit.csv')
    threshold = fit_threshold(df)
    test = df[df.split=='test'].reset_index(drop=True)
    x,y_tensor = arrays(test)
    y = y_tensor.numpy()
    all_pred, summary, details = {}, [], []
    for name in ORDER:
        h = pd.read_csv(OUT/f'{name}_history.csv')
        best = h.loc[h.macro_f1.idxmax()]
        if name in ['cnn','vit']:
            net = compact() if name=='cnn' else TinyViT()
            net.load_state_dict(torch.load(OUT/f'{name}.pt',map_location='cpu',weights_only=True))
            probs = infer(net.to(DEVICE),x,torch.arange(len(x)))
            params = sum(p.numel() for p in net.parameters())
        else:
            probs, raw = predict_probe(name,x)
            params = (raw.shape[1]+1)*6
            if name=='transfer':
                np.save(OUT/'test_features.npy',raw.astype('float32'))
        assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
        pred = probs.argmax(1)
        all_pred[name]=pred
        table = test[['file','label']].copy()
        table['prediction'] = np.array(NAMES)[pred]
        table[NAMES] = probs
        table.to_csv(OUT/f'{name}_predictions.csv',index=False)
        if name=='transfer':
            review_table(table,threshold)
        cm = confusion_matrix(y,pred)
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(OUT/f'{name}_confusion.csv')
        pr,rc,f1,n = precision_recall_fscore_support(y,pred,zero_division=0)
        for k,label in enumerate(NAMES):
            details.append(dict(model=name,label=label,precision=pr[k],recall=rc[k],f1=f1[k],n=n[k]))
        row = dict(model=name,selection=('epoch %d'%best.epoch if 'epoch' in h else 'C=%g'%best.C),
                   trainable=params,seconds=h.seconds.iloc[-1],val_f1=best.macro_f1,
                   **metrics(y,probs),correct=int((y==pred).sum()))
        summary.append(row)
        print(row,flush=True)
    paired(y,all_pred)
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(details).to_csv(OUT/'class_metrics.csv',index=False)

if __name__ == '__main__':
    evaluate()