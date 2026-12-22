"""Frozen DINOv2 ViT-S/14. Validation chooses token pooling and regularization."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import timm
from timm.models.vision_transformer import checkpoint_filter_fn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from scipy.special import softmax
from data import NAMES, ROOT, SEED, OUT
from train import metrics
from models import MEAN, STD

URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'
DIGEST = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
SIZE = 224
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = torch.float16 if DEVICE == 'cuda' else torch.bfloat16
BATCH = 32

def encoder():
    path = Path(torch.hub.get_dir())/'checkpoints'/URL.rsplit('/',1)[1]
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        torch.hub.download_url_to_file(URL,str(path),hash_prefix=DIGEST,progress=False)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Unexpected DINOv2 weights')
    weights = torch.load(path, weights_only=True,map_location='cpu')
    model = timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,
                              img_size=SIZE,num_classes=0)
    model.load_state_dict(checkpoint_filter_fn(weights,model),strict=True)
    return model.eval().requires_grad_(False).to(DEVICE)

def transform(image):
    src = image.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BICUBIC)
    return np.asarray(src,dtype=np.uint8)

def features(model,images):
    x = torch.from_numpy(np.stack(images)).float().div_(255).sub_(MEAN).div_(STD)
    x = x.permute(0,3,1,2).contiguous().to(DEVICE)
    t = model.forward_features(x).float()
    return torch.cat([t[:,0],t[:,1:].mean(dim=1)],dim=1).cpu().numpy()

def encode(frame,model):
    start = time.perf_counter()
    parts = []
    with torch.inference_mode(), torch.autocast(DEVICE,dtype=AMP):
        for i in range(0,len(frame),BATCH):
            images = []
            for fn in frame.file.iloc[i:i+BATCH]:
                with Image.open(ROOT/fn) as src:
                    images.append(transform(src))
            parts.append(features(model,images))
            if i%(BATCH*25)==0:
                print(i+len(images),'/',len(frame),'elapsed',round(time.perf_counter()-start,1),flush=True)
    return np.concatenate(parts)

def pool(raw,key):
    return {'cls':raw[:,:384], 'mean':raw[:,384:], 'both':raw}[key]

def apply_head(raw,h):
    assert list(h['classes']) == NAMES
    x = (pool(raw,str(h['pool']))-h['mean'])/h['scale']
    return softmax(x@h['coef'].T+h['intercept'],axis=1)

def predict(frame,raw,head,split):
    probs = apply_head(raw,head)
    t = frame[['file','label']].copy()
    t['prediction'] = np.array(NAMES)[probs.argmax(1)]
    t[NAMES]=probs
    t.to_csv(OUT/f'dino_{split}.csv',index=False)
    y = np.array([NAMES.index(k) for k in frame.label])
    return dict(**metrics(y,probs),correct=int((probs.argmax(1)==y).sum()))

def fit(frame,raw):
    tr = frame.split.eq('train').to_numpy()
    va = ~tr
    y = np.array([NAMES.index(n) for n in frame.label])
    best,history = -1.,[]
    for key in ['cls','mean','both']:
        z = pool(raw.astype('float64'),key)
        scaler = StandardScaler().fit(z[tr])
        x = scaler.transform(z)
        for c in [.0001,.001,.01,.1,1.0]:
            clf = LogisticRegression(C=c,solver='lbfgs',max_iter=3000,tol=1e-5)
            with threadpool_limits(limits=1,user_api='blas'):
                clf.fit(x[tr],y[tr])
            assert clf.n_iter_[0] < 3000
            scores=metrics(y[va],clf.predict_proba(x[va]))
            row=dict(pool=key,C=c,iterations=int(clf.n_iter_[0]),**scores)
            history.append(row)
            print(row,flush=True)
            if scores['macro_f1']>best:
                best = scores['macro_f1']
                np.savez(OUT/'dino.npz',mean=scaler.mean_,scale=scaler.scale_,coef=clf.coef_,
                         intercept=clf.intercept_,classes=NAMES,pool=key,C=c)
    pd.DataFrame(history).to_csv(OUT/'dino_history.csv',index=False)
    return best

def run_dino():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    df = pd.read_csv(OUT/'audit.csv')
    dev = df[df.split.isin(['train','validation'])].reset_index(drop=True)
    test = df[df.split=='test'].reset_index(drop=True)
    assert len(dev)==14006 and len(test)==3000
    start=time.perf_counter()
    model=encoder()
    print('DINOv2',SIZE,DEVICE,AMP,timm.__version__,flush=True)
    raw = encode(dev,model)
    best = fit(dev,raw)
    va=dev.split.eq('validation').to_numpy()
    with np.load(OUT/'dino.npz') as head:
        val=predict(dev[va],raw[va],head,'val')
        assert abs(val['macro_f1']-best)<1e-8
        print('Validation choice',head['pool'],head['C'],val,flush=True)
        elapsed=time.perf_counter()-start
        test_x=encode(test,model)
        np.save(OUT/'dino_test_features.npy',test_x)
        scores=predict(test,test_x,head,'predictions')
        row=dict(model='dino',selection=f"{head['pool']} C={head['C']}",trainable=head['coef'].size+6,
                 seconds=elapsed,val_f1=best,**scores)
        pd.DataFrame([row]).to_csv(OUT/'summary_dino.csv',index=False)
        (OUT/'dino_platform.json').write_text(json.dumps(dict(device=DEVICE,autocast=str(AMP),
            torch=torch.__version__,timm=timm.__version__,size=SIZE,total_seconds=time.perf_counter()-start),indent=2))
        print(row,flush=True)
if __name__=='__main__':
    run_dino()