"""ResNet-18 with 224 px inputs. Freeze through layer4[0], cache once, then compare two heads."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import time
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from data import OUT, NAMES, SEED, ROOT
from models import MEAN, STD
from train import metrics

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH = 64
EPOCHS = 6

def setup224():
    torch.set_num_threads(min(5, os.cpu_count() or 1))
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

def parts():
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    prefix = nn.Sequential(*list(m.children())[:7], m.layer4[0]).requires_grad_(False)
    suffix = nn.Sequential(m.layer4[1], nn.AdaptiveAvgPool2d(1), nn.Flatten())
    for module in (prefix,suffix):
        module.eval().to(device=DEVICE,memory_format=torch.channels_last)
    return prefix,suffix

def prepare(image):
    return np.asarray(image.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))

def normalize(pixels):
    x = torch.from_numpy(pixels).to(DEVICE).float().div_(255)
    return x.sub_(MEAN.to(DEVICE)).div_(STD.to(DEVICE)).permute(0,3,1,2)

def maps(cache, ix):
    return torch.from_numpy(cache[ix]).to(DEVICE).permute(0,3,1,2)

@torch.no_grad()
def cache_features(frame, prefix, suffix, cache):
    """Use one unaugmented view. Retain the 7 by 7 map for last-block training."""
    start = time.perf_counter()
    z = []
    for lo in range(0,len(frame),BATCH):
        sl = slice(lo,min(lo+BATCH,len(frame)))
        images = []
        for rel in frame.file.iloc[sl]:
            with Image.open(ROOT / rel) as image:
                images.append(prepare(image))
        fmap = prefix(normalize(np.stack(images)))
        cache[sl] = fmap.permute(0,2,3,1).cpu().numpy()
        z.append(suffix(fmap).cpu().numpy())
        if lo % (BATCH*25)==0:
            print(f'224 px {lo+len(images)}/{len(frame)} after {time.perf_counter()-start:.1f}s',flush=True)
    return np.concatenate(z).astype('float64')

def data_split():
    audit = pd.read_csv(OUT/'audit.csv')
    dev = audit[audit.split.isin(['train','validation'])].reset_index(drop=True)
    test = audit[audit.split=='test'].reset_index(drop=True)
    tr,va = (np.flatnonzero(dev.split==k) for k in ('train','validation'))
    assert (len(tr),len(va),len(test))==(11204,2802,3000)
    assert len(set(dev.rgb_hash) | set(test.rgb_hash))==len(dev)+len(test)
    return dev,test,tr,va

def labels(df):
    return np.array([NAMES.index(v) for v in df.label],dtype=np.int64)

def export_scores(name,frame,probs,part):
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
    table = frame[['file','label']].copy()
    table['prediction'] = np.array(NAMES)[probs.argmax(1)]
    table[NAMES] = probs
    table.to_csv(OUT/f'{name}_{part}.csv',index=False)
    if part=='predictions':
        cm = confusion_matrix(labels(frame),probs.argmax(1),labels=np.arange(len(NAMES)))
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(OUT/f'{name}_confusion.csv')

def probe224(z,dev,tr,va,extraction):
    """Match the 96 px probe. Only the image resolution differs."""
    tic = time.perf_counter()
    y = labels(dev)
    scaler = StandardScaler().fit(z[tr])
    scaled = scaler.transform(z)
    history, best = [], -1.
    for c in [.001,.01,.1,1.]:
        clf = LogisticRegression(C=c,solver='lbfgs',max_iter=3000,tol=1e-5)
        with threadpool_limits(limits=1,user_api='blas'):
            clf.fit(scaled[tr],y[tr])
        p = clf.predict_proba(scaled[va])
        scores = metrics(y[va],p)
        history.append(dict(C=c,**scores,iterations=clf.n_iter_[0],
                            extraction_seconds=extraction,seconds=extraction+time.perf_counter()-tic))
        if scores['macro_f1']>best:
            best=scores['macro_f1']
            np.savez(OUT/'frozen224.npz',mean=scaler.mean_,scale=scaler.scale_,coef=clf.coef_,
                     intercept=clf.intercept_,classes=NAMES)
            export_scores('frozen224',dev.iloc[va],p,'val')
        print('frozen224',c,scores,flush=True)
    pd.DataFrame(history).to_csv(OUT/'frozen224_history.csv',index=False)
    return history[-1]['seconds']

def read_probe():
    with np.load(OUT/'frozen224.npz',allow_pickle=False) as fitted:
        assert list(fitted['classes'])==NAMES
        return {key:fitted[key] for key in ('mean','scale','coef','intercept')}

def apply_probe(z,h):
    return softmax(((z-h['mean'])/h['scale'])@h['coef'].T+h['intercept'],axis=1)

def make_tuned(suffix):
    """Fold the selected linear probe's standardization into a raw-feature linear layer."""
    h = read_probe()
    w = h['coef']/h['scale']
    b = h['intercept']-w@h['mean']
    head = nn.Linear(512,6)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(w))
        head.bias.copy_(torch.from_numpy(b))
    return nn.Sequential(suffix,nn.Dropout(.15),head).to(DEVICE)

def load_tuned(suffix):
    model = make_tuned(suffix)
    model.load_state_dict(torch.load(OUT/'tuned224.pt',map_location=DEVICE,weights_only=True))
    return model.eval()

@torch.no_grad()
def infer_tuned(model,cache,ix):
    model.eval()
    return torch.cat([model(maps(cache,ix[lo:lo+BATCH])).softmax(1).cpu()
                      for lo in range(0,len(ix),BATCH)]).numpy()

def fine_tune224(dev,cache,tr,va,suffix,shared_seconds):
    """Update only layer4[1] and the probe. BatchNorm statistics stay fixed."""
    tic = time.perf_counter()
    torch.manual_seed(SEED)
    model = make_tuned(suffix)
    y = torch.from_numpy(labels(dev)).to(DEVICE)
    optim = torch.optim.AdamW([{'params':model[0].parameters(),'lr':1e-4},
                               {'params':model[2].parameters(),'lr':3e-4}],weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss()
    cpu_flags = Path('/proc/cpuinfo')
    bf16 = (DEVICE.type=='cpu' and cpu_flags.exists() and
            'avx512_bf16' in cpu_flags.read_text(encoding='ascii',errors='ignore'))
    print('Fine-tuning',DEVICE,'CPU bfloat16 autocast',bf16,flush=True)
    history,best = [],-1.
    for epoch in range(1,EPOCHS+1):
        model.train()
        for layer in model.modules():
            if isinstance(layer,nn.BatchNorm2d):
                layer.eval()
        train_loss,correct = 0.,0
        order = tr[torch.randperm(len(tr)).numpy()]
        for lo in range(0,len(tr),128):
            ix = order[lo:lo+128]
            x = maps(cache,ix)
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cpu',dtype=torch.bfloat16,enabled=bf16):
                logits = model(x)
            loss = loss_fn(logits.float(),y[ix])
            loss.backward()
            optim.step()
            train_loss += loss.item()*len(ix)
            correct += int((logits.argmax(1)==y[ix]).sum())
        p = infer_tuned(model,cache,va)
        scores = metrics(y[va].cpu().numpy(),p)
        row = dict(epoch=epoch,lr=optim.param_groups[0]['lr'],head_lr=optim.param_groups[1]['lr'],
                   train_loss=train_loss/len(tr),train_accuracy=correct/len(tr),**scores,
                   device=DEVICE.type,cpu_bf16=bf16,shared_seconds=shared_seconds,
                   seconds=shared_seconds+time.perf_counter()-tic)
        history.append(row)
        if scores['macro_f1']>best:
            best=scores['macro_f1']
            torch.save(model.state_dict(),OUT/'tuned224.pt')
            export_scores('tuned224',dev.iloc[va],p,'val')
        pd.DataFrame(history).to_csv(OUT/'tuned224_history.csv',index=False)
        print('tuned224',row,flush=True)
        schedule.step()

def test224(test,prefix,cache):
    """Evaluate the two locked configurations once, sharing prefix computation."""
    _,suffix = parts()
    z = cache_features(test,prefix,suffix,cache)
    frozen_p = apply_probe(z,read_probe())
    model = load_tuned(suffix)
    tuned_p = infer_tuned(model,cache,np.arange(len(test)))
    trainable = sum(param.numel() for param in model.parameters())
    y = labels(test)
    rows = []
    for name,p,params in [('frozen224',frozen_p,3078),('tuned224',tuned_p,trainable)]:
        h = pd.read_csv(OUT/f'{name}_history.csv')
        best = h.loc[h.macro_f1.idxmax()]
        selected = 'epoch %d'%best.epoch if 'epoch' in h else 'C=%g'%best.C
        row = dict(model=name,selection=selected,trainable=params,seconds=h.seconds.iloc[-1],
                   val_f1=best.macro_f1,**metrics(y,p),correct=int((y==p.argmax(1)).sum()))
        export_scores(name,test,p,'predictions')
        rows.append(row)
        print(row,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'summary224.csv',index=False)

def load224(name='tuned224'):
    """Build a CPU or GPU model from the same weights and local checkpoints."""
    if name not in ('frozen224','tuned224'):
        raise ValueError('Choose frozen224 or tuned224.')
    prefix,suffix = parts()
    if name=='tuned224':
        return prefix,load_tuned(suffix),None
    return prefix,suffix,read_probe()

@torch.inference_mode()
def classify224(image,model):
    """Classify a PIL image. The dictionary is ordered by descending score."""
    prefix,tail,probe = model
    z = tail(prefix(normalize(prepare(image)[None].copy())))
    p = z.softmax(1).cpu().numpy() if probe is None else apply_probe(z.cpu().numpy(),probe)
    return {NAMES[i]:float(p[0,i]) for i in np.argsort(-p[0],kind='stable')}

def run224():
    """Requires an audited manifest in results/audit.csv, generated by data.py."""
    setup224()
    dev,test,tr,va = data_split()
    prefix,suffix = parts()
    with tempfile.TemporaryDirectory() as folder:
        cache = np.memmap(Path(folder)/'maps.f32',dtype=np.float32,mode='w+',shape=(len(dev),7,7,512))
        try:
            tic = time.perf_counter()
            z = cache_features(dev,prefix,suffix,cache)
            shared = probe224(z,dev,tr,va,time.perf_counter()-tic)
            fine_tune224(dev,cache,tr,va,suffix,shared)
            test224(test,prefix,cache)
        finally:
            del cache

if __name__=='__main__':
    run224()