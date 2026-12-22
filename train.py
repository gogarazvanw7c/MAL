"""All training decisions use the development set only."""
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, log_loss
from threadpoolctl import threadpool_limits
from data import OUT, NAMES, audit, load_pixels
from models import setup, batch, compact, TinyViT, extract, BATCH, EPOCHS, DEVICE

def arrays(frame):
    x = torch.from_numpy(load_pixels(frame))
    y = torch.tensor([NAMES.index(v) for v in frame.label])
    return x,y

@torch.no_grad()
def infer(model,x,idx):
    model.eval()
    logits = torch.cat([model(batch(x,b)) for b in idx.split(BATCH)])
    return logits.softmax(1).cpu().numpy()

def metrics(y, probs):
    pred = probs.argmax(1)
    return dict(loss=log_loss(y,probs),accuracy=accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,average='macro'))

def train_neural(name, x, y, tr, va):
    setup()
    tic = time.perf_counter()
    model, lr = (compact(),.003) if name=='cnn' else (TinyViT(),.001)
    model = model.to(DEVICE)
    print(name,'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    history, best = [], -1.
    for epoch in range(1,EPOCHS+1):
        model.train()
        train_loss, right = 0., 0
        for b in tr[torch.randperm(len(tr))].split(BATCH):
            opt.zero_grad(set_to_none=True)
            logits = model(batch(x,b,augment=True))
            targets = y[b].to(DEVICE)
            loss = criterion(logits,targets)
            loss.backward()
            opt.step()
            train_loss += loss.item()*len(b)
            right += int((logits.argmax(1)==targets).sum())
        scores = metrics(y[va].numpy(),infer(model,x,va))
        row = dict(epoch=epoch,lr=opt.param_groups[0]['lr'],train_loss=train_loss/len(tr),
                   train_accuracy=right/len(tr),**scores,seconds=time.perf_counter()-tic)
        history.append(row)
        if scores['macro_f1']>best:
            best=scores['macro_f1']
            torch.save(model.state_dict(), OUT/f'{name}.pt')
        pd.DataFrame(history).to_csv(OUT/f'{name}_history.csv',index=False)
        print(name,epoch, 'val F1 %.5f elapsed %.1fs'%(scores['macro_f1'],row['seconds']),flush=True)
        schedule.step()

def train_probe(name,x,y,tr,va):
    tic = time.perf_counter()
    z = extract(name,x,torch.arange(len(x)))
    extraction = time.perf_counter()-tic
    print(name,'feature extraction',round(extraction,1),flush=True)
    scaler = StandardScaler().fit(z[tr.numpy()])
    z = scaler.transform(z)
    history, best = [], -1.
    for c in [.001,.01,.1,1.]:
        clf = LogisticRegression(C=c,solver='lbfgs',max_iter=3000,tol=1e-5)
        with threadpool_limits(limits=1,user_api='blas'):
            clf.fit(z[tr.numpy()],y[tr].numpy())
        scores = metrics(y[va].numpy(),clf.predict_proba(z[va.numpy()]))
        history.append(dict(C=c,**scores,iterations=clf.n_iter_[0],
                            extraction_seconds=extraction,seconds=time.perf_counter()-tic))
        if scores['macro_f1']>best:
            best=scores['macro_f1']
            np.savez(OUT/f'{name}.npz',mean=scaler.mean_,scale=scaler.scale_,coef=clf.coef_,
                     intercept=clf.intercept_,classes=NAMES)
        print(name,c, 'val F1 %.5f'%scores['macro_f1'],flush=True)
    pd.DataFrame(history).to_csv(OUT/f'{name}_history.csv',index=False)

def train_all():
    setup()
    frame = audit()
    dev = frame[frame.split!='test'].reset_index(drop=True)
    x,y = arrays(dev)
    tr,va = (torch.tensor(dev.index[dev.split==s].to_numpy()) for s in ('train','validation'))
    for name in ['rgb','transfer','random']:
        train_probe(name,x,y,tr,va)
    for name in ['cnn','vit']:
        train_neural(name,x,y,tr,va)

if __name__ == '__main__':
    train_all()