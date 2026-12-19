"""Rebuild the report exhibits directly from predictions and training logs."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from data import NAMES, OUT, ROOT

FIG = OUT/'figures'
INK,TEAL,ORANGE = '#142F45','#006C70','#BD521F'
PALETTE=['#B23962','#00724B','#379DCE','#7853A3','#133D6C','#DB831B']

def save(fig, name):
    fig.savefig(FIG/(name+'.png'), dpi=210, bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

def curves():
    fig,ax=plt.subplots(1,2,figsize=(10,3.35),layout='constrained')
    for axis,model,title in zip(ax,['cnn','vit'],['Compact CNN','Tiny ViT']):
        h=pd.read_csv(OUT/f'{model}_history.csv')
        axis.plot(h.epoch,h.train_loss,color=TEAL,label='Training',lw=2.3)
        axis.plot(h.epoch,h.loss,color=ORANGE,label='Validation',lw=2.3,marker='o',ms=4)
        ix=h.macro_f1.idxmax()
        axis.scatter(h.epoch[ix],h.loss[ix],s=115,facecolor='none',edgecolor=INK,lw=1.6,zorder=3,
                     label='Selected by macro-F1')
        axis.set(xticks=[1,3,6,9,12],xlabel='Epoch',ylim=(0,1.65))
        axis.set_title(title,loc='left',fontweight='bold')
        axis.grid(axis='y',color='#DDE4E7')
        axis.spines[['top','right']].set_visible(False)
        axis.legend(frameon=False,loc='upper right',fontsize=9)
    ax[0].set_ylabel('Cross-entropy')
    save(fig,'learning')

def confusion():
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('teal',['#F4F7F9','#9BCACA','#00485A'])
    for a,model,title in zip(axes,['cnn','transfer'],['Compact CNN','ImageNet ResNet-18']):
        m=pd.read_csv(OUT/f'{model}_confusion.csv',index_col=0).values
        frac=m/m.sum(1,keepdims=True)
        a.imshow(frac,cmap=cmap,vmin=0,vmax=1)
        for i,j in np.ndindex(m.shape):
            c='white' if frac[i,j]>.57 else (ORANGE if frac[i,j]>.05 else INK)
            a.text(j,i,str(m[i,j]),ha='center',va='center',color=c,fontsize=12,
                   fontweight='bold' if frac[i,j]>.05 else 'normal')
        a.set_xticks(range(6),NAMES,rotation=35,ha='right')
        a.set_yticks(range(6),NAMES)
        a.set_title(title,fontweight='bold',pad=10)
        a.tick_params(length=0)
        a.spines[:].set_visible(False)
        a.set_aspect('auto')
    save(fig,'confusion')

def plot_map():
    df=pd.read_csv(OUT/'tsne.csv')
    fig,a=plt.subplots(figsize=(9,4.25),layout='constrained')
    for name,color,marker in zip(NAMES,PALETTE,['o','^','s','D','v','P']):
        k=df[df.label==name]
        a.scatter(k.x,k.y,label=name,s=19,c=color,marker=marker,edgecolor='white',linewidth=.25,alpha=.86)
    a.legend(frameon=False,bbox_to_anchor=(1,.5),loc='center left',markerscale=2,fontsize=12)
    a.set_axis_off()
    save(fig,'tsne')

def photos():
    t=pd.read_csv(OUT/'transfer_predictions.csv')
    # Show the most confident transfer errors in four prescribed directions.
    pairs=[('glacier','mountain'),('mountain','glacier'),('buildings','street'),('street','buildings')]
    fig,axes=plt.subplots(1,4,figsize=(10,3),layout='constrained')
    for ax,(actual,guess) in zip(axes,pairs):
        q=t[(t.label==actual)&(t.prediction==guess)]
        if len(q):
            row=q.loc[q[guess].idxmax()]
            with Image.open(ROOT/row.file) as im:
                ax.imshow(im)
            ax.set_title(f'{actual} → {guess}',fontsize=11,fontweight='bold')
            ax.set_xlabel(f"{row.file.split('/')[-1]}   {row[guess]:.1%}",fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    save(fig,'errors')

def make_figures():
    FIG.mkdir(exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
                         'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK}):
        curves()
        confusion()
        plot_map()
        photos()

if __name__ == '__main__':
    make_figures()
