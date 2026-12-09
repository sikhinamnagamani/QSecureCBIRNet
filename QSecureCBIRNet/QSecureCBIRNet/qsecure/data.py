import csv, pathlib, numpy as np, torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

def prepare(root,kind,out):
    root=pathlib.Path(root); rows=[]
    if kind=='caltech101':
        for p in sorted(root.rglob('*')):
            if p.suffix.lower() in ('.jpg','.jpeg','.png') and p.parent.name!='BACKGROUND_Google': rows.append((str(p.resolve()),p.parent.name,str(p.resolve())))
    elif kind=='chestxray14':
        paths={p.name:str(p.resolve()) for p in root.rglob('*.png')}
        with next(root.rglob('Data_Entry_2017*.csv')).open() as f:
            for r in csv.DictReader(f):
                if r['Image Index'] in paths: rows.append((paths[r['Image Index']],r['Finding Labels'],r['Patient ID']))
    else:
        # Official annotation files: one image number per line, one file per concept.
        tags={}
        for p in sorted(root.rglob('*.txt')):
            if 'annotations' not in str(p.parent).lower() or p.stem.endswith('_r1'): continue
            try: ids=[int(x.strip()) for x in p.read_text().splitlines() if x.strip()]
            except (ValueError,UnicodeError): continue
            for i in ids: tags.setdefault(i,[]).append(p.stem)
        for p in sorted(root.rglob('im*.jpg')):
            try: i=int(p.stem[2:])
            except ValueError: continue
            if i in tags: rows.append((str(p.resolve()),'|'.join(tags[i]),str(i)))
    if not rows: raise ValueError('No labelled images found; check dataset layout')
    groups=sorted(set(r[2] for r in rows)); rng=np.random.default_rng(42); rng.shuffle(groups)
    # Stratify image datasets by first label where feasible.
    if kind!='chestxray14':
        labels={r[2]:r[1].split('|')[0] for r in rows}
        try:
            train,rest=train_test_split(groups,test_size=.3,random_state=42,stratify=[labels[g] for g in groups]); val,rest=train_test_split(rest,test_size=2/3,random_state=42,stratify=[labels[g] for g in rest]); query,gallery=train_test_split(rest,test_size=.5,random_state=42,stratify=[labels[g] for g in rest]); parts=[train,val,query,gallery]
        except ValueError: parts=np.split(groups,[int(.7*len(groups)),int(.8*len(groups)),int(.9*len(groups))])
    else: parts=np.split(groups,[int(.7*len(groups)),int(.8*len(groups)),int(.9*len(groups))])
    lookup={g:s for s,part in zip(['train','val','query','gallery'],parts) for g in part}
    with open(out,'w',newline='') as f:
        w=csv.writer(f); w.writerow(['path','labels','group','split']); w.writerows([(*r,lookup[r[2]]) for r in rows])

class Images(Dataset):
    def __init__(self,manifest,split,size=224,synthetic=False):
        self.size=size; self.synthetic=synthetic; self.split=split
        if synthetic: self.rows=list(range(24 if split=='train' else 12)); self.classes=list(range(3)); return
        with open(manifest) as f: rows=list(csv.DictReader(f))
        self.classes=sorted({l for r in rows for l in r['labels'].split('|')}); self.rows=[r for r in rows if r['split']==split]
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        if self.synthetic:
            c=i%3; rng=np.random.default_rng(i+100*['train','val','query','gallery'].index(self.split)); x=rng.normal(.2,.08,(3,self.size,self.size)).astype('float32'); x[c]+=.6; labels=[c]; name=f'{self.split}-{i}'
        else:
            r=self.rows[i]; name=r['path']; x=np.asarray(Image.open(name).convert('RGB').resize((self.size,self.size)),dtype='float32').transpose(2,0,1)/255; labels=[self.classes.index(l) for l in r['labels'].split('|')]
        s=int(x.mean()> .4); x=torch.tensor(x)*2-1
        if self.split=='train' and torch.rand(())<.5: x=x.flip(-1)
        y=torch.zeros(len(self.classes)); y[labels]=1; return x,y,s,name
