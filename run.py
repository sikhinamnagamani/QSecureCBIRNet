import argparse, pathlib, json, io, time, os, secrets, hashlib
import numpy as np, torch
from torch.utils.data import DataLoader
from qsecure.core import Model, Protection, loss, metrics, distances
from qsecure.data import Images,prepare

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['prepare','train','index','evaluate','retrieve','demo']); p.add_argument('--root'); p.add_argument('--dataset',default='caltech101'); p.add_argument('--manifest',default='manifest.csv'); p.add_argument('--out',default='runs/demo'); p.add_argument('--seed',type=int,default=0); p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch',type=int,default=32); p.add_argument('--tiny',action='store_true'); p.add_argument('--synthetic',action='store_true'); p.add_argument('--no-pretrained',action='store_true'); p.add_argument('--no-quantum',action='store_true'); p.add_argument('--no-attention',action='store_true'); p.add_argument('--no-protection',action='store_true'); p.add_argument('--backend',default='torch',choices=['torch','pennylane']); p.add_argument('--shots',type=int,default=0); p.add_argument('--query'); p.add_argument('--token'); p.add_argument('--nonce'); p.add_argument('--timestamp',type=float); a=p.parse_args()
    if a.action=='prepare': prepare(a.root,a.dataset,a.manifest); return
    if a.action=='demo': a.tiny=a.synthetic=True; a.epochs=2; a.batch=8
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(min(4,torch.get_num_threads())); device='cuda' if torch.cuda.is_available() else 'cpu'; out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True); keypath=out/'master.key'
    if not keypath.exists():
        fd=os.open(keypath,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600); os.write(fd,secrets.token_bytes(32)); os.close(fd)
    prot=Protection(keypath.read_bytes()); cfg=dict(tiny=a.tiny,pretrained=not a.no_pretrained and not a.tiny,quantum=not a.no_quantum,attention=not a.no_attention,backend=a.backend,shots=a.shots)
    if a.action not in ('train','demo'):
        ck=torch.load(out/'model.pt',map_location=device,weights_only=True); cfg=ck['config']; cfg['pretrained']=False; a.no_protection=ck['no_protection']; a.synthetic=ck['synthetic']; a.tiny=cfg['tiny']
    model=Model(**cfg).to(device)
    if a.action not in ('train','demo'): model.load_state_dict(ck['state'])
    def loader(s): return DataLoader(Images(a.manifest,s,32 if a.tiny else 224,a.synthetic),batch_size=a.batch,shuffle=s=='train')
    def transform(x): return x if a.no_protection else prot.image(x)
    @torch.no_grad()
    def encode(s):
        model.eval(); codes=[]; ys=[]; names=[]
        for x,y,_,n in loader(s):
            _,h=model(transform(x.to(device))); b=(h.cpu().numpy()>=0).astype('uint8'); codes.append(np.packbits(b,axis=-1) if a.no_protection else prot.codes(b)); ys.append(y.numpy()); names.extend(n)
        return np.concatenate(codes),np.concatenate(ys),np.array(names)
    if a.action in ('train','demo'):
        qp=list(model.vqc.theta.reshape(-1)) if False else [model.vqc.theta]; opt=torch.optim.Adam([{'params':[v for v in model.parameters() if v is not model.vqc.theta],'lr':1e-4},{'params':qp,'lr':.01}],weight_decay=1e-4); best=-1; stale=0; history=[]
        for epoch in range(a.epochs):
            model.train(); ls=[]
            for x,y,s,_ in loader('train'):
                opt.zero_grad(); z,h=model(transform(x.to(device))); l=loss(model,z,h,y.to(device),s.to(device)); l.backward(); opt.step(); ls.append(l.item())
            v,y,_=encode('val'); mid=len(v)//2; score=metrics(v[:mid],v[mid:],y[:mid],y[mid:])['mAP']; history.append({'epoch':epoch+1,'loss':float(np.mean(ls)),'val_mAP':score}); print(history[-1],flush=True)
            if score>best: best=score; stale=0; torch.save(dict(state=model.state_dict(),config=cfg,no_protection=a.no_protection,synthetic=a.synthetic),out/'model.pt')
            else: stale+=1
            if stale>=10: break
        (out/'history.json').write_text(json.dumps(history)); model.load_state_dict(torch.load(out/'model.pt',weights_only=True,map_location=device)['state'])
    if a.action in ('index','demo'):
        g,y,n=encode('gallery'); buf=io.BytesIO(); np.savez_compressed(buf,codes=g,labels=y,names=n); (out/'index.aes').write_bytes(prot.seal(buf.getvalue())); print('Index bytes:',(out/'index.aes').stat().st_size)
    if a.action in ('evaluate','demo','retrieve'):
        with np.load(io.BytesIO(prot.open((out/'index.aes').read_bytes())),allow_pickle=False) as data: g,y,n=[data[k] for k in ('codes','labels','names')]
        if a.action=='retrieve':
            from PIL import Image
            user=prot.verify(a.token); now=time.time()
            if not a.nonce or a.timestamp is None or abs(now-a.timestamp)>60: raise PermissionError('invalid request freshness')
            import sqlite3
            with sqlite3.connect(out/'replay.db') as db:
                db.execute('CREATE TABLE IF NOT EXISTS nonces (nonce TEXT PRIMARY KEY)'); db.execute('INSERT INTO nonces VALUES (?)',(a.nonce,))
            x=torch.tensor(np.asarray(Image.open(a.query).convert('RGB').resize((32 if a.tiny else 224,)*2),dtype='float32').transpose(2,0,1)/127.5-1)[None].to(device); model.eval()
            with torch.no_grad(): _,h=model(transform(x))
            b=(h.cpu().numpy()>=0).astype('uint8'); q=np.packbits(b,axis=-1) if a.no_protection else prot.codes(b); ids=np.argsort(distances(q,g))[:10]; result=n[ids].tolist(); log=out/'audit.jsonl'; prev=hashlib.sha256(log.read_bytes()).hexdigest() if log.exists() else ''; record=json.dumps(dict(user=user,time=now,nonce=a.nonce,previous=prev,results=result));
            with log.open('a') as f: f.write(record+'\n')
            print(result)
        else:
            q,yq,_=encode('query'); r=metrics(q,g,yq,y); (out/'metrics.json').write_text(json.dumps(r,indent=2)); print(r)
if __name__=='__main__': main()
