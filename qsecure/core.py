import os, hashlib, hmac, time, json, io
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

class Protection:
    def __init__(self,key):
        if len(key)!=32: raise ValueError('32-byte key required')
        self.key=key
    def sub(self,name):
        return HKDF(algorithm=hashes.SHA256(),length=32,salt=None,info=name.encode()).derive(self.key)
    def rng(self,name): return np.random.default_rng(int.from_bytes(self.sub(name),'big'))
    def image(self,x):
        b,c,h,w=x.shape; p=16
        a=x.reshape(b,c,h//p,p,w//p,p).permute(0,2,4,1,3,5).reshape(b,-1,c,p*p)
        a=a[:,self.rng('patch').permutation(a.shape[1])][:,:,:,self.rng('pixel').permutation(p*p)]
        mask=torch.as_tensor(self.rng('invert').integers(0,2,size=(1,a.shape[1],c,p*p)),device=x.device).bool()
        a=torch.where(mask,-a,a)
        return a.reshape(b,h//p,w//p,c,p,p).permute(0,3,1,4,2,5).reshape(b,c,h,w)
    def codes(self,b):
        k=b.shape[-1]; return np.packbits(b[...,self.rng('bits').permutation(k)] ^ self.rng('xor').integers(0,2,k,dtype=np.uint8),axis=-1)
    def embedding(self,z):
        q,_=np.linalg.qr(self.rng('orthogonal').normal(size=(z.shape[-1],z.shape[-1]))); return z@q
    def seal(self,data,aad=b'index'):
        n=os.urandom(12); return n+AESGCM(self.sub('storage')).encrypt(n,data,aad)
    def open(self,data,aad=b'index'): return AESGCM(self.sub('storage')).decrypt(data[:12],data[12:],aad)
    def token(self,user,expiry):
        s=json.dumps([user,expiry],separators=(',',':')); return s+'.'+hmac.new(self.sub('auth'),s.encode(),'sha256').hexdigest()
    def verify(self,token):
        s,sig=token.rsplit('.',1); user,expiry=json.loads(s)
        if not hmac.compare_digest(sig,hmac.new(self.sub('auth'),s.encode(),'sha256').hexdigest()) or expiry<time.time(): raise PermissionError('invalid token')
        return user

class Quantum(nn.Module):
    def __init__(self,d,backend='torch',shots=0):
        super().__init__(); self.project=nn.Linear(d,16); self.theta=nn.Parameter(torch.randn(2,4,2)*.1); self.backend=backend; self.shots=shots
        if backend=='pennylane':
            import pennylane as qml
            dev=qml.device('default.qubit',wires=4,shots=shots or None)
            @qml.qnode(dev,interface='torch',diff_method='parameter-shift' if shots else 'backprop')
            def circuit(a,t):
                qml.AmplitudeEmbedding(a,wires=range(4),normalize=True)
                for l in range(2):
                    for j in range(4): qml.RY(t[l,j,0],j); qml.RZ(t[l,j,1],j)
                    for j in range(4): qml.CNOT(wires=[j,(j+1)%4])
                return [qml.expval(qml.PauliZ(j)) for j in range(4)]
            self.circuit=circuit
    def forward(self,x):
        a=F.normalize(self.project(x).float(),dim=-1)
        if self.backend=='pennylane': return torch.stack([torch.stack(self.circuit(v,self.theta)).to(x) for v in a])
        s=a.to(torch.complex64).reshape(-1,2,2,2,2)
        for l in range(2):
            for j in range(4):
                y,z=self.theta[l,j]; c=torch.cos(y/2); t=torch.sin(y/2); e=torch.exp(-.5j*z)
                g=torch.stack([c*e,-t*e,t*e.conj(),c*e.conj()]).reshape(2,2)
                s=(s.movedim(j+1,-1)@g.T).movedim(-1,j+1)
            for j in range(4):
                ids=torch.arange(16,device=x.device); ids=ids ^ (((ids>>(3-j))&1)<<(3-(j+1)%4)); s=s.reshape(-1,16)[:,ids].reshape(-1,2,2,2,2)
        p=s.reshape(-1,16).abs().square(); ids=torch.arange(16,device=x.device)
        return torch.stack([(p*(1-2*((ids>>(3-j))&1))).sum(-1) for j in range(4)],-1)

class Model(nn.Module):
    def __init__(self,tiny=False,pretrained=True,quantum=True,attention=True,backend='torch',shots=0,bits=128,gamma=.5):
        super().__init__(); self.tiny=tiny; self.quantum=quantum; self.attention=attention; self.gamma=gamma; d=64 if tiny else 768
        if tiny: self.encoder=nn.Conv2d(3,d,16,16); self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d,4,128,batch_first=True) for _ in range(4)])
        else:
            import timm
            self.encoder=timm.create_model('vit_base_patch16_224.augreg_in21k',pretrained=pretrained,num_classes=0); self.blocks=self.encoder.blocks
        self.scale=nn.Parameter(torch.zeros(4)); self.channel=nn.Sequential(nn.Linear(d,max(1,d//16)),nn.ReLU(),nn.Linear(max(1,d//16),d),nn.Sigmoid()); self.spatial=nn.Linear(d,1); self.refine=nn.Sequential(nn.Linear(d,d),nn.LayerNorm(d),nn.GELU()); self.vqc=Quantum(d,backend,shots); self.qout=nn.Linear(4,d); self.fuse=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(.1)); self.hash=nn.Linear(d,bits); self.privacy=nn.Linear(d,2)
    def forward(self,x):
        if self.tiny: t=self.encoder(x).flatten(2).transpose(1,2); layers=range(4)
        else: t=self.encoder._pos_embed(self.encoder.patch_embed(x)); layers=[2,5,8,11]
        a=[]
        for i,block in enumerate(self.blocks):
            t=block(t)
            if i in layers: a.append(t if self.tiny else t[:,1:])
        t=sum(w*v for w,v in zip(self.scale.softmax(0),a)) if self.attention else a[-1]
        if self.attention: t=t*self.channel(t.mean(1))[:,None,:]; t=t*self.spatial(t).sigmoid()
        f=F.normalize(self.refine(t.mean(1)),dim=-1); z=f
        if self.quantum: z=self.gamma*f+(1-self.gamma)*self.qout(self.vqc(f))
        z=F.normalize(self.fuse(z),dim=-1); return z,self.hash(z).tanh()

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x): return x.view_as(x)
    @staticmethod
    def backward(ctx,g): return -g

def loss(model,z,h,y,sensitive):
    rel=(y@y.T)>0; eye=torch.eye(len(y),device=y.device,dtype=torch.bool); pos=rel&~eye; neg=~rel&~eye
    d=torch.cdist(z,z); valid=pos.any(1)&neg.any(1)
    rank=F.relu(d.masked_fill(~pos,0).max(1).values-d.masked_fill(~neg,1e6).min(1).values+.5)[valid].mean() if valid.any() else z.sum()*0
    quant=(h.abs()-1).square().mean(); sim=((h@h.T/h.shape[1]-rel.float()*2+1).square())[~eye].mean() if len(y)>1 else quant*0
    sec=F.cross_entropy(model.privacy(Reverse.apply(z)),sensitive); return rank+.5*quant+.5*sim+.1*sec

def distances(q,g):
    lut=np.array([i.bit_count() for i in range(256)]); return lut[np.bitwise_xor(q,g)].sum(-1)
def metrics(q,g,yq,yg,ks=(1,5,10,20,50)):
    rows=[]
    for code,y in zip(q,yq):
        order=np.argsort(distances(code,g),kind='stable'); r=(yg[order]@y)>0; total=r.sum(); ap=(np.cumsum(r)/np.arange(1,len(r)+1)*r).sum()/max(1,total); row={'mAP':ap}
        for k in ks:
            n=min(k,len(r)); p=r[:n].sum()/n; rec=r[:n].sum()/max(1,total); row.update({f'P@{k}':p,f'R@{k}':rec,f'F1@{k}':2*p*rec/max(1e-12,p+rec)})
        rows.append(row)
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
