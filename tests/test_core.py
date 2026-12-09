import numpy as np, torch, pytest
from qsecure.core import Protection, Quantum, distances, metrics

def test_hash():
    p=Protection(bytes(32)); b=np.random.default_rng(1).integers(0,2,(20,128),dtype=np.uint8); c=p.codes(b); assert np.array_equal(distances(c[0],c),(b[0]!=b).sum(1))
def test_aes():
    p=Protection(bytes(32)); a=p.seal(b'hello'); assert p.open(a)==b'hello'; assert a!=p.seal(b'hello')
    with pytest.raises(Exception): p.open(a[:-1]+bytes([a[-1]^1]))
def test_quantum():
    q=Quantum(8); x=torch.randn(3,8,requires_grad=True); y=q(x); assert y.shape==(3,4); assert y.abs().max()<=1.00001; y.sum().backward(); assert x.grad.abs().sum()>0 and q.theta.grad.abs().sum()>0
