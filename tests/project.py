import numpy as np

# Separable projection for only the outputs used by the classifiers.
# NumPy irfftn on (3,2,28,28) has output dimensions (3,2,28,54).
iy,ix=np.indices((28,28)).reshape(2,-1)
freq=np.arange(20)
phase=np.exp(2j*np.pi*(ix[:,None]*(freq//4)/54+iy[:,None]*(freq%4)/28))
phase*=np.where((ix==0)|(ix==27),1.,2.)[:,None]
projection=np.c_[phase.real,phase.imag].copy(order='C')
a,b=np.indices((3,2)).reshape(2,-1)
mix=np.exp(2j*np.pi*(np.outer(a,np.arange(6)%3)/3+np.outer(b,np.arange(6)//3)/2))/(3*2*28*54)
short=freq[(freq<16)&(freq%4<3)]
def project(batch,size=57):
    """The 57 numbers behind the 154-byte programs, the 96 behind Model Delta or the 120 behind Epsilon."""
    d=np.stack(np.gradient(batch.astype(float),axis=(1,2)),axis=1)
    dd=np.stack(np.gradient(d,axis=(1,2,3)),axis=1)
    f=(batch[:,None,None]*dd).reshape(-1,784)@projection
    out=(f[:,:20].reshape(-1,6,20).transpose(0,2,1)@mix.real-
         f[:,20:].reshape(-1,6,20).transpose(0,2,1)@mix.imag)
    if size>57:return out.reshape(-1,120)[:,:size].copy()
    return out[:,short].reshape(len(batch),-1)[:,:57].copy()
