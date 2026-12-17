"""Train v4: bigger net 784-256-128-11, Adam, stronger augmentation,
demo-pipeline junk ~13%, label smoothing, 30 epochs cosine decay.
Candidate only; gates digit>=98.6 junk>=98 wrong-reject<=0.3"""
import json, os, numpy as np
from neural_network import NeuralNetwork
from train import augment_batch, load_mnist
from train_v5 import FAMILIES, gen
from train_v6 import fam_partial_varied
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE); JUNK=10

def thicken(x,rng):
    imgs=x.reshape(-1,28,28); out=imgs.copy()
    # random dilation/erosion via neighbour max/min for stroke-width variety
    pad=np.pad(imgs,((0,0),(1,1),(1,1)))
    dil=np.maximum.reduce([pad[:,i:i+28,j:j+28] for i in range(2) for j in range(2)])
    ero=np.minimum.reduce([pad[:,i:i+28,j:j+28] for i in range(2) for j in range(2)])
    m=rng.random(len(x))
    out=np.where((m<0.25)[:,None,None],dil,out)
    out=np.where(((m>=0.25)&(m<0.45))[:,None,None],ero,out)
    return out.reshape(-1,784).astype(np.float32)

def train_adam(net,x,y,xv,yv,epochs=12,bs=256,lr=0.002):
    rng=np.random.default_rng(3); n=len(x)
    Y=np.eye(11)[y]*0.95+0.05/11
    m=[np.zeros_like(w) for w in net.weights]+[np.zeros_like(b) for b in net.biases]
    v=[np.zeros_like(a) for a in m]; t=0
    for ep in range(epochs):
        cur=lr*(0.5*(1+np.cos(np.pi*ep/epochs)))+lr*0.02
        order=rng.permutation(n); xs,ys=x[order],Y[order]
        for s in range(0,n,bs):
            t+=1; _,cache=net.forward(xs[s:s+bs]); gw,gb=net.backward(cache,ys[s:s+bs])
            grads=gw+gb; params=net.weights+net.biases
            for i in range(len(params)):
                g=grads[i]+(1e-5*params[i] if i<len(net.weights) else 0)
                m[i]=0.9*m[i]+0.1*g; v[i]=0.999*v[i]+0.001*g*g
                params[i]-=cur*(m[i]/(1-0.9**t))/(np.sqrt(v[i]/(1-0.999**t))+1e-8)
        va=float(np.mean(net.predict(xv)==yv)); net.save(os.path.join(ROOT,"docs","candidate_v4.npz")); print(f"epoch {ep+1}/{epochs} val={va:.4f} lr={cur:.5f}",flush=True)
    return va

def main():
    FAMILIES["partial"]=fam_partial_varied
    xtr,ytr,xte,yte=load_mnist(); xv,yv=xtr[-5000:],ytr[-5000:]; xf,yf=xtr[:-5000],ytr[:-5000]
    rng=np.random.default_rng(11); parts=[xf]; labels=[yf]
    for k in range(2):
        a,al=augment_batch(xf,yf,rng); parts.append(thicken(a,rng)); labels.append(al)
    xd=xf
    junk=np.concatenate([gen(name,int(20000/len(FAMILIES)),rng,xd) for name in FAMILIES])
    jy=np.full(len(junk),JUNK); ja,jal=augment_batch(junk,jy,rng)
    parts+=[junk,thicken(ja,rng)]; labels+=[jy,jal]
    X=np.concatenate(parts).astype(np.float32); Y=np.concatenate(labels)
    print("train",len(X),"junk share",float(np.mean(Y==JUNK)),flush=True)
    net=NeuralNetwork(layer_sizes=(784,256,128,11),seed=7)
    train_adam(net,X,Y,xv,yv)
    pred=net.predict(xte); acc=float(np.mean(pred==yte)); rej=float(np.mean(pred==JUNK))
    hold=np.concatenate([gen(name,500,np.random.default_rng(99),xd) for name in FAMILIES])
    jr=float(np.mean(net.predict(hold)==JUNK))
    print(f"FINAL acc={acc:.4f} wrong_reject={rej:.4f} junk_rej={jr:.4f}")
    for name in FAMILIES:
        p=gen(name,500,np.random.default_rng(100),xd); print(name,round(float(np.mean(net.predict(p)==JUNK))*100,1))
    net.save(os.path.join(ROOT,"docs","candidate_v4.npz"))
    json.dump({"weights":[w.tolist() for w in net.weights],"biases":[b.tolist() for b in net.biases],"test_accuracy":acc},open(os.path.join(ROOT,"docs","candidate_v4.json"),"w"))
    json.dump({"acc":acc,"junk_rej":jr,"wrong_reject":rej},open(os.path.join(ROOT,"docs","candidate_v4_metrics.json"),"w"),indent=2)
    print("GATES","PASS" if acc>=0.986 and jr>=0.98 and rej<=0.003 else "FAIL")
if __name__=="__main__": main()
