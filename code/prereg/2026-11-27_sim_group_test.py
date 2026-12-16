import numpy as np, sys, statistics as st, math
def run(U,r,d,s,mode,rng,budget=300000):
    H=U*r; perm=rng.permutation(H); group=np.empty(H,int); group[perm]=np.repeat(np.arange(U),r)
    removed=set(range(d)); located=set(); pool=set(range(H)); n=[1]
    def covered(S):
        n[0]+=1
        cnt={}
        for u in S: cnt[group[u]]=cnt.get(group[u],0)+1
        return {w for w,c in cnt.items() if c==r}
    def locate(w,sample,portion):
        if len(portion)==1: return list(portion)
        m=len(portion)//2; out=[]
        for half in (portion[:m],portion[m:]):
            hs=set(half); rem=[u for u in sample if u not in hs]
            if w not in covered(rem): out+=locate(w,sample,half)
        return out
    cloc=2*r*math.log2(max(2,s/r))+2
    while not removed<=located and n[0]<budget:
        P=sorted(pool); S=list(rng.choice(P,size=min(s,len(P)),replace=False))
        cov=covered(S)
        for w in sorted(cov-located):
            if w in removed: do=True
            elif mode=="all": do=True
            elif mode=="none": do=False
            else:
                npool=len(pool); dl=len(removed-located)
                T=math.comb(npool,r)/math.comb(min(s,npool),r)
                save=T*(1-(1-r/npool)**r)*sum(1/i for i in range(1,dl+1))
                do=save>cloc
            if do:
                units=locate(w,S,S); pool-=set(units); located.add(w)
    return n[0]+1
U,r,s=map(int,sys.argv[1:4]); d=s//r; N=int(sys.argv[4]) if len(sys.argv)>4 else 30
rng=np.random.default_rng(1)
res={m:[run(U,r,d,s,m,rng) for _ in range(N)] for m in ("none","all","rule")}
print(f"U={U} r={r} s={s}: "+"  ".join(f"{m} {st.median(v):.0f}" for m,v in res.items()))
