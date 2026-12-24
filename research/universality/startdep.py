import numpy as np,itertools,sys
def law(a,b,e,f):
    if a+b>e+f: return min(1,a/(e+min(f,a)))
    if a+b<e+f: return max(0,1-e/(a+min(b,e)))
    return a/(a+e) if b>=e and f>=a else None
for N in map(int,sys.argv[1:]):
    A,B=[np.fromfile(f'two_{N}_{t}.bin').reshape((N+1,)*4) for t in (0,1)];k=N//6;r=[];x=[]
    for q in itertools.product(range(1,7),repeat=4):
        i=tuple(k*u for u in q);l=law(*q);w=B[i]-A[i]
        if l is None: x.append((w,q))
        else: r.append((w,max(l-B[i],A[i]-l,0),max(abs(A[i]-l),abs(B[i]-l)),abs(A[i]/2+B[i]/2-l),q))
    a=np.array([u[:4] for u in r]);print('scale',N,'tested directions',len(r),'width max %.4f mean %.5f share>.01 %.3f'%(a[:,0].max(),a[:,0].mean(),(a[:,0]>.01).mean()),max(r)[4],'| dist of law to [from 0, from 1] max %.4f mean %.4f | worst end max %.4f mean %.4f | mid max %.4f mean %.4f'%(a[:,1].max(),a[:,1].mean(),a[:,2].max(),a[:,2].mean(),a[:,3].max(),a[:,3].mean()),'| excluded directions',len(x),'width max %.3f'%max(x)[0],max(x)[1],'share>.01 %.2f'%np.mean([u[0]>.01 for u in x]))
