"""Uncapped value of the 22 tables that have a single capped value: bounds from boxes 16..128 (exit scored 0 or 1). Widths at three states."""
import sys,json;from growfix import *;from enc_cert import enc
K=[k for k,v in json.load(open('growsure.json')).items() if v['kind']=='one_value'];part=int(sys.argv[1]);o={}
for k in K[part::2]:
    g=L[k];G=Game(g['a'],g['b'],g['D1'],g['D2']);w=[]
    for M in (16,32,64,128):
        A,i=enc(G,M,0,1e-8,1500);B,j=enc(G,M,1,1e-8,1500);w.append([round(float((B-A)[q]),4) for q in ((4,4),(8,8),(12,4),(4,12))]+[i[0],j[0]])
    o[k]=w;print(k,w,flush=True);json.dump(o,open('growopen_%d.json'%part,'w'))
