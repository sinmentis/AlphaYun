"""Second frozen file, for the tests added after refereeing. Run once, before run_repair.py."""
import sys,os,time,hashlib; sys.dont_write_bytecode=True
from laws import *
LAYER=[((4,1,3,2),(1,1)),((2,1,4,1),(1,3)),((5,2,4,1),(3,1)),((3,1,3,1),(4,1)),((3,1,3,1),(6,1)),((5,1,2,1),(1,6))]
LIM=[(([1,2],1,3),([1,3],0,1)),(([1,4],1,2),([1,3],2,None)),(([1,2],3,2),([1,3],0,2)),(([1,2,4],0,3),([1,2,3],1,1))]
if __name__=='__main__':
    assert not os.path.exists('PREDICTIONS2.txt');t=['Written %s, after refereeing and before run_repair.py was run. Do not edit.'%time.strftime('%F %T'),
     'The only evidence for that order is the file times. Known to the author when writing: the referee\'s results, among them the P=1/2',
     'crossings of the last two layer cells. The other layer cells and all limit cells are new.','',
     '(L) No weak attack, any costs 0<d<c, any gains: P = layer2(n,m) in laws.py; max error over all shares falls about like 1/sqrt(s).',
     'costs, gains: P on the line n/d1=m/d2 | share where P=1/2 at s=60,120,240,480,960']
    for q,g in LAYER:
        r=[]
        for s in (60,120,240,480,960):
            z=np.linspace(0,1,20001);r.append(float(np.interp(.5,layer2(z*s,(1-z)*s,q,g),z)))
        a=q[1]/(q[1]+q[3]);t.append('%s %s: %.4f | %s'%(q,g,layer2(a,1-a,q,g),np.round(r,4)))
    t+=['','(K) Counter limits, costs and counter costs different for the two players: n/m=B1(P)/B2(1-P), B=c f+min(d,c)(1-f); no limit: f(p)=p.',
        '(attack costs, counter cost, limit) for player 1 and 2: P at share .2 .3 .4 .5 .6 .7 .8. Max error at zero counters falls at each doubling.']
    for x,y in LIM:t.append('%s %s: %s'%(x,y,np.round([limlaw2(z,(x[2],y[2]),(x[0][-1],y[0][-1]),(x[1],y[1])) for z in (.2,.3,.4,.5,.6,.7,.8)],4)))
    t+=['','(U) The 8 cells scored UNCLEAR and the cell scored FAILS for LK in score.txt: the LK error away from jumps keeps falling at s=480 and 960.']
    open('PREDICTIONS2.txt','w').write('\n'.join(t)+'\n');h=hashlib.sha256(open('PREDICTIONS2.txt','rb').read()).hexdigest();open('PREDICTIONS2.sha256','w').write(h+'  PREDICTIONS2.txt\n');os.chmod('PREDICTIONS2.txt',0o444)
