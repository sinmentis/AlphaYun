"""Added after the frozen test: stock 640 for the settings that are cheap enough there. Not part of the decision rule."""
import json; from run import *
with open(os.path.join(HERE, 'out_M640_0.jsonl'), 'w') as o:
    for i in (0, 1, 2, 6, 7, 8, 9, 10, 12, 13, 14, 17, 18, 19, 20, 22):
        r = record(i, S[i], 640, save=False); o.write(json.dumps(r)+'\n'); o.flush(); print(640, i, S[i], 'E %.4f' % r['KL']['E'], 'width %.0e gap %.0e' % (r['width_all'], r['gap_all']), '%.0fs' % r['sec'], flush=True)
