import glob, os, pickle, sys, numpy as np, cv2
from critstep.criticality import vertex_to_rc
root = 'sam_road/spacenet/RGB_1.0_meter'
ids = [os.path.basename(p)[:-12] for p in sorted(glob.glob(root + '/*__gt_graph.p'))][:80]
score = {c: [] for c in ('samroad_spacenet', 'rc', 'xy')}
for t in ids:
    m = cv2.imread(f'{root}/{t}__gt.png', 0)
    if m is None: continue
    m = m > 127; adj = pickle.load(open(f'{root}/{t}__gt_graph.p', 'rb'))
    for c in score:
        hit = tot = 0
        for v in adj:
            r, col = vertex_to_rc(np.asarray(v, float), m.shape, c); r, col = int(round(r)), int(round(col))
            if 0 <= r < m.shape[0] and 0 <= col < m.shape[1]:
                tot += 1; hit += m[max(r-2, 0):r+3, max(col-2, 0):col+3].any()
        if tot: score[c].append(hit / tot)
for c, v in score.items(): print(f'{c:18} vertices on GT road mask: {np.mean(v):.3f} ({len(v)} tiles)')
best = max(score, key=lambda c: np.mean(score[c]))
ok = best == 'samroad_spacenet' and np.mean(score[best]) >= 0.9
print('COORD_CHECK', 'PASS' if ok else 'FAIL - queue not started'); sys.exit(0 if ok else 1)
