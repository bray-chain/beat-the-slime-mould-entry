"""Beat the slime mould -- entry satu file v12 (25 Des 2026).

Pipeline generik saat ini (tanpa oracle per kota, tanpa membaca cities/):
  1. generic_targets(): target cov/det/cut dari fitur people+peaks saja.
     tcov v6 konservatif (target_tcov_v6.py): ensemble pred + .09
     - .45*max(0, 6.7-logpop) + .20*spread ensemble, boost tcov>=.75
     hanya bila logpop>7 dan mst_det>2, floor .60 (pop<3M) / .53
     (pop>=3M), cap .80; lalu w=clip((.010-pp_q50)/.004,0,1),
     cut=min(.06, .20*max(0,1.60-mst_det_top20)*w), tcov di-clip
     ulang floor..80. Backtest 25 kota pass23/25 mean excess .087.
     Lalu Leap stack (target_leap_b.py): tcov=max(floor, tcov_v6
     -min(.08, min(.06,1.5*max(0,1.09-aniso))
     *clip((1.85-det_top20)/.3,0,1)
     +min(.05,max(0,1.34-det_top10)))),
     aniso=sqrt(eigmax/eigmin) kovarians populasi terbobot,
     det_top20/10=detour MST 20/10 peak terpadat. Backtest
     pass23/25 sama (fail copenhagen/zurich), mean excess .081,
     Warsaw tcov .668->.600 (floor). RISIKO jujur: rule hasil scan
     190 fitur (bias seleksi besar, nested LOCO tidak memilihnya);
     kota unseen isotropik+det rendah tapi cov real tinggi bisa
     kena cut s/d .08 dan gagal people (~65pt kota itu vs hemat
     combo terukur Warsaw -4,73pt Vienna -2,60 Madrid -0,06 @240).
     tdet/tcut agg15 (target_detcut.py _targets_from): pred_det
     ridge cen_offset+mst_det, pred_cut OLS mst_det; tdet=max(v4,
     clip(pred_det-.15,1.38,1.49)), tcut=max(v4,
     clip(pred_cut-.12,.025,.17)), guard ekor mst_det/cen_offset/
     covmst/pop sama rec. Lalu V3 tail robust: mst_det>2 ->
     tdet<=1.37 & tcut<=.020; covmst<.37 & peaks_per_popM>20 ->
     tcut<=.020 (Seoul/Berlin subset80 any-fail 0 di A/B @240,
     biaya avg practice ~+0,47pt).
     Interface (tcov, tdet, tcut), info.
  2. Union75City: candidate graph grid 0.75 km (dens>500) + food hubs +
     peak Delaunay/kNN, digabung station/edge line-corridor (56 lines).
  3. Portfolio 5-arm FastCity + solve_iters_fast (greedy-add -> prune ->
     ILS perturb-repair; objective len + 6000*max(0,tcov-cov)
     + 4000*max(0,det-tdet) + 9000*max(0,cut-tcut)):
       arm base: peak_prob standar (logistik center52/scale18),
         REXP=0.8, target utuh (pengaman: 2-arm tanpa base terbukti
         merugikan Seoul/Berlin/Melbourne/Barcelona vs base);
       arm rexp05: peak_prob standar, greedy benefit/len^0.5
         (REXP=0.5), target utuh;
       arm probsharp_tcut86: peak_prob tajam (center40/scale10),
         REXP=0.8, tcut arm = 0.86*tcut (kompensasi std-wcut probsharp
         +16-18%; target generik tidak berubah);
       arm grasp015: greedy repair noise lognormal sigma0.15
         (greedy_grasp/solve_grasp leap2_eval, rng perturb seed7,
         grng seed+424243), REXP=0.8, target utuh;
       arm probmid92: peak_prob tengah (center46/scale14), REXP=0.8,
         tcut arm = 0.92*tcut.
     Seleksi arm AMAN generik tanpa judge: semua net dievaluasi ulang
     di model standar (build_state Cf standar). Feasible-std bila
     cov>=tcov-.003, det<=tdet+clip(.6*(tdet-1.38),.005,.020),
     cut<=tcut+min(.008,.05*tcut) -- kota tcut rendah (.025) hanya
     boleh +.00125 (Berlin arm B std-cut .0309 terbukti judge gagal
     cut_off 150; sebaliknya Brussels/Taipei/Toronto arm B bagus
     ditolak tol lama yang terlalu ketat). Di antara feasible-std
     dipilih skor risk-adjusted terendah
     len + 2000*max(0,tcov-cov) + 300*max(0,det-tdet)
         + 500*max(0,cut-tcut);
     bila tidak ada feasible-std dipilih objective standar penuh
     (obj_of). Kota ekor tcut<=.025: adj += 6000*max(0,
     cut-(tcut-.005)) (guard offset internal->judge cut ~+.02;
     tanpa ini grasp Berlin std-cut.0190 terpilih lalu judge
     cut.0454 gagal 150, base .0163 yang aman). Tie-break urutan
     base, rexp05, probsharp_tcut86, grasp015, probmid92.
  4. Geo post-polish (geo.Net + WNet/geo_weighted, objective
     standar WCOV/WDET/WCUT): pass1 strict target asli
     @geo_iters (5000 bila edges<=24000, else 1200) seed11,
     diterima hanya feas-strict (cov>=tcov-.003, det<=tdet+.003,
     cut<=tcut+.003, 1 komponen) + len turun; pass2 slack005
     @geo_iters seed11 target (tcov-.005, tdet+.01,
     tcut+min(.01,.2*tcut)), diterima hanya di dalam batas slack
     + len turun; chain pass3-5 3600/1200/1200 seed11/23/37
     target (tcov-.01, tdet+.01, tcut+slack), terima bound+len
     turun. Selain itu net sebelumnya dipakai apa adanya.
  5. v12 checkpoint POST-geo: tiap arm snapshot best-so-far di
     iterasi tier1.0 (T//2 paralel); kandidat arm terpilih
     tier1.0 dan tier akhir (tier T>=1300 x2, T>=1000 x1.5, else
     x1) masing-masing di-geo pipeline penuh PARALEL fork-2,
     dipilih adj3 internal post-geo terendah (adj thd bound
     chain tcov-.01/tdet+.01/tcut+slack), tie -> tier akhir.
     Satu kandidat saja bila sel snapshot = sel akhir. Terukur:
     mencegah regresi geo Warsaw-like (79,3563 -> 79,0489),
     adj3 memilih judge-terbaik 4/4 kota tier; seleksi pre-geo
     tidak punya sinyal ini (adj monoton).
  6. v12 kota edges>24000: grasp015 di-cap 25% iterasi (tidak
     pernah terpilih di kota edges>24000 terukur, gap adj
     +5,0..+19,2; Seoul-like LPT 685->549, skor identik) dan
     geoext A2 seed53+71 x1200 tcov-.01 sesudah chain (Seoul
     -0,2412 terukur). Rule generik hanya edges: edges>24000
     <=> T<1000 <=> tier1.0 (satu kandidat geo) + geo1200, dan
     cap grasp mendanai geoext +~43 cpu (LPT ~592<600); kota
     edges<=24000 tier>=1.5 + geo5000 + dua kandidat geo +
     grasp tanpa cap, headroom LPT tipis (Vienna-like 593,
     +geoext ~20 -> 613>600) jadi geoext tidak dijalankan.
Deterministik: seed tetap 7 arm, 11/23/37 geo, 53/71 geoext,
hitungan iterasi counted (bukan waktu).
Budget T=clip(24e6/edge,500,2400), ARM_SCALE=1.0. Final 2
prosesor: 5 arm paralel (os.fork 5 worker, affinity>=2)
@int(T//2*ARM_SCALE*tier) iterasi/arm (grasp cap di atas),
snapshot @int(T//2*ARM_SCALE), lalu geo kandidat paralel
fork-2 (wall = max cpu kandidat); bila affinity<2/fork gagal,
arm sekuensial @int(T/5*ARM_SCALE) snapshot rasio tier sama,
geo kandidat sekuensial.
Hanya stdlib + numpy + scipy (requirements kit). Tanpa internet.
Interface kit: python entry.py city.json network.json
Env SLIME_ITERS hanya untuk uji budget kecil lokal; final tidak memakainya.
"""
import heapq
import json
import math
import pickle as _pickle
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (connected_components, dijkstra,
                                  minimum_spanning_tree)
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

WCOV, WDET, WCUT = 6000.0, 4000.0, 9000.0

# ---- candidate graph: grid (solver.City) ----
class City:
    def __init__(self,city,spacing=1.0,dens_thresh=800):
        self.people=np.array(city['people'],float); self.peaks=np.array(city['peaks'],float)
        self.npeak=len(self.peaks); self.total=self.people[:,2].sum()
        xs=np.arange(-30,30.01,spacing); gx,gy=np.meshgrid(xs,xs); grid=np.c_[gx.ravel(),gy.ravel()]
        tree=cKDTree(self.people[:,:2])
        idx=tree.query_ball_point(grid,1.5)
        dens=np.array([self.people[i,2].sum() if i else 0 for i in idx])
        nodes=[p for p in self.peaks]; self.grid_index={}
        for p,d in zip(grid,dens):
            if d>dens_thresh and min(math.dist(p,q) for q in self.peaks)>0.35:
                self.grid_index[tuple(np.round(p,3))]=len(nodes); nodes.append(p)
        # food nodes: densest cells separated, as extra Steiner hubs
        order=np.argsort(-self.people[:,2])
        food=[]
        for i in order:
            p=self.people[i,:2]
            if min(math.dist(p,q) for q in self.peaks)<0.8: continue
            if food and min(math.dist(p,q) for q in food)<1.6: continue
            food.append(p)
            if len(food)>=90: break
        self.food_start=len(nodes)
        nodes.extend(food)
        self.nodes=np.array(nodes,float); self.spacing=spacing
        edges=set()
        for p,i in self.grid_index.items():
            for dx,dy in [(spacing,0),(0,spacing),(spacing,spacing),(spacing,-spacing)]:
                q=tuple(np.round(np.array(p)+[dx,dy],3))
                if q in self.grid_index:
                    j=self.grid_index[q]; edges.add((min(i,j),max(i,j)))
        tree2=cKDTree(self.nodes)
        for i in range(self.npeak):
            d,j=tree2.query(self.peaks[i],k=8)
            for jj in j[1:]: edges.add((min(i,int(jj)),max(i,int(jj))))
        for i in range(self.food_start,len(self.nodes)):
            d,j=tree2.query(self.nodes[i],k=10)
            for jj in j[1:]:
                if jj>=self.food_start: continue
                edges.add((min(i,int(jj)),max(i,int(jj))))
        # food-food knn
        if len(self.nodes)>self.food_start:
            ft=cKDTree(self.nodes[self.food_start:])
            for i in range(self.food_start,len(self.nodes)):
                d,j=ft.query(self.nodes[i],k=5)
                for jj in j[1:]:
                    jj=int(jj)+self.food_start; edges.add((min(i,jj),max(i,jj)))
            # peak-food knn
            for i in range(self.npeak):
                d,j=ft.query(self.peaks[i],k=4)
                for jj in j:
                    jj=int(jj)+self.food_start; edges.add((min(i,jj),max(i,jj)))
        tri=Delaunay(self.peaks)
        for t in tri.simplices:
            for a,b in [(t[0],t[1]),(t[1],t[2]),(t[2],t[0])]: edges.add((min(a,b),max(a,b)))
        D=cdist(self.peaks,self.peaks)
        for i in range(self.npeak):
            for j in np.argsort(D[i])[1:6]: edges.add((min(i,int(j)),max(i,int(j))))
        self.edges=sorted(edges); self.E=np.array(self.edges)
        self.lens=np.hypot(*(self.nodes[self.E[:,0]]-self.nodes[self.E[:,1]]).T)
        A=self.nodes[self.E[:,0]]; B=self.nodes[self.E[:,1]]; mid=(A+B)/2
        cand=tree.query_ball_point(mid,1.0+self.lens/2)
        self.cov=[]
        for ei,ci in enumerate(cand):
            if not ci: self.cov.append(np.array([],int)); continue
            pts=self.people[ci,:2]; a=A[ei]; ab=B[ei]-a
            t=np.clip(((pts-a)@ab)/(ab@ab),0,1); proj=a+t[:,None]*ab
            d=np.hypot(*(pts-proj).T)
            self.cov.append(np.array(ci)[d<=1.0])
        from scipy.sparse import csr_matrix as _csr
        _rows=[];_cols=[]
        for _ei,_ci in enumerate(self.cov):
            _rows += [_ei]*len(_ci); _cols += list(_ci)
        self.covmat=_csr((np.ones(len(_rows)),(_rows,_cols)),shape=(len(self.edges),len(self.people)))
        self.peakD=D; iu=np.triu_indices(self.npeak,1); self.iu=iu; self.straight=D[iu]
        _idx=tree.query_ball_point(self.peaks,2.0)
        _dens=np.array([self.people[i,2].sum() if i else 0 for i in _idx],float)
        self.peak_w=np.ones(self.npeak)
        self.pair_w=self.peak_w[iu[0]]*self.peak_w[iu[1]]
        self.edge_index={e:i for i,e in enumerate(self.edges)}


def initial_mst(C):
    sel=np.zeros(len(C.edges),bool)
    M=minimum_spanning_tree(cdist(C.peaks,C.peaks)).tocoo()
    for a,b in zip(M.row,M.col):
        ei=C.edge_index.get((min(a,b),max(a,b)))
        if ei is not None: sel[ei]=True
    return sel


# ---- candidate graph: line corridor (lines.py) ----
def food_hubs(people, peaks, k=70, sep=1.6):
    order = np.argsort(-people[:, 2]); food = []
    for i in order:
        p = people[i, :2]
        if min(math.dist(p, q) for q in peaks) < 0.8: continue
        if food and min(math.dist(p, q) for q in food) < sep: continue
        food.append(p)
        if len(food) >= k: break
    return np.array(food)

def candidate_lines(people, peaks, food, n_lines=56):
    """Return list of dicts: point p, unit dir u, span (t0,t1), score."""
    w = people[:, 2]; tot = w.sum()
    cen = (people[:, :2] * w[:, None]).sum(0) / tot
    cands = []

    def add(p, u):
        u = u / np.hypot(*u)
        if u[0] < 0 or (u[0] == 0 and u[1] < 0): u = -u
        # projections of peaks
        rel = peaks - p; t = rel @ u
        d = np.abs(rel @ np.array([-u[1], u[0]]))
        near = d <= 1.2
        if near.sum() < 2: return
        t0, t1 = t[near].min() - 1.0, t[near].max() + 1.0
        if t1 - t0 < 5: return
        # population in 1km strip over span (subsample people for speed)
        relp = people[:, :2] - p
        tp = relp @ u; dp = np.abs(relp @ np.array([-u[1], u[0]]))
        strip = (dp <= 1.0) & (tp >= t0) & (tp <= t1)
        pop = w[strip].sum() / tot
        # score: strip pop per km + near-peak bonus; long lines that pass
        # many peaks also cut detour/cut, credit that separately
        score = pop / (t1 - t0) * 100 + 0.012 * near.sum() + 0.25 * pop
        theta = math.atan2(u[1], u[0]) % math.pi
        rho = float((p - cen) @ np.array([-u[1], u[0]]))
        cands.append(dict(p=np.array(p, float), u=u, t0=float(t0), t1=float(t1),
                          score=float(score), theta=theta, rho=rho,
                          nnear=int(near.sum()), pop=float(pop)))

    P = peaks
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if math.dist(P[i], P[j]) >= 5:
                add(P[i], P[j] - P[i])
    for i in range(len(P)):  # peak + angle fan
        for k in range(12):
            a = k * math.pi / 12
            add(P[i], np.array([math.cos(a), math.sin(a)]))
    for k in range(12):  # centroid chords, various offsets
        a = k * math.pi / 12; u = np.array([math.cos(a), math.sin(a)])
        nrm = np.array([-u[1], u[0]])
        for off in range(-12, 13, 3):
            add(cen + nrm * off, u)
    for f in food[::2]:  # food hub + angle fan (coarse)
        for k in range(6):
            a = k * math.pi / 6
            add(f, np.array([math.cos(a), math.sin(a)]))

    cands.sort(key=lambda c: -c['score'])
    picked = []
    for c in cands:
        dup = False
        for q in picked:
            dth = abs(c['theta'] - q['theta']); dth = min(dth, math.pi - dth)
            if dth < 0.10 and abs(c['rho'] - q['rho']) < 1.3:
                dup = True; break
        if dup: continue
        picked.append(c)
        if len(picked) >= n_lines: break
    return picked

def _finish(C):
    """Set E/lens/covmat/peakD/iu/straight/peak_w/pair_w/edge_index."""
    C.E = np.array(C.edges)
    C.lens = np.hypot(*(C.nodes[C.E[:, 0]] - C.nodes[C.E[:, 1]]).T)
    ptree = cKDTree(C.people[:, :2])
    A = C.nodes[C.E[:, 0]]; B = C.nodes[C.E[:, 1]]; mid = (A + B) / 2
    cand = ptree.query_ball_point(mid, 1.0 + C.lens / 2)
    C.cov = []
    for ei, ci in enumerate(cand):
        if not ci: C.cov.append(np.array([], int)); continue
        pts = C.people[ci, :2]; a = A[ei]; ab = B[ei] - a
        tt = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        proj = a + tt[:, None] * ab
        dd = np.hypot(*(pts - proj).T)
        C.cov.append(np.array(ci)[dd <= 1.0])
    rows = []; cols = []
    for ei, ci in enumerate(C.cov):
        rows += [ei] * len(ci); cols += list(ci)
    C.covmat = csr_matrix((np.ones(len(rows)), (rows, cols)),
                          shape=(len(C.edges), len(C.people)))
    D = cdist(C.peaks, C.peaks)
    C.peakD = D; iu = np.triu_indices(C.npeak, 1); C.iu = iu
    C.straight = D[iu]
    C.peak_w = np.ones(C.npeak); C.pair_w = np.ones(len(C.straight))
    C.edge_index = {e: i for i, e in enumerate(C.edges)}

class LineCity:
    """Same interface as solver.City (nodes/edges/lens/covmat/evaluate...)."""

    def __init__(self, city, n_lines=56, peak_link_km=4.5):
        self.people = np.array(city['people'], float)
        self.peaks = np.array(city['peaks'], float)
        self.npeak = len(self.peaks); self.total = self.people[:, 2].sum()
        food = food_hubs(self.people, self.peaks)
        self.lines = candidate_lines(self.people, self.peaks, food, n_lines)
        nodes = [p.copy() for p in self.peaks]
        edges = set()
        # stations per line: list of (t, node_id)
        line_stations = []
        for L in self.lines:
            p, u = L['p'], L['u']; nrm = np.array([-u[1], u[0]])
            ts = {}  # rounded t -> priority (lower better)
            def put(t, prio):
                if L['t0'] - 0.01 <= t <= L['t1'] + 0.01:
                    key = round(float(t) / 0.45)
                    if key not in ts or prio < ts[key][1]:
                        ts[key] = (float(t), prio)
            rel = self.peaks - p; t = rel @ u; d = np.abs(rel @ nrm)
            for i in range(self.npeak):
                if d[i] <= 1.2: put(t[i], 0)
            relf = food - p; tf = relf @ u; df = np.abs(relf @ nrm)
            for i in range(len(food)):
                if df[i] <= 0.8: put(tf[i], 1)
            _sp = 1.3
            tt = math.ceil(L['t0'] / _sp) * _sp
            while tt <= L['t1']:
                put(tt, 2); tt += _sp
            put(L['t0'], 2); put(L['t1'], 2)
            stations = []
            for tval, _ in sorted(ts.values()):
                nid = len(nodes); nodes.append(p + u * tval)
                stations.append((tval, nid))
            line_stations.append(stations)
        # line-line intersections
        for a in range(len(self.lines)):
            La = self.lines[a]
            for b in range(a + 1, len(self.lines)):
                Lb = self.lines[b]
                M = np.c_[La['u'], -Lb['u']]
                if abs(np.linalg.det(M)) < 0.08: continue
                try: ta, tb = np.linalg.solve(M, Lb['p'] - La['p'])
                except np.linalg.LinAlgError: continue
                if La['t0'] <= ta <= La['t1'] and Lb['t0'] <= tb <= Lb['t1']:
                    nid = len(nodes); nodes.append(La['p'] + La['u'] * ta)
                    line_stations[a].append((float(ta), nid))
                    line_stations[b].append((float(tb), nid))
        # merge station nodes within 0.4 km (shared interchange nodes);
        # without this, different lines rarely share nodes and no single
        # candidate edge can close a cycle / reduce cut
        nodes_arr = np.array(nodes, float)
        parent_uf = list(range(len(nodes)))
        def find(x):
            while parent_uf[x] != x:
                parent_uf[x] = parent_uf[parent_uf[x]]; x = parent_uf[x]
            return x
        stree = cKDTree(nodes_arr[self.npeak:])
        for a, b in stree.query_pairs(0.45):
            ra, rb = find(a + self.npeak), find(b + self.npeak)
            if ra != rb: parent_uf[rb] = ra
        remap_node = np.array([i if i < self.npeak else find(i) for i in range(len(nodes))])
        # representative position = cluster centroid
        for r in set(remap_node[self.npeak:].tolist()):
            members = np.where(remap_node == r)[0]
            if len(members) > 1:
                nodes[r] = nodes_arr[members].mean(0)
        line_stations = [[(t, int(remap_node[nid])) for t, nid in st]
                         for st in line_stations]
        self._station_reps = sorted(set(remap_node[self.npeak:].tolist()))
        # along-line edges + peak spurs
        for li, stations in enumerate(line_stations):
            stations.sort()
            # merge stations closer than 0.25 km along the line
            merged = []
            for tval, nid in stations:
                if merged and tval - merged[-1][0] < 0.25:
                    continue
                merged.append((tval, nid))
            line_stations[li] = merged
            for (t1, a), (t2, b) in zip(merged, merged[1:]):
                if a != b: edges.add((min(a, b), max(a, b)))
            L = self.lines[li]; p, u = L['p'], L['u']
            nrm = np.array([-u[1], u[0]])
            rel = self.peaks - p; t = rel @ u; d = np.abs(rel @ nrm)
            st_t = np.array([s[0] for s in merged]); st_id = [s[1] for s in merged]
            for i in range(self.npeak):
                if d[i] <= 1.2 and L['t0'] - 1 <= t[i] <= L['t1'] + 1:
                    k = int(np.argmin(np.abs(st_t - t[i])))
                    nid = st_id[k]
                    if nid != i: edges.add((min(i, nid), max(i, nid)))
        self.nodes = np.array(nodes, float)
        # transfer edges between nearby stations of different lines
        reps = np.array(self._station_reps)
        rtree = cKDTree(self.nodes[reps])
        _meshkm = 2.5; _meshk = 6
        for k, nid in enumerate(reps):
            d, js = rtree.query(self.nodes[nid], k=_meshk + 1)
            added = 0
            for dd, j in zip(d[1:], js[1:]):
                if dd <= _meshkm and added < _meshk:
                    other = int(reps[j])
                    if other != nid:
                        edges.add((min(nid, other), max(nid, other))); added += 1
        # short peak-peak links + station-peak links within 1.6 km
        for i in range(self.npeak):
            for j in rtree.query_ball_point(self.peaks[i], 1.6):
                nid = int(reps[j]); edges.add((min(i, nid), max(i, nid)))
            # spur to nearest stations regardless of distance (outer peaks
            # may sit far from every picked line)
            _, js = rtree.query(self.peaks[i], k=4)
            for j in js:
                nid = int(reps[j])
                edges.add((min(i, nid), max(i, nid)))
        D = cdist(self.peaks, self.peaks)
        for i in range(self.npeak):
            for j in np.argsort(D[i])[1:6]:
                if D[i, j] <= max(peak_link_km, 9.0):
                    edges.add((min(i, int(j)), max(i, int(j))))
        tri = Delaunay(self.peaks)
        for s in tri.simplices:
            for a, b in [(s[0], s[1]), (s[1], s[2]), (s[2], s[0])]:
                if D[a, b] <= peak_link_km:
                    edges.add((min(a, b), max(a, b)))
        self.edges = sorted(edges)
        _finish(self)



# ---- union grid0.75 + line (union75.py) ----
class Union75City(LineCity):
    def __init__(self, city, n_lines=56, spacing=0.75, dens_thresh=500):
        G = City(city, spacing=spacing, dens_thresh=dens_thresh)
        L = LineCity(city, n_lines=n_lines)
        self.people = G.people; self.peaks = G.peaks
        self.npeak = G.npeak; self.total = G.total; self.lines = L.lines
        reps = L._station_reps
        offset = len(G.nodes)
        idmap = {i: i for i in range(self.npeak)}
        for k, r in enumerate(reps):
            idmap[r] = offset + k
        self.nodes = np.vstack([G.nodes, L.nodes[reps]])
        edges = set(G.edges)
        for a, b in L.edges:
            if a in idmap and b in idmap:
                x, y = idmap[a], idmap[b]
                if x != y:
                    edges.add((min(x, y), max(x, y)))
        self.edges = sorted(edges)
        _finish(self)


# ---- weighted-peak fast solver (solver_v4.py) ----
REXP = 0.8


def peak_probabilities(npeak):
    """P(peak counted) by rank (peaks sorted by cell pop desc).
    Empirical practice deciles: .96 .94 .80 .70 .58. Logistic smooth."""
    r = np.arange(npeak, dtype=float)
    return 1.0 / (1.0 + np.exp((r - 52.0) / 18.0))


def _sep_prob(below, total):
    """P(bridge separates >=1 counted peak each side), Poisson approx."""
    if below <= 0 or below >= total:
        return 0.0
    return float((1.0 - math.exp(-below)) * (1.0 - math.exp(-(total - below))))


def obj_of(length, cov, det, cut, tcov, tdet, tcut, ncomp=1):
    return (length + WCOV * max(0.0, tcov - cov) + WDET * max(0.0, det - tdet)
            + WCUT * max(0.0, cut - tcut) + 2000.0 * (ncomp - 1))


class FastCity:
    """Precomputed structures around a solver.City."""

    def __init__(self, C, peak_prob=None):
        self.C = C
        if peak_prob is None:
            peak_prob = peak_probabilities(C.npeak)
        self.peak_prob = np.asarray(peak_prob, float)
        self.E = C.E
        self.Ea = C.E[:, 0]
        self.Eb = C.E[:, 1]
        self.lens = C.lens
        self.npeak = C.npeak
        self.nnodes = len(C.nodes)
        self.people_w = C.people[:, 2]
        self.total = C.total
        self.cov = C.cov
        self.covmat = C.covmat.astype(np.float32)
        self.peak_w = self.peak_prob.copy()
        self.peak_w_total = float(self.peak_prob.sum())
        # detour coefficients: detour = sum_pair coef * D[i,j]
        self.iu = C.iu
        _pw = self.peak_prob[C.iu[0]] * self.peak_prob[C.iu[1]]
        self.coef = _pw / C.straight / _pw.sum()
        # candidate adjacency for reconnect
        adj = [[] for _ in range(self.nnodes)]
        for ei in range(len(C.edges)):
            a, b = int(self.Ea[ei]), int(self.Eb[ei])
            w = float(self.lens[ei])
            adj[a].append((b, ei, w))
            adj[b].append((a, ei, w))
        self.adj_all = adj
        # people -> edges incidence (for incremental covgain in greedy)
        rev = [[] for _ in range(len(self.people_w))]
        for ei, ci in enumerate(self.cov):
            for p in ci:
                rev[int(p)].append(ei)
        self.rev = rev
        self.stats = defaultdict(int)
        self.tstats = defaultdict(float)


def _adj_selected(Cf, idx):
    adj = {}
    for ei in idx:
        a, b = int(Cf.Ea[ei]), int(Cf.Eb[ei])
        w = float(Cf.lens[ei])
        adj.setdefault(a, []).append((b, ei, w))
        adj.setdefault(b, []).append((a, ei, w))
    return adj


def _bridge_structure(Cf, adj, skip=-1):
    """Bridges, 2-edge-connected blocks, bridge-block tree, cut km.
    Only the component of node 0 is analysed (callers drop loose edges)."""
    disc = {}
    low = {}
    bridges = set()
    timer = [0]
    sys.setrecursionlimit(1000000)

    def dfs(u, pe):
        timer[0] += 1
        disc[u] = low[u] = timer[0]
        for v, ei, w in adj.get(u, ()):
            if ei == skip or ei == pe:
                continue
            if v in disc:
                if disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                dfs(v, ei)
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] > disc[u]:
                    bridges.add(ei)

    dfs(0, -1)
    # blocks ignoring bridges
    lab = {}
    nblocks = 0
    for u in disc:
        if u in lab:
            continue
        stack = [u]
        lab[u] = nblocks
        while stack:
            x = stack.pop()
            for v, ei, w in adj.get(x, ()):
                if ei == skip or ei in bridges or v in lab:
                    continue
                lab[v] = nblocks
                stack.append(v)
        nblocks += 1
    tadj = defaultdict(list)
    for ei in bridges:
        a, b = int(Cf.Ea[ei]), int(Cf.Eb[ei])
        if a in lab and b in lab:
            tadj[lab[a]].append((lab[b], ei))
            tadj[lab[b]].append((lab[a], ei))
    held = [0.0] * nblocks
    for q in range(Cf.npeak):
        if q in lab:
            held[lab[q]] += Cf.peak_w[q]
    root = lab[0]
    parent = [root] * nblocks
    pw = [0.0] * nblocks
    pe_edge = [-1] * nblocks
    depth = [0] * nblocks
    order = [root]
    seen = {root}
    for u in order:
        for v, ei in tadj.get(u, ()):
            if v not in seen:
                seen.add(v)
                parent[v] = u
                pw[v] = float(Cf.lens[ei])
                pe_edge[v] = ei
                depth[v] = depth[u] + 1
                order.append(v)
    below = held[:]
    sep_comp = [0.0] * nblocks
    bridge_sep = {}
    cutkm = 0.0
    for u in reversed(order):
        if u != root:
            p = parent[u]
            below[p] += below[u]
            sep = pw[u] * _sep_prob(below[u], Cf.peak_w_total)
            sep_comp[u] = sep
            cutkm += sep
            bridge_sep[pe_edge[u]] = sep
    pref = [0.0] * nblocks
    for u in order:
        pref[u] = sep_comp[u] + (pref[parent[u]] if u != root else 0.0)
    # internal (non-bridge) edges per block + external peak weight per node
    # (peaks attached to the block at that node, incl. the node itself);
    # used for block-local cut trials.
    block_edges = defaultdict(list)
    ext = {}
    for u in disc:
        ext[u] = Cf.peak_w[u] if u < Cf.npeak else 0.0
    for u, nbrs in adj.items():
        if u not in lab:
            continue
        for v, ei, w in nbrs:
            if ei == skip or v not in lab:
                continue
            if ei in bridges:
                # peak weight on the far side of this bridge
                child = lab[v] if parent[lab[v]] == lab[u] else lab[u]
                far = below[child] if lab[v] == child else \
                    Cf.peak_w_total - below[child]
                ext[u] += far
            elif u < v:
                block_edges[lab[u]].append(ei)
    # orphan info for non-separating bridges: edges dropped with the
    # no-peak side. Subtree edge lists over the bridge-block tree.
    sub_edges = [list(block_edges.get(u, ())) for u in range(nblocks)]
    sub_len = [float(Cf.lens[e].sum()) if e else 0.0 for e in sub_edges]
    for u in reversed(order):
        if u != root:
            p = parent[u]
            sub_edges[p].extend(sub_edges[u])
            sub_edges[p].append(pe_edge[u])
            sub_len[p] += sub_len[u] + pw[u]
    total_len = sub_len[root]
    all_edges = sub_edges[root]
    orphan = {}
    for u in order:
        if u == root:
            continue
        ei = pe_edge[u]
        if below[u] == 0:
            orphan[ei] = (sub_edges[u] + [ei], sub_len[u] + pw[u])
        elif below[u] >= Cf.peak_w_total - 1e-9:
            keep = set(sub_edges[u])
            orphan[ei] = ([e for e in all_edges if e not in keep],
                          total_len - sub_len[u])
    return dict(bridges=bridges, lab=lab, nblocks=nblocks, parent=parent,
                depth=depth, pref=pref, cutkm=cutkm, bridge_sep=bridge_sep,
                visited=set(disc.keys()), ext=ext, orphan=orphan)


def _dall(Cf, adj, visited, skip=-1):
    """Exact peak->all-node distances via scipy dijkstra on compressed csr."""
    used = sorted(visited | set(range(Cf.npeak)))
    remap = {u: i for i, u in enumerate(used)}
    indices = []
    data = []
    indptr = [0]
    for u in used:
        for v, ei, w in adj.get(u, ()):
            if ei == skip:
                continue
            indices.append(remap[v])
            data.append(w)
        indptr.append(len(indices))
    G = csr_matrix((np.array(data), np.array(indices, np.int32),
                    np.array(indptr, np.int32)), shape=(len(used), len(used)))
    Dused = dijkstra(G, indices=list(range(Cf.npeak)))
    Dall = np.full((Cf.npeak, Cf.nnodes), np.inf)
    Dall[:, used] = Dused
    return Dall


def _detour(Cf, Dall):
    return float(Dall[Cf.iu[0], Cf.iu[1]] @ Cf.coef)


class State:
    pass


def build_state(Cf, sel, exact_detour=True):
    """Exact metrics for sel; drops loose (non-main-component) edges."""
    st = State()
    idx = np.where(sel)[0].tolist()
    adj = _adj_selected(Cf, idx)
    # BFS main component
    visited = {0}
    stack = [0]
    while stack:
        x = stack.pop()
        for v, ei, w in adj.get(x, ()):
            if v not in visited:
                visited.add(v)
                stack.append(v)
    main = [ei for ei in idx if int(Cf.Ea[ei]) in visited]
    if len(main) < len(idx):
        keep = set(main)
        for ei in idx:
            if ei not in keep:
                sel[ei] = False
        idx = main
        adj = _adj_selected(Cf, idx)
    st.sel = sel
    st.idx = idx
    st.adj = adj
    st.visited = visited
    st.length = float(Cf.lens[idx].sum()) if idx else 0.0
    counts = np.zeros(len(Cf.people_w), dtype=np.int32)
    for ei in idx:
        ci = Cf.cov[ei]
        if len(ci):
            counts[ci] += 1
    st.counts = counts
    st.cov = float(Cf.people_w[counts > 0].sum() / Cf.total)
    st.peaks_connected = all(q in visited for q in range(Cf.npeak))
    bs = _bridge_structure(Cf, adj)
    st.bs = bs
    st.cutkm = bs['cutkm']
    if st.peaks_connected and exact_detour:
        st.Dall = _dall(Cf, adj, visited)
        st.detour = _detour(Cf, st.Dall)
        st.cut = st.cutkm / st.length if st.length else 1.0
        st.ncomp = 1
    elif st.peaks_connected:
        st.Dall = None
        st.detour = None
        st.cut = st.cutkm / st.length if st.length else 1.0
        st.ncomp = 1
    else:
        st.Dall = None
        st.detour = 9.9
        st.cut = 1.0
        st.ncomp = 2
    st.m = dict(length=st.length, cov=st.cov, detour=st.detour,
                cut=st.cut, cutkm=st.cutkm, ncomp=st.ncomp)
    return st


def _cutkm_without(Cf, adj, skip):
    """Exact cut-km of graph minus edge `skip`: one DFS computing bridges
    and subtree peak weights (no block-tree construction)."""
    disc = {}
    low = {}
    sub = {}
    cutkm = [0.0]
    timer = [0]
    sys.setrecursionlimit(1000000)

    def dfs(u, pe):
        timer[0] += 1
        disc[u] = low[u] = timer[0]
        s = Cf.peak_w[u] if u < Cf.npeak else 0.0
        for v, ei, w in adj.get(u, ()):
            if ei == skip or ei == pe:
                continue
            if v in disc:
                if disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                dfs(v, ei)
                s += sub[v]
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] > disc[u]:
                    cutkm[0] += w * _sep_prob(sub[v], Cf.peak_w_total)
        sub[u] = s

    dfs(0, -1)
    return cutkm[0]


def _orphan_loss(Cf, st, removed):
    """Exact coverage weight lost if all `removed` edges are dropped."""
    rem_count = {}
    for e2 in removed:
        for p in Cf.cov[e2]:
            rem_count[int(p)] = rem_count.get(int(p), 0) + 1
    return float(sum(Cf.people_w[p] for p, k in rem_count.items()
                     if st.counts[p] == k))


def _cutkm_without_block(Cf, st, ei):
    """Exact cut-km after removing non-bridge ei: new bridges can only
    appear inside ei's 2-edge-connected block, so DFS is restricted to
    that block; a new bridge separates peaks according to the external
    peak weight (ext) of the side it cuts off."""
    bs = st.bs
    lab = bs['lab']
    ext = bs['ext']
    blk = lab[int(Cf.Ea[ei])]
    disc = {}
    low = {}
    sub = {}
    extra = [0.0]
    timer = [0]
    sys.setrecursionlimit(1000000)

    def dfs(u, pe):
        timer[0] += 1
        disc[u] = low[u] = timer[0]
        s = ext[u]
        for v, e2, w in st.adj.get(u, ()):
            if e2 == ei or e2 == pe or lab.get(v) != blk:
                continue
            if v in disc:
                if disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                dfs(v, e2)
                s += sub[v]
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] > disc[u]:
                    extra[0] += w * _sep_prob(sub[v], Cf.peak_w_total)
        sub[u] = s

    dfs(int(Cf.Ea[ei]), -1)
    return st.cutkm + extra[0]


def prune_fast(Cf, sel, tcov, tdet, tcut, passes=8):
    t0 = time.time()
    st = build_state(Cf, sel)
    obj = obj_of(st.length, st.cov, st.detour, st.cut, tcov, tdet, tcut, st.ncomp)
    counts = st.counts
    loss_cache = {}
    for _ in range(passes):
        improved = False
        order = sorted([ei for ei in st.idx if sel[ei]],
                       key=lambda ei: -Cf.lens[ei])
        for ei in order:
            if not sel[ei]:
                continue
            Cf.stats['prune_trials'] += 1
            w = float(Cf.lens[ei])
            if ei in loss_cache:
                loss = loss_cache[ei]
            else:
                ci = Cf.cov[ei]
                loss = (float(Cf.people_w[ci[counts[ci] == 1]].sum())
                        if len(ci) else 0.0)
                loss_cache[ei] = loss
            cov2 = st.cov - loss / Cf.total
            length2 = st.length - w
            if length2 <= 0:
                continue
            cov_pen = WCOV * max(0.0, tcov - cov2)
            if ei in st.bs['bridges']:
                if st.bs['bridge_sep'].get(ei, 0.0) > 0:
                    continue  # disconnects peaks: objective explodes
                # leaf branch: whole no-peak side is dropped; detour &
                # cutkm unchanged, objective exact incl. orphan edges
                if ei not in st.bs['orphan']:
                    continue  # zero-length separating bridge: keep it
                removed, rem_len = st.bs['orphan'][ei]
                cache_key = ('orphan', ei)
                if cache_key in loss_cache:
                    rem_loss = loss_cache[cache_key]
                else:
                    rem_loss = _orphan_loss(Cf, st, removed)
                    loss_cache[cache_key] = rem_loss
                length2 = st.length - rem_len
                cov2 = st.cov - rem_loss / Cf.total
                if length2 <= 0:
                    continue
                obj2 = obj_of(length2, cov2, st.detour, st.cutkm / length2,
                              tcov, tdet, tcut)
                if obj2 < obj - 1e-9:
                    _accept_removal(Cf, st, removed, cov2, length2, st.cutkm,
                                    st.detour, st.Dall)
                    obj = obj_of(st.length, st.cov, st.detour,
                                 st.cutkm / st.length, tcov, tdet, tcut)
                    loss_cache.clear()
                    improved = True
                continue
            # non-bridge: lower bound (detour/cutkm can only worsen)
            obj_lb = (length2 + cov_pen
                      + WDET * max(0.0, st.detour - tdet)
                      + WCUT * max(0.0, st.cutkm / length2 - tcut))
            if obj_lb >= obj - 1e-9:
                continue
            Cf.stats['prune_promising'] += 1
            cutkm2 = _cutkm_without_block(Cf, st, ei)
            obj_lb2 = (length2 + cov_pen
                       + WDET * max(0.0, st.detour - tdet)
                       + WCUT * max(0.0, cutkm2 / length2 - tcut))
            if obj_lb2 >= obj - 1e-9:
                continue
            a, b = int(Cf.Ea[ei]), int(Cf.Eb[ei])
            if (np.all(np.isfinite(st.Dall[:, a]))
                    and np.max(np.abs(st.Dall[:, a] - st.Dall[:, b])) < w - 1e-9):
                det2, Dall2 = st.detour, st.Dall  # edge on no shortest path
            else:
                Cf.stats['prune_exact_detour'] += 1
                Dall2 = _dall(Cf, st.adj, st.visited, skip=ei)
                det2 = _detour(Cf, Dall2)
            obj2 = obj_of(length2, cov2, det2, cutkm2 / length2,
                          tcov, tdet, tcut)
            if obj2 < obj - 1e-9:
                _accept_removal(Cf, st, [ei], cov2, length2, cutkm2, det2,
                                Dall2)
                obj = obj_of(st.length, st.cov, st.detour,
                             st.cutkm / st.length, tcov, tdet, tcut)
                loss_cache.clear()
                improved = True
        if not improved:
            break
    st.m = dict(length=st.length, cov=st.cov, detour=st.detour,
                cut=st.cutkm / st.length if st.length else 1.0,
                cutkm=st.cutkm, ncomp=1)
    Cf.tstats['prune'] += time.time() - t0
    return sel, st.m, obj


def _accept_removal(Cf, st, removed, cov2, length2, cutkm2, det2, Dall2):
    for ei in removed:
        st.sel[ei] = False
        ci = Cf.cov[ei]
        if len(ci):
            st.counts[ci] -= 1
        a, b = int(Cf.Ea[ei]), int(Cf.Eb[ei])
        if a in st.adj:
            st.adj[a] = [t for t in st.adj[a] if t[1] != ei]
        if b in st.adj:
            st.adj[b] = [t for t in st.adj[b] if t[1] != ei]
    st.cov = cov2
    st.length = length2
    st.cutkm = cutkm2
    st.detour = det2
    st.Dall = Dall2
    rem = set(removed)
    st.idx = [x for x in st.idx if x not in rem]
    # dropping a leaf bridge can orphan a whole no-peak branch: those
    # edges no longer count (scorer only sees the main component), so
    # remove them from sel/counts/length to keep the state exact.
    visited = {0}
    stack = [0]
    while stack:
        x = stack.pop()
        for v, e2, w2 in st.adj.get(x, ()):
            if v not in visited:
                visited.add(v)
                stack.append(v)
    loose = [e2 for e2 in st.idx if int(Cf.Ea[e2]) not in visited]
    for e2 in loose:
        st.sel[e2] = False
        ci2 = Cf.cov[e2]
        if len(ci2):
            loss = float(Cf.people_w[ci2[st.counts[ci2] == 1]].sum())
            st.cov -= loss / Cf.total
            st.counts[ci2] -= 1
        st.length -= float(Cf.lens[e2])
        a2, b2 = int(Cf.Ea[e2]), int(Cf.Eb[e2])
        if a2 in st.adj:
            st.adj[a2] = [t for t in st.adj[a2] if t[1] != e2]
        if b2 in st.adj:
            st.adj[b2] = [t for t in st.adj[b2] if t[1] != e2]
    if loose:
        keep = set(st.idx) - set(loose)
        st.idx = [x for x in st.idx if x in keep]
        Cf.stats['prune_loose_dropped'] += len(loose)
    st.visited = visited
    st.bs = _bridge_structure(Cf, st.adj)
    st.cutkm = st.bs['cutkm']
    Cf.stats['prune_accepts'] += 1


def _cutred_all(Cf, st):
    """Cut-km reduction if each candidate edge were added (vectorised LCA
    on the bridge-block tree). Zero for intra-block / loose endpoints."""
    bs = st.bs
    lab_arr = np.full(Cf.nnodes, -1, dtype=np.int64)
    for node, blk in bs['lab'].items():
        lab_arr[node] = blk
    parent = np.array(bs['parent'], dtype=np.int64)
    depth = np.array(bs['depth'], dtype=np.int64)
    pref = np.array(bs['pref'], dtype=float)
    nblocks = bs['nblocks']
    LOG = max(1, int(math.ceil(math.log2(max(nblocks, 2)))) + 1)
    up = [parent]
    for _ in range(LOG - 1):
        up.append(up[-1][up[-1]])
    u = lab_arr[Cf.Ea]
    v = lab_arr[Cf.Eb]
    valid = (u >= 0) & (v >= 0) & (u != v)
    uu = np.where(valid, u, 0)
    vv = np.where(valid, v, 0)
    # lift deeper node
    diff = depth[uu] - depth[vv]
    for k in range(LOG):
        m = (diff >> k) & 1 == 1
        if m.any():
            uu = np.where(m, up[k][uu], uu)
    diff = depth[vv] - depth[uu]
    for k in range(LOG):
        m = (diff >> k) & 1 == 1
        if m.any():
            vv = np.where(m, up[k][vv], vv)
    for k in range(LOG - 1, -1, -1):
        pu = up[k][uu]
        pv = up[k][vv]
        m = pu != pv
        if m.any():
            uu = np.where(m, pu, uu)
            vv = np.where(m, pv, vv)
    lca = np.where(uu == vv, uu, parent[uu])
    u0 = np.where(valid, u, 0)
    v0 = np.where(valid, v, 0)
    cutred = pref[u0] + pref[v0] - 2.0 * pref[lca]
    cutred[~valid] = 0.0
    return np.maximum(cutred, 0.0)


def greedy_add_fast(Cf, sel, tcov, tdet, tcut, max_rounds=300):
    t0 = time.time()
    denom = np.maximum(Cf.lens, 0.3) ** REXP
    for _ in range(max_rounds):
        st = build_state(Cf, sel)
        if st.cov >= tcov and st.detour <= tdet and st.cut <= tcut:
            break
        cov_need = max(0.0, tcov - st.cov)
        det_need = max(0.0, st.detour - tdet)
        cut_need_km = max(0.0, st.cut - tcut) * st.length
        uncovered_w = (Cf.people_w * (st.counts == 0)).astype(np.float32)
        covgain = np.asarray(Cf.covmat @ uncovered_w).ravel() / Cf.total
        cutred = _cutred_all(Cf, st) if cut_need_km > 0 else np.zeros(len(Cf.lens))
        benefit = (WCOV * np.minimum(covgain, cov_need)
                   + WCUT * np.minimum(cutred, cut_need_km) / max(st.length, 1.0))
        attached = np.isfinite(st.Dall[0][Cf.Ea]) | np.isfinite(st.Dall[0][Cf.Eb])
        ratio = benefit / denom
        ratio[~attached] = -1e18
        ratio[sel] = -1e18
        # detour-reduction pool: top by partial ratio + top by slack
        detred = np.zeros(len(Cf.lens))
        if det_need > 0:
            K = 300
            pool = set(np.argpartition(-ratio, min(K, len(ratio) - 1))[:K].tolist())
            Dall32 = st.Dall.astype(np.float32)
            slack = (np.min(Dall32[:, Cf.Ea] + Dall32[:, Cf.Eb], axis=0)
                     - Cf.lens.astype(np.float32))
            slack = np.where(np.isfinite(slack), slack, -1e18)
            slack_ratio = np.where(attached & ~sel, slack / denom, -1e18)
            pool |= set(np.argpartition(-slack_ratio,
                                        min(K, len(ratio) - 1))[:K].tolist())
            pool = np.array(sorted(e for e in pool
                                   if attached[e] and not sel[e]), dtype=int)
            if len(pool):
                DA = Dall32[:, Cf.Ea[pool]]   # (npeak, K)
                DB = Dall32[:, Cf.Eb[pool]]
                iu0, iu1 = Cf.iu
                Dpair = Dall32[iu0, iu1]
                alt = np.minimum(DA[iu0] + Cf.lens[pool].astype(np.float32)[None, :]
                                 + DB[iu1],
                                 DB[iu0] + Cf.lens[pool].astype(np.float32)[None, :]
                                 + DA[iu1])
                gain = np.maximum(Dpair[:, None] - alt, 0.0)
                detred[pool] = Cf.coef.astype(np.float32) @ gain
                benefit[pool] += WDET * np.minimum(detred[pool], det_need)
                ratio = benefit / denom
                ratio[~attached] = -1e18
                ratio[sel] = -1e18
        if cov_need > 0.05:
            batch = 8
        elif cov_need > 0.01:
            batch = 6
        else:
            batch = 4
        counts = st.counts.copy()
        covgain_work = covgain.copy()
        est_cov = st.cov
        est_det_red = 0.0
        est_cut_red = 0.0
        added = 0
        # lazy re-pick: after each add, re-rank all edges with exact
        # (incrementally updated) coverage gain and stale detour/cut
        # benefits capped by the remaining estimated need.
        while added < batch:
            ben_work = (WCOV * np.minimum(covgain_work,
                                          max(0.0, tcov - est_cov))
                        + WDET * np.minimum(detred,
                                            max(0.0, det_need - est_det_red))
                        + WCUT * np.minimum(cutred,
                                            max(0.0, cut_need_km - est_cut_red))
                        / max(st.length, 1.0))
            ratio_work = ben_work / denom
            ratio_work[~attached] = -1e18
            ratio_work[sel] = -1e18
            ei = int(np.argmax(ratio_work))
            if ben_work[ei] <= 0:
                break
            sel[ei] = True
            added += 1
            for node in (int(Cf.Ea[ei]), int(Cf.Eb[ei])):
                for _nbr, e2, _w in Cf.adj_all[node]:
                    attached[e2] = True
            ci = Cf.cov[ei]
            if len(ci):
                newly = ci[counts[ci] == 0]
                if len(newly):
                    est_cov += float(Cf.people_w[newly].sum()) / Cf.total
                    for p in newly:
                        dec = Cf.people_w[p] / Cf.total
                        for e2 in Cf.rev[int(p)]:
                            covgain_work[e2] -= dec
                counts[ci] += 1
            est_det_red += detred[ei]
            est_cut_red += cutred[ei]
            if (est_cov >= tcov and est_det_red >= det_need
                    and est_cut_red >= cut_need_km):
                break
        Cf.stats['greedy_rounds'] += 1
        Cf.stats['greedy_adds'] += added
        if added == 0:
            break
    Cf.tstats['greedy'] += time.time() - t0
    return sel


def reconnect_fast(Cf, sel):
    t0 = time.time()
    idx = np.where(sel)[0].tolist()
    adj = _adj_selected(Cf, idx)
    # component labels over selected graph
    label = {}
    comp_peaks = []
    comp_nodes = []
    for start in list(adj.keys()) + list(range(Cf.npeak)):
        if start in label:
            continue
        cid = len(comp_peaks)
        stack = [start]
        label[start] = cid
        peaks_here = 0
        nodes_here = []
        while stack:
            x = stack.pop()
            nodes_here.append(x)
            if x < Cf.npeak:
                peaks_here += 1
            for v, ei, w in adj.get(x, ()):
                if v not in label:
                    label[v] = cid
                    stack.append(v)
        comp_peaks.append(peaks_here)
        comp_nodes.append(nodes_here)
    main_cid = label[0]
    main_nodes = set(comp_nodes[main_cid])
    remaining_peak_comps = {c for c, pk in enumerate(comp_peaks)
                            if pk > 0 and c != main_cid}
    while remaining_peak_comps:
        # multi-source Dijkstra on candidate graph from main component
        dist = {u: 0.0 for u in main_nodes}
        pred = {}
        pq = [(0.0, u) for u in main_nodes]
        heapq.heapify(pq)
        target = None
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist.get(u, math.inf):
                continue
            if u not in main_nodes and label.get(u) in remaining_peak_comps:
                target = u
                break
            for v, ei, w in Cf.adj_all[u]:
                nd = du + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    pred[v] = (u, ei)
                    heapq.heappush(pq, (nd, v))
        if target is None:
            break
        cid = label[target]
        cur = target
        while cur not in main_nodes:
            pu, ei = pred[cur]
            sel[ei] = True
            main_nodes.add(cur)
            cur = pu
        main_nodes.update(comp_nodes[cid])
        remaining_peak_comps.discard(cid)
        Cf.stats['reconnect_paths'] += 1
    Cf.tstats['reconnect'] += time.time() - t0
    return sel


def _perturb(Cf, best, rng):
    cand = best.copy()
    idx = np.where(cand)[0]
    mode = rng.random()
    if mode < 0.5:
        k = max(3, int(len(idx) * rng.uniform(0.03, 0.15)))
        cand[rng.choice(idx, size=k, replace=False)] = False
    elif mode < 0.8:
        peaks = rng.choice(Cf.npeak, size=int(rng.integers(2, 7)), replace=False)
        mask = np.isin(Cf.Ea, peaks) | np.isin(Cf.Eb, peaks)
        cand[mask & (rng.random(len(Cf.lens)) < 0.7)] = False
    else:
        order = idx[np.argsort(-Cf.lens[idx])][:80]
        cand[rng.choice(order, size=min(len(order), int(rng.integers(3, 12))),
                        replace=False)] = False
    return cand


def solve_iters_fast(Cf, tcov, tdet, tcut, iters=40, seed=7, log=print,
                     deadline=None):
    """Deterministic ILS (iteration-counted). If deadline (time.time())
    is given, stops starting new iterations after it; returns iters done."""
    sel = initial_mst(Cf.C)
    sel = greedy_add_fast(Cf, sel, tcov + 0.02, tdet, tcut)
    sel, m, obj = prune_fast(Cf, sel, tcov, tdet, tcut)
    log('  greedy+prune len %.1f cov %.3f det %.3f cut %.3f obj %.1f'
        % (m['length'], m['cov'], m['detour'], m['cut'], obj))
    rng = np.random.default_rng(seed)
    best, bestm, bestobj = sel.copy(), m, obj
    done = 0
    for it in range(1, iters + 1):
        if deadline is not None and time.time() > deadline:
            break
        cand = _perturb(Cf, best, rng)
        cand = reconnect_fast(Cf, cand)
        cand = greedy_add_fast(Cf, cand, tcov + 0.02, tdet, tcut)
        cand, m2, obj2 = prune_fast(Cf, cand, tcov, tdet, tcut)
        done = it
        if obj2 < bestobj - 1e-9:
            best, bestm, bestobj = cand, m2, obj2
            log('  ILS %d len %.1f cov %.3f det %.3f cut %.3f obj %.1f'
                % (it, m2['length'], m2['cov'], m2['detour'], m2['cut'], obj2))
    return best, bestm, bestobj, done


# ---- target generik v9combo ----
# tcov: target_tcov_v6.generic_targets_v6 (konservatif) lalu
# target_leap_b.leap_cut stack; tdet/tcut: agg15 + V3 tail.
def _features_v6(people, peaks):
    people = np.array(people, float); peaks = np.array(peaks, float)
    xy, w = people[:, :2], people[:, 2]; tot = float(w.sum())
    cen = (xy * w[:, None]).sum(0) / tot
    dcen = np.hypot(*(xy - cen).T)
    share10_cen = float(w[dcen <= 10].sum() / tot)
    mean_d_org = float((np.hypot(*xy.T) * w).sum() / tot)
    o = np.argsort(dcen); cw = np.cumsum(w[o]) / tot
    r90 = float(dcen[o][np.searchsorted(cw, 0.9)])
    D = cdist(peaks, peaks)
    M = minimum_spanning_tree(D).tocoo()
    mst = float(M.data.sum()); mst_per_r90 = mst / r90
    G = csr_matrix((M.data, (M.row, M.col)), shape=D.shape)
    Dm = dijkstra(G + G.T)
    iu = np.triu_indices(len(peaks), 1)
    mst_det = float(np.mean(Dm[iu] / np.maximum(D[iu], 1e-9)))
    ball = cKDTree(xy).query_ball_point(peaks, 2.0)
    pp = np.array([w[b].sum() for b in ball])
    pp_q50 = float(np.median(pp) / tot)
    top20 = np.argsort(-pp)[:20]
    iu20 = np.triu_indices(20, 1)
    mst_det_top20 = float(np.mean(
        Dm[np.ix_(top20, top20)][iu20]
        / np.maximum(D[np.ix_(top20, top20)][iu20], 1e-9)))
    return dict(tot=tot, share10_cen=share10_cen, mean_d_org=mean_d_org,
                mst_per_r90=mst_per_r90, mst_det=mst_det,
                pp_q50=pp_q50, mst_det_top20=mst_det_top20)


def generic_targets_v6(people, peaks, variant="conservative"):
    """(tcov, tdet, tcut), info -- drop-in pengganti generic_targets_v5."""
    f = _features_v6(people, peaks)
    p1 = 0.1509 + 1.1038 * f["share10_cen"]
    p2 = 1.2128 - 0.0413 * f["mean_d_org"]
    p3 = -0.1668 + 0.0826 * f["mst_per_r90"]
    pred = (p1 + p2 + p3) / 3
    spread = max(p1, p2, p3) - min(p1, p2, p3)
    logpop = math.log10(f["tot"])
    tcov = pred + 0.09 - 0.45 * max(0.0, 6.7 - logpop) + 0.20 * spread
    if logpop > 7.0 and f["mst_det"] > 2.0:
        tcov = max(tcov, 0.75)
    floor = 0.60 if f["tot"] < 3e6 else 0.53
    tcov = float(np.clip(tcov, floor, 0.80))
    if variant == "aggressive":
        cut = (min(0.06, 0.25 * max(0.0, 1.65 - f["mst_det_top20"]))
               if f["pp_q50"] < 0.008 else 0.0)
    else:
        wgt = float(np.clip((0.010 - f["pp_q50"]) / 0.004, 0, 1))
        cut = min(0.06, 0.20 * max(0.0, 1.60 - f["mst_det_top20"]) * wgt)
    tcov = float(np.clip(tcov - cut, floor, 0.80))
    tdet = 1.40 if f["mst_det"] > 1.9 else 1.43
    tcut = (0.025 if f["mst_det"] > 2.0 else 0.04 if f["mst_det"] > 1.9
            else 0.05 if f["mst_det"] > 1.85 else 0.09)
    return (tcov, tdet, tcut), dict(pred_cov=pred, spread=spread, cut=cut,
                                    logpop=logpop, **f)


def _features_detcut(people, peaks):
    people = np.array(people, float); peaks = np.array(peaks, float)
    w = people[:, 2]; tot = float(w.sum())
    cen = (people[:, :2] * w[:, None]).sum(0) / tot
    cen_offset = float(np.hypot(*cen))
    D = cdist(peaks, peaks)
    M = minimum_spanning_tree(D).tocoo()
    Dm = np.zeros_like(D)
    Dm[M.row, M.col] = M.data; Dm[M.col, M.row] = M.data
    Dm = np.where(Dm > 0, Dm, np.inf); np.fill_diagonal(Dm, 0)
    for k in range(len(peaks)):  # Floyd 50 peak, deterministik
        Dm = np.minimum(Dm, Dm[:, k:k + 1] + Dm[k:k + 1, :])
    iu = np.triu_indices(len(peaks), 1)
    mst_det = float(np.mean(Dm[iu] / np.maximum(D[iu], 1e-9)))
    # covmst: share penduduk <=1km dari segmen MST peak
    X = people[:, :2]; cov = np.zeros(len(X), bool)
    for a, b in zip(M.row, M.col):
        pa, pb = peaks[a], peaks[b]; ab = pb - pa
        t = np.clip(((X - pa) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        cov |= np.hypot(*(X - (pa + t[:, None] * ab)).T) <= 1.0
    covmst = float(w[cov].sum() / tot)
    return dict(pop=tot, cen_offset=cen_offset, mst_det=mst_det,
                covmst=covmst, peaks_per_popM=len(peaks) / (tot / 1e6))


def _targets_from(f, pred_det, pred_cut, det_margin=.17, det_cap=1.49,
                  cut_margin=.14, cut_cap=.16, tail_tighten=True):
    mst_det, cen, pop = f['mst_det'], f['cen_offset'], f['pop']
    tdet_v4 = 1.40 if mst_det > 1.9 else 1.43
    tcut_v4 = (.025 if mst_det > 2.0 else .04 if mst_det > 1.9
               else .05 if mst_det > 1.85 else .09)
    tdet = max(tdet_v4, float(np.clip(pred_det - det_margin, 1.38, det_cap)))
    tcut = max(tcut_v4, float(np.clip(pred_cut - cut_margin, .025, cut_cap)))
    if mst_det > 1.9:
        tdet = min(tdet, 1.40)
    if tail_tighten and mst_det > 2.0:
        tdet = min(tdet, 1.39)
    if cen < 1.5 and pop >= 3e6:  # madrid-like
        tdet = min(tdet, 1.42 if tail_tighten else 1.43)
        tcut = min(tcut, .095)
    if mst_det > 1.85:
        tcut = min(tcut, .05)
    if mst_det > 1.9:
        tcut = min(tcut, .04)
    if mst_det > 2.0:
        tcut = min(tcut, .025)
    if f['covmst'] < .37 and f['peaks_per_popM'] > 20:  # zurich/prague-like
        tcut = min(tcut, .025)
    if pop > 13e6:  # istanbul/seoul mega, di luar final-like
        tcut = min(tcut, .085)
    return tdet, tcut, tdet_v4, tcut_v4


def generic_detcut(people, peaks):
    """(tdet, tcut), info -- pengganti tdet/tcut generic_targets_v4/v5."""
    f = _features_detcut(people, peaks)
    pred_det = 2.4191 + 0.03074 * f['cen_offset'] - 0.5068 * f['mst_det']
    pred_cut = 1.1670 - 0.5218 * f['mst_det']
    tdet, tcut, tdet_v4, tcut_v4 = _targets_from(f, pred_det, pred_cut)
    return (tdet, tcut), dict(pred_det=pred_det, pred_cut=pred_cut,
                              tdet_v4=tdet_v4, tcut_v4=tcut_v4, **f)


def _features_leap(people, peaks):
    people = np.array(people, float); peaks = np.array(peaks, float)
    xy, w = people[:, :2], people[:, 2]; tot = float(w.sum())
    cen = (xy * w[:, None]).sum(0) / tot
    X = xy - cen
    covm = (X * w[:, None]).T @ X / tot
    ev = np.sort(np.linalg.eigvalsh(covm))[::-1]
    aniso = float(math.sqrt(ev[0] / max(ev[1], 1e-9)))
    D = cdist(peaks, peaks)
    M = minimum_spanning_tree(D).tocoo()
    G = csr_matrix((M.data, (M.row, M.col)), shape=D.shape)
    Dm = dijkstra(G + G.T)
    ball = cKDTree(xy).query_ball_point(peaks, 2.0)
    pp = np.array([w[b].sum() if b else 0.0 for b in ball])

    def det_top(k):
        top = np.argsort(-pp)[:k]; iu = np.triu_indices(k, 1)
        return float(np.mean(Dm[np.ix_(top, top)][iu]
                             / np.maximum(D[np.ix_(top, top)][iu], 1e-9)))
    dpeak = cKDTree(peaks).query(xy)[0]
    return dict(aniso=aniso, det_top20=det_top(20), det_top10=det_top(10),
                pp_q50=float(np.median(pp) / tot),
                covpeak2=float(w[dpeak <= 2.0].sum() / tot))


def leap_cut(people, peaks, variant="k1"):
    """Potongan tcov tambahan >=0 di atas v6 konservatif."""
    f = _features_leap(people, peaks)
    w = float(np.clip((1.85 - f["det_top20"]) / 0.3, 0, 1))
    if variant == "k1":        # rekomendasi konservatif
        cut = min(0.05, 1.0 * max(0.0, 1.09 - f["aniso"])) * w
    elif variant == "k15":     # agresif
        cut = min(0.06, 1.5 * max(0.0, 1.09 - f["aniso"])) * w
    elif variant == "stack":   # aniso k1.5 + det_top10, cap total .08
        cut = min(0.08, min(0.06, 1.5 * max(0.0, 1.09 - f["aniso"])) * w
                  + min(0.05, 1.0 * max(0.0, 1.34 - f["det_top10"])))
    else:
        raise ValueError(variant)
    return float(cut), f

def generic_targets(people, peaks):
    """(tcov, tdet, tcut), info -- v9combo: tcov v6 konservatif
    dikurangi leap_cut stack (aniso k1.5 cap.06 ter-gate det_top20
    + det_top10 cap.05, total cap.08), floor .60/.53; tdet/tcut
    agg15 (_targets_from det margin.15/cap1.49, cut margin.12/
    cap.17, guard ekor sama) lalu V3 tail robust: mst_det>2 ->
    tdet=min(tdet,1.37), tcut=min(tcut,.020); covmst<.37 &
    peaks_per_popM>20 -> tcut=min(tcut,.020)."""
    (tcov, _tdet_v4, _tcut_v4), info = generic_targets_v6(
        people, peaks, variant="conservative")
    f = _features_detcut(people, peaks)
    pred_det = 2.4191 + 0.03074 * f['cen_offset'] - 0.5068 * f['mst_det']
    pred_cut = 1.1670 - 0.5218 * f['mst_det']
    tdet, tcut, tdet_v4, tcut_v4 = _targets_from(
        f, pred_det, pred_cut, det_margin=0.15, det_cap=1.49,
        cut_margin=0.12, cut_cap=0.17)
    if f['mst_det'] > 2.0:  # V3 tail (Seoul/Berlin anyf0 @240)
        tdet = min(tdet, 1.37)
        tcut = min(tcut, 0.020)
    if f['covmst'] < 0.37 and f['peaks_per_popM'] > 20:
        tcut = min(tcut, 0.020)
    cut_stack, linfo = leap_cut(people, peaks, variant="stack")
    tot = float(np.asarray(people, float)[:, 2].sum())
    floor = 0.60 if tot < 3e6 else 0.53
    tcov = float(max(floor, tcov - cut_stack))
    info = dict(info)
    info.update(dict(pred_det=pred_det, pred_cut=pred_cut,
                     tdet_v4=tdet_v4, tcut_v4=tcut_v4, **f))
    info['leap_stack_cut'] = cut_stack
    info['leap_k1_cut'] = cut_stack  # alias kompat eval lama
    info['aniso'] = linfo['aniso']
    info['det_top20'] = linfo['det_top20']
    info['det_top10'] = linfo.get('det_top10')
    return (tcov, float(tdet), float(tcut)), info



# ---- geo post-polish dua pass (geo.py + solver_leap.py) ----
class Net:
    def __init__(self, nodes, links, people, peaks, tcov, tdet, tcut,
                 wcov=2500.0, wdet=2500.0, wcut=6000.0):
        self.nodes = [np.array(p, float) for p in nodes]
        self.links = [tuple(sorted((int(a), int(b)))) for a, b in links]
        # keep only main component (containing peak 0); loose track scores nothing
        _n = max([max(a,b) for a,b in self.links]+[len(peaks)-1])+1
        _rows=[a for a,b in self.links]+[b for a,b in self.links]
        _cols=[b for a,b in self.links]+[a for a,b in self.links]
        _G=csr_matrix((np.ones(len(_rows)),(_rows,_cols)),shape=(_n,_n))
        _,_lab=connected_components(_G,directed=False)
        self.links=[l for l in self.links if _lab[l[0]]==_lab[0]]
        # compact: peaks first, then used nodes
        used=sorted(set([x for l in self.links for x in l]) | set(range(len(peaks))))
        remap={old:i for i,old in enumerate(sorted(range(len(peaks)),key=lambda q:q)+[u for u in used if u>=len(peaks)])}
        # peaks keep identity 0..npeak-1
        order=list(range(len(peaks)))+[u for u in used if u>=len(peaks)]
        remap={old:i for i,old in enumerate(order)}
        self.nodes=[self.nodes[u] for u in order]
        self.links=[tuple(sorted((remap[a],remap[b]))) for a,b in self.links]
        self.people = np.array(people, float)
        self.peaks = np.array(peaks, float)
        self.npeak = len(peaks)
        self.total = self.people[:, 2].sum()
        self.tcov, self.tdet, self.tcut = tcov, tdet, tcut
        self.wcov, self.wdet, self.wcut = wcov, wdet, wcut
        iu = np.triu_indices(self.npeak, 1)
        self.iu = iu
        D = np.hypot(*(self.peaks[:, None, :] - self.peaks[None, :, :]).transpose(2, 0, 1))
        self.straight = D[iu]
        self._m = None

    def copy(self):
        n = Net.__new__(Net)
        n.nodes = [p.copy() for p in self.nodes]
        n.links = list(self.links)
        n.people, n.peaks, n.npeak, n.total = self.people, self.peaks, self.npeak, self.total
        n.tcov, n.tdet, n.tcut = self.tcov, self.tdet, self.tcut
        n.wcov, n.wdet, n.wcut = self.wcov, self.wdet, self.wcut
        n.iu, n.straight = self.iu, self.straight
        n._m = None
        return n

    def metrics(self):
        if self._m is not None:
            return self._m
        nodes = np.array(self.nodes); n = len(nodes)
        # only main component counts (loose track serves nobody)
        _rows=[a for a,b in self.links]+[b for a,b in self.links]
        _cols=[b for a,b in self.links]+[a for a,b in self.links]
        _G=csr_matrix((np.ones(len(_rows)),(_rows,_cols)),shape=(n,n))
        _,_lab=connected_components(_G,directed=False)
        links=[l for l in self.links if _lab[l[0]]==_lab[0]]
        self._main_links=links
        A = nodes[[a for a, b in links]]; B = nodes[[b for a, b in links]]
        L = np.hypot(*(A - B).T)
        length = float(L.sum())
        # coverage exact via spatial hash of people cells
        if not hasattr(self,'_cellmap'):
            from collections import defaultdict as _dd
            cm=_dd(list)
            for i,(x,y) in enumerate(self.people[:,:2]):
                cm[(int(math.floor(x)),int(math.floor(y)))].append(i)
            self._cellmap=dict(cm)
        covered=np.zeros(len(self.people),bool)
        P=self.people[:,:2]
        for a,b in links:
            p,q=nodes[a],nodes[b]
            x0,x1=int(math.floor(min(p[0],q[0])-1)),int(math.floor(max(p[0],q[0])+1))
            y0,y1=int(math.floor(min(p[1],q[1])-1)),int(math.floor(max(p[1],q[1])+1))
            cand=[]
            for gx in range(x0,x1+1):
                for gy in range(y0,y1+1):
                    cand.extend(self._cellmap.get((gx,gy),()))
            if not cand: continue
            cand=np.array(cand); pts=P[cand]; ab=q-p
            t=np.clip(((pts-p)@ab)/max(ab@ab,1e-12),0,1)
            proj=p+t[:,None]*ab
            dd=np.hypot(*(pts-proj).T)
            covered[cand[dd<=1.0]]=True
        cov=float(self.people[covered,2].sum()/self.total)
        rows = [a for a, b in links] + [b for a, b in links]
        cols = [b for a, b in links] + [a for a, b in links]
        G = csr_matrix((np.r_[L, L], (rows, cols)), shape=(n, n))
        nc, lab = connected_components(G, directed=False)
        if len(set(lab[:self.npeak].tolist())) > 1:
            m = dict(length=length, cov=cov, detour=9.9, cut=1.0, ncomp=2)
            self._m = m; return m
        Dall = dijkstra(G, indices=list(range(self.npeak)))
        D = Dall[:, :self.npeak]
        detour = float(np.mean(D[self.iu] / self.straight))
        # bridges
        adj = defaultdict(list)
        for k, (a, b) in enumerate(links):
            adj[a].append((b, k)); adj[b].append((a, k))
        sys.setrecursionlimit(1000000)
        disc = {}; low = {}; bridges = set(); timer = [0]
        def dfs(u, pe):
            timer[0] += 1; disc[u] = low[u] = timer[0]
            for v, eid in adj[u]:
                if eid == pe: continue
                if v in disc: low[u] = min(low[u], disc[v])
                else:
                    dfs(v, eid); low[u] = min(low[u], low[v])
                    if low[v] > disc[u]: bridges.add(eid)
        dfs(0, -1)
        rows2 = []; cols2 = []
        for k, (a, b) in enumerate(links):
            if k not in bridges: rows2 += [a, b]; cols2 += [b, a]
        G2 = csr_matrix((np.ones(len(rows2)), (rows2, cols2)), shape=(n, n))
        _, lab2 = connected_components(G2, directed=False)
        tadj = defaultdict(list)
        for k in bridges:
            a, b = links[k]
            tadj[lab2[a]].append((lab2[b], L[k])); tadj[lab2[b]].append((lab2[a], L[k]))
        held = defaultdict(int)
        for q in range(self.npeak): held[lab2[q]] += 1
        root = lab2[0]; parent = {root: None}; pw = {root: 0.0}; order = [root]
        for u in order:
            for v, wt in tadj[u]:
                if v not in parent:
                    parent[v] = u; pw[v] = wt; order.append(v)
        below = dict(held); cutkm = 0.0
        for u in reversed(order):
            if parent[u] is not None:
                p = parent[u]; below[p] = below.get(p, 0) + below.get(u, 0)
                if 0 < below.get(u, 0) < self.npeak: cutkm += pw[u]
        m = dict(length=length, cov=cov, detour=detour,
                 cut=cutkm / length if length else 1.0, ncomp=1)
        self._m = m
        return m

    def objective(self):
        m = self.metrics()
        if m['ncomp'] > 1: return 1e6 + m['length']
        return (m['length'] + self.wcov * max(0, self.tcov - m['cov'])
                + self.wdet * max(0, m['detour'] - self.tdet)
                + self.wcut * max(0, m['cut'] - self.tcut))

    def feasible(self):
        m = self.metrics()
        return m['ncomp'] == 1 and m['cov'] >= self.tcov and m['detour'] <= self.tdet and m['cut'] <= self.tcut

    def degrees(self):
        d = defaultdict(list)
        for k, (a, b) in enumerate(self.links):
            d[a].append(k); d[b].append(k)
        return d


class WNet(Net):
    """geo.Net with weighted-peak detour/cut (solver_v4 definitions)."""
    def metrics(self):
        if self._m is not None:
            return self._m
        nodes = np.array(self.nodes)
        n = len(nodes)
        rows = [a for a, b in self.links] + [b for a, b in self.links]
        cols = [b for a, b in self.links] + [a for a, b in self.links]
        G0 = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        _, lab = connected_components(G0, directed=False)
        links = [l for l in self.links if lab[l[0]] == lab[0]]
        self._main_links = links
        A = nodes[[a for a, b in links]]
        B = nodes[[b for a, b in links]]
        L = np.hypot(*(A - B).T)
        length = float(L.sum())
        if not hasattr(self, '_cellmap'):
            cm = defaultdict(list)
            for i, (x, y) in enumerate(self.people[:, :2]):
                cm[(int(math.floor(x)), int(math.floor(y)))].append(i)
            self._cellmap = dict(cm)
        covered = np.zeros(len(self.people), bool)
        P = self.people[:, :2]
        for a, b in links:
            p, q = nodes[a], nodes[b]
            cand = []
            for gx in range(int(math.floor(min(p[0], q[0]) - 1)),
                            int(math.floor(max(p[0], q[0]) + 1)) + 1):
                for gy in range(int(math.floor(min(p[1], q[1]) - 1)),
                                int(math.floor(max(p[1], q[1]) + 1)) + 1):
                    cand.extend(self._cellmap.get((gx, gy), ()))
            if not cand:
                continue
            cand = np.array(cand)
            pts = P[cand]
            ab = q - p
            t = np.clip(((pts - p) @ ab) / max(ab @ ab, 1e-12), 0, 1)
            dd = np.hypot(*(pts - (p + t[:, None] * ab)).T)
            covered[cand[dd <= 1.0]] = True
        cov = float(self.people[covered, 2].sum() / self.total)
        rows, cols, data = [], [], []
        for (a, b), d in zip(links, L):
            rows += [a, b]
            cols += [b, a]
            data += [d, d]
        G = csr_matrix((data, (rows, cols)), shape=(n, n))
        Dall = dijkstra(G, indices=list(range(self.npeak)))
        D = Dall[:, :self.npeak]
        if not np.all(np.isfinite(D)):
            self._m = dict(length=length, cov=cov, detour=9.9, cut=1.0,
                           ncomp=2)
            return self._m
        pw = peak_probabilities(self.npeak)
        iu = self.iu
        _pw = pw[iu[0]] * pw[iu[1]]
        coef = _pw / self.straight / _pw.sum()
        detour = float(D[iu] @ coef)
        adj = defaultdict(list)
        for k, (a, b) in enumerate(links):
            adj[a].append((b, k))
            adj[b].append((a, k))
        sys.setrecursionlimit(1000000)
        disc, low, sub = {}, {}, {}
        bridges = set()
        timer = [0]

        def dfs(u, pe):
            timer[0] += 1
            disc[u] = low[u] = timer[0]
            s = float(pw[u]) if u < self.npeak else 0.0
            for v, eid in adj[u]:
                if eid == pe:
                    continue
                if v in disc:
                    low[u] = min(low[u], disc[v])
                else:
                    dfs(v, eid)
                    s += sub[v]
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridges.add(eid)
            sub[u] = s

        dfs(0, -1)
        pw_tot = float(pw.sum())
        cutkm = 0.0
        # subtree weights recomputed via bridge tree order: reuse sub[]
        # sub[v] for bridge (parent-child) is in sub of child; find child
        for k in bridges:
            a, b = links[k]
            child = b if disc[b] > disc[a] else a
            cutkm += float(L[k]) * _sep_prob(sub[child], pw_tot)
        self._m = dict(length=length, cov=cov, detour=detour,
                       cut=cutkm / length if length else 1.0, ncomp=1)
        return self._m

    def copy(self):
        n = WNet.__new__(WNet)
        n.nodes = [p.copy() for p in self.nodes]
        n.links = list(self.links)
        n.people, n.peaks, n.npeak, n.total = (self.people, self.peaks,
                                               self.npeak, self.total)
        n.tcov, n.tdet, n.tcut = self.tcov, self.tdet, self.tcut
        n.wcov, n.wdet, n.wcut = self.wcov, self.wdet, self.wcut
        n.iu, n.straight = self.iu, self.straight
        n._m = None
        if hasattr(self, '_cellmap'):
            n._cellmap = self._cellmap
        return n


def geo_weighted(city, nodes, links, tgt, iters=400, seed=11):
    """Weighted geo polish; moves = geo.polish set + leaf-shrink +
    move-to-uncovered-centroid. Accept strict std-obj improvement."""
    tcov, tdet, tcut = tgt
    net = WNet(nodes, links, city['people'], city['peaks'], tcov, tdet,
               tcut, wcov=WCOV, wdet=WDET, wcut=WCUT)
    rng = np.random.default_rng(seed)
    obj = net.objective()
    for it in range(iters):
        move = it % 7
        cand = net.copy()
        deg = cand.degrees()
        if move == 0:
            L = [math.dist(cand.nodes[a], cand.nodes[b])
                 for a, b in cand.links]
            order = np.argsort(-np.array(L))[:60]
            k = (int(order[rng.integers(len(order))]) if rng.random() < 0.7
                 else int(rng.integers(len(cand.links))))
            cand.links.pop(k)
        elif move == 1:
            cands = [v for v, ks in deg.items()
                     if len(ks) == 2 and v >= cand.npeak]
            if not cands:
                continue
            v = cands[rng.integers(len(cands))]
            ks = deg[v]
            others = []
            for k in ks:
                a, b = cand.links[k]
                others.append(b if a == v else a)
            if others[0] == others[1]:
                continue
            cand.links = [l for i, l in enumerate(cand.links)
                          if i not in ks]
            cand.links.append(tuple(sorted(others)))
        elif move == 2:
            cands = [v for v in deg if v >= cand.npeak]
            if not cands:
                continue
            v = cands[rng.integers(len(cands))]
            nb = []
            for k in deg[v]:
                a, b = cand.links[k]
                nb.append(cand.nodes[b if a == v else a])
            nb = np.array(nb)
            p = cand.nodes[v]
            d = np.maximum(np.hypot(*(nb - p).T), 0.05)
            weber = (nb / d[:, None]).sum(0) / (1 / d).sum()
            cand.nodes[v] = (p + rng.uniform(0.3, 1.0) * (weber - p)
                             + rng.normal(0, 0.15, 2))
        elif move == 3:
            nodes_arr = np.array(cand.nodes)
            v = int(rng.integers(len(nodes_arr)))
            d = np.hypot(*(nodes_arr - nodes_arr[v]).T)
            near = np.argsort(d)[1:16]
            u = int(near[rng.integers(len(near))])
            if tuple(sorted((v, u))) in cand.links:
                continue
            cand.links.append(tuple(sorted((v, u))))
        elif move == 4:
            L = [math.dist(cand.nodes[a], cand.nodes[b])
                 for a, b in cand.links]
            order = np.argsort(-np.array(L))[:80]
            k = int(order[rng.integers(len(order))])
            a, b = cand.links[k]
            pa, pb = cand.nodes[a], cand.nodes[b]
            mid = (pa + pb) / 2
            P = cand.people
            dd = np.hypot(*(P[:, :2] - mid).T)
            s = dd < 2.0
            if s.sum() > 3:
                cen = (P[s, :2] * P[s, 2:3]).sum(0) / P[s, 2].sum()
                newp = mid + 0.5 * (cen - mid)
            else:
                perp = np.array([-(pb - pa)[1], (pb - pa)[0]])
                perp = perp / max(np.hypot(*perp), 1e-9)
                newp = mid + perp * rng.normal(0, 0.4)
            cand.links.pop(k)
            cand.nodes.append(newp)
            nv = len(cand.nodes) - 1
            cand.links += [tuple(sorted((a, nv))),
                           tuple(sorted((nv, b)))]
        elif move == 5:
            # leaf shrink: move deg-1 non-peak toward its neighbour
            cands = [v for v, ks in deg.items()
                     if len(ks) == 1 and v >= cand.npeak]
            if not cands:
                continue
            v = cands[rng.integers(len(cands))]
            a, b = cand.links[deg[v][0]]
            u = b if a == v else a
            cand.nodes[v] = (cand.nodes[v]
                             + rng.uniform(0.2, 0.7)
                             * (cand.nodes[u] - cand.nodes[v]))
        else:
            # move node toward local uncovered-population centroid
            cands = [v for v in deg if v >= cand.npeak]
            if not cands:
                continue
            v = cands[rng.integers(len(cands))]
            p = cand.nodes[v]
            P = cand.people
            dd = np.hypot(*(P[:, :2] - p).T)
            s = (dd > 1.0) & (dd < 2.5)
            if s.sum() < 3:
                continue
            cen = (P[s, :2] * P[s, 2:3]).sum(0) / P[s, 2].sum()
            cand.nodes[v] = p + rng.uniform(0.2, 0.6) * (cen - p)
        o2 = cand.objective()
        if o2 < obj - 1e-9:
            net, obj = cand, o2
    net.metrics()
    links_out = [[int(a), int(b)] for a, b in net._main_links]
    used = sorted(set([x for l in links_out for x in l])
                  | set(range(net.npeak)))
    order = list(range(net.npeak)) + [u for u in used if u >= net.npeak]
    remap = {old: i for i, old in enumerate(order)}
    nodes_out = [net.nodes[u].tolist() for u in order]
    links_out = [[remap[a], remap[b]] for a, b in links_out]
    return nodes_out, links_out, net.metrics(), obj


# ---- arm grasp015 (leap2_eval.py) ----
def greedy_grasp(Cf, sel, tcov, tdet, tcut, rng, sigma, max_rounds=300):
    denom = np.maximum(Cf.lens, 0.3) ** REXP
    denom = denom * np.exp(sigma * rng.standard_normal(len(denom)))
    for _ in range(max_rounds):
        st = build_state(Cf, sel)
        if st.cov >= tcov and st.detour <= tdet and st.cut <= tcut:
            break
        cov_need = max(0.0, tcov - st.cov)
        det_need = max(0.0, st.detour - tdet)
        cut_need_km = max(0.0, st.cut - tcut) * st.length
        uncovered_w = (Cf.people_w * (st.counts == 0)).astype(np.float32)
        covgain = np.asarray(Cf.covmat @ uncovered_w).ravel() / Cf.total
        cutred = (_cutred_all(Cf, st) if cut_need_km > 0
                  else np.zeros(len(Cf.lens)))
        benefit = (WCOV * np.minimum(covgain, cov_need)
                   + WCUT * np.minimum(cutred, cut_need_km)
                   / max(st.length, 1.0))
        attached = (np.isfinite(st.Dall[0][Cf.Ea])
                    | np.isfinite(st.Dall[0][Cf.Eb]))
        ratio = benefit / denom
        ratio[~attached] = -1e18
        ratio[sel] = -1e18
        detred = np.zeros(len(Cf.lens))
        if det_need > 0:
            K = 300
            pool = set(np.argpartition(
                -ratio, min(K, len(ratio) - 1))[:K].tolist())
            Dall32 = st.Dall.astype(np.float32)
            slack = (np.min(Dall32[:, Cf.Ea] + Dall32[:, Cf.Eb], axis=0)
                     - Cf.lens.astype(np.float32))
            slack = np.where(np.isfinite(slack), slack, -1e18)
            slack_ratio = np.where(attached & ~sel, slack / denom, -1e18)
            pool |= set(np.argpartition(
                -slack_ratio, min(K, len(ratio) - 1))[:K].tolist())
            pool = np.array(sorted(e for e in pool
                                   if attached[e] and not sel[e]), dtype=int)
            if len(pool):
                DA = Dall32[:, Cf.Ea[pool]]
                DB = Dall32[:, Cf.Eb[pool]]
                iu0, iu1 = Cf.iu
                Dpair = Dall32[iu0, iu1]
                alt = np.minimum(
                    DA[iu0] + Cf.lens[pool].astype(np.float32)[None, :]
                    + DB[iu1],
                    DB[iu0] + Cf.lens[pool].astype(np.float32)[None, :]
                    + DA[iu1])
                gain = np.maximum(Dpair[:, None] - alt, 0.0)
                detred[pool] = Cf.coef.astype(np.float32) @ gain
                benefit[pool] += WDET * np.minimum(detred[pool],
                                                         det_need)
                ratio = benefit / denom
                ratio[~attached] = -1e18
                ratio[sel] = -1e18
        batch = 8 if cov_need > 0.05 else 6 if cov_need > 0.01 else 4
        counts = st.counts.copy()
        covgain_work = covgain.copy()
        est_cov, est_det_red, est_cut_red, added = st.cov, 0.0, 0.0, 0
        while added < batch:
            ben_work = (WCOV * np.minimum(
                            covgain_work, max(0.0, tcov - est_cov))
                        + WDET * np.minimum(
                            detred, max(0.0, det_need - est_det_red))
                        + WCUT * np.minimum(
                            cutred, max(0.0, cut_need_km - est_cut_red))
                        / max(st.length, 1.0))
            ratio_work = ben_work / denom
            ratio_work[~attached] = -1e18
            ratio_work[sel] = -1e18
            ei = int(np.argmax(ratio_work))
            if ben_work[ei] <= 0:
                break
            sel[ei] = True
            added += 1
            for node in (int(Cf.Ea[ei]), int(Cf.Eb[ei])):
                for _nbr, e2, _w in Cf.adj_all[node]:
                    attached[e2] = True
            ci = Cf.cov[ei]
            if len(ci):
                newly = ci[counts[ci] == 0]
                if len(newly):
                    est_cov += float(Cf.people_w[newly].sum()) / Cf.total
                    for p in newly:
                        dec = Cf.people_w[p] / Cf.total
                        for e2 in Cf.rev[int(p)]:
                            covgain_work[e2] -= dec
                counts[ci] += 1
            est_det_red += detred[ei]
            est_cut_red += cutred[ei]
            if (est_cov >= tcov and est_det_red >= det_need
                    and est_cut_red >= cut_need_km):
                break
        if added == 0:
            break
    return sel


def solve_grasp(Cf, tcov, tdet, tcut, iters, sigma, seed=7):
    rng = np.random.default_rng(seed)
    grng = np.random.default_rng(seed + 424243)

    def repair(sel):
        sel = reconnect_fast(Cf, sel)
        sel = greedy_grasp(Cf, sel, tcov + 0.02, tdet, tcut, grng, sigma)
        return prune_fast(Cf, sel, tcov, tdet, tcut)

    sel, m, obj = repair(initial_mst(Cf.C))
    best, bestm, bestobj = sel.copy(), m, obj
    for _it in range(1, iters + 1):
        cand = _perturb(Cf, best, rng)
        cand, m2, obj2 = repair(cand)
        if obj2 < bestobj - 1e-9:
            best, bestm, bestobj = cand, m2, obj2
    return best, bestm, bestobj

# ---- portfolio 5-arm + seleksi aman + checkpoint post-geo (v12) ----

ARM_SCALE = 1.0  # diset dari ekstrapolasi runtime Seoul (STATUS v9)


def _solve_iters_checkpoint(Cf, tcov, tdet, tcut, iters,
                            snapshot_iters, seed=7):
    """Replika persis solve_iters_fast (rng/urutan iterasi sama) +
    snapshot best-so-far sesudah iterasi snapshot_iters (tier1.0).
    Return (best, bestm, bestobj, done, snap_sel, snap_m). Snapshot
    >= iters -> snapshot = hasil akhir; snapshot 0 -> best awal."""
    sel = initial_mst(Cf.C)
    sel = greedy_add_fast(Cf, sel, tcov + 0.02, tdet, tcut)
    sel, m, obj = prune_fast(Cf, sel, tcov, tdet, tcut)
    rng = np.random.default_rng(seed)
    best, bestm, bestobj = sel.copy(), m, obj
    snap_sel = snap_m = None
    if snapshot_iters is not None and snapshot_iters <= 0:
        snap_sel, snap_m = best.copy(), dict(bestm)
    done = 0
    for it in range(1, iters + 1):
        cand = _perturb(Cf, best, rng)
        cand = reconnect_fast(Cf, cand)
        cand = greedy_add_fast(Cf, cand, tcov + 0.02, tdet, tcut)
        cand, m2, obj2 = prune_fast(Cf, cand, tcov, tdet, tcut)
        done = it
        if obj2 < bestobj - 1e-9:
            best, bestm, bestobj = cand, m2, obj2
        if snapshot_iters is not None and it == snapshot_iters:
            snap_sel, snap_m = best.copy(), dict(bestm)
    if snap_sel is None:
        snap_sel, snap_m = best.copy(), dict(bestm)
    return best, bestm, bestobj, done, snap_sel, snap_m


def _solve_grasp_checkpoint(Cf, tcov, tdet, tcut, iters, sigma,
                            snapshot_iters, seed=7):
    """Replika persis solve_grasp + snapshot best-so-far tier1.0."""
    rng = np.random.default_rng(seed)
    grng = np.random.default_rng(seed + 424243)

    def repair(sel):
        sel = reconnect_fast(Cf, sel)
        sel = greedy_grasp(Cf, sel, tcov + 0.02, tdet, tcut, grng,
                           sigma)
        return prune_fast(Cf, sel, tcov, tdet, tcut)

    sel, m, obj = repair(initial_mst(Cf.C))
    best, bestm, bestobj = sel.copy(), m, obj
    snap_sel = snap_m = None
    if snapshot_iters is not None and snapshot_iters <= 0:
        snap_sel, snap_m = best.copy(), dict(bestm)
    for it in range(1, iters + 1):
        cand = _perturb(Cf, best, rng)
        cand, m2, obj2 = repair(cand)
        if obj2 < bestobj - 1e-9:
            best, bestm, bestobj = cand, m2, obj2
        if snapshot_iters is not None and it == snapshot_iters:
            snap_sel, snap_m = best.copy(), dict(bestm)
    if snap_sel is None:
        snap_sel, snap_m = best.copy(), dict(bestm)
    return best, bestm, bestobj, snap_sel, snap_m


def _run_arm(C, name, tcov, tdet, tcut, arm_iters, seed=7,
             snapshot_iters=None):
    """Satu arm; return (name, sel, m_sendiri, done, cpu_s,
    snap_sel, snap_m_sendiri). REXP global diset per arm dan
    direstore (aman sekuensial; di worker fork salinan sendiri)."""
    global REXP
    old_rexp = REXP
    p0 = time.process_time()
    try:
        if name == 'grasp015':
            REXP = 0.8
            Cf = FastCity(C)
            sel, m, obj, snap_sel, snap_m = _solve_grasp_checkpoint(
                Cf, tcov, tdet, tcut, arm_iters, 0.15,
                snapshot_iters, seed=seed)
            done = arm_iters
        else:
            if name == 'base':
                REXP = 0.8
                Cf = FastCity(C)
                arm_tcut = tcut
            elif name == 'rexp05':
                REXP = 0.5
                Cf = FastCity(C)
                arm_tcut = tcut
            elif name == 'probsharp_tcut86':
                REXP = 0.8
                r = np.arange(C.npeak, dtype=float)
                pp = 1.0 / (1.0 + np.exp((r - 40.0) / 10.0))
                Cf = FastCity(C, peak_prob=pp)
                arm_tcut = 0.86 * tcut
            elif name == 'probmid92':
                REXP = 0.8
                r = np.arange(C.npeak, dtype=float)
                pp = 1.0 / (1.0 + np.exp((r - 46.0) / 14.0))
                Cf = FastCity(C, peak_prob=pp)
                arm_tcut = 0.92 * tcut
            else:
                raise ValueError(name)
            sel, m, obj, done, snap_sel, snap_m =                 _solve_iters_checkpoint(
                    Cf, tcov, tdet, arm_tcut, arm_iters,
                    snapshot_iters, seed=seed)
    finally:
        REXP = old_rexp
    return (name, sel, m, done, time.process_time() - p0,
            snap_sel, snap_m)


def _select_arm(cands, tcov, tdet, tcut):
    """cands: [(name, sel, m_std)] urutan A,B. Return (idx, info list).
    Feasible-std + skor risk-adjusted; fallback objective standar."""
    tol_det = min(0.020, max(0.005, 0.6 * (tdet - 1.38)))
    tol_cut = min(0.008, 0.05 * tcut)
    info = []
    for name, sel, m in cands:
        feas = (m['ncomp'] == 1 and m['cov'] >= tcov - 0.003
                and m['detour'] <= tdet + tol_det
                and m['cut'] <= tcut + tol_cut)
        adj = (m['length'] + 2000.0 * max(0.0, tcov - m['cov'])
               + 300.0 * max(0.0, m['detour'] - tdet)
               + 500.0 * max(0.0, m['cut'] - tcut)
               + 2000.0 * (m['ncomp'] - 1))
        if tcut <= 0.025:
            # Guard ekor cut (robust_sel lam_cut6000 c0.005): offset
            # internal->judge cut ~+0.02 di kota tcut rendah; arm
            # std-cut mepet tcut (grasp Berlin .0190 vs tcut.020,
            # judge .0454 gagal cut_off 150) dihukum, arm ber-headroom
            # (base .0163) menang. Seoul pick probmid tidak berubah.
            adj += 6000.0 * max(0.0, m['cut'] - (tcut - 0.005))
        std_obj = obj_of(m['length'], m['cov'], m['detour'], m['cut'],
                         tcov, tdet, tcut, m['ncomp'])
        info.append(dict(name=name, feas_std=bool(feas), adj=adj,
                         std_obj=std_obj, m_std=m))
    feas_idx = [i for i, x in enumerate(info) if x['feas_std']]
    if feas_idx:
        idx = min(feas_idx, key=lambda i: (info[i]['adj'], i))
    else:
        idx = min(range(len(info)),
                  key=lambda i: (info[i]['std_obj'], i))
    return idx, info


def solve_portfolio(C, tcov, tdet, tcut, arm_iters, parallel=False,
                    snapshot_iters=None, grasp_iters=None):
    """Jalankan 5 arm @arm_iters iterasi counted seed7 (grasp015
    @grasp_iters bila diberi, cap kota edges besar), snapshot tiap
    arm @snapshot_iters (tier1.0), pilih aman kandidat akhir dan
    kandidat snapshot secara terpisah di model standar.
    parallel hanya mode eksekusi (fork 5 worker); hasil identik.
    Return (sel, m_std, records, snapshot) snapshot=dict(sel, m_std,
    chosen, records)."""
    names = ['base', 'rexp05', 'probsharp_tcut86', 'grasp015',
             'probmid92']
    iters_of = {n: (grasp_iters if (n == 'grasp015'
                                    and grasp_iters is not None)
                    else arm_iters) for n in names}
    snap_of = {n: (None if snapshot_iters is None
                   else min(snapshot_iters, iters_of[n]))
               for n in names}
    raw = None
    if parallel:
        # os.fork manual (bukan Pool): tidak perlu pickle fungsi, jalan
        # baik entry.py sebagai script maupun diimpor sebagai modul.
        kids = []
        for name in names:
            rfd, wfd = os.pipe()
            pid = os.fork()
            if pid == 0:  # child
                try:
                    os.close(rfd)
                    (nm, sel, m, done, cpu, snap_sel,
                     snap_m) = _run_arm(
                        C, name, tcov, tdet, tcut, iters_of[name],
                        snapshot_iters=snap_of[name])
                    data = _pickle.dumps(
                        (nm, np.where(sel)[0].tolist(), m, done, cpu,
                         np.where(snap_sel)[0].tolist(), snap_m))
                    while data:
                        nw = os.write(wfd, data)
                        data = data[nw:]
                    os.close(wfd)
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            os.close(wfd)
            kids.append((name, pid, rfd))
        got, ok = [], True
        for name, pid, rfd in kids:
            chunks = []
            while True:
                chunk = os.read(rfd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            os.close(rfd)
            _pid, status = os.waitpid(pid, 0)
            if status != 0 or not chunks:
                ok = False
            else:
                got.append(_pickle.loads(b''.join(chunks)))
        if not ok or len(got) != len(names):
            raise RuntimeError('arm worker gagal')
        raw = []
        for name, idxs, m, done, cpu, snap_idxs, snap_m in got:
            sel = np.zeros(len(C.edges), dtype=bool)
            sel[idxs] = True
            snap_sel = np.zeros(len(C.edges), dtype=bool)
            snap_sel[snap_idxs] = True
            raw.append((name, sel, m, done, cpu, snap_sel, snap_m))
    else:
        raw = [_run_arm(C, n, tcov, tdet, tcut, iters_of[n],
                        snapshot_iters=snap_of[n]) for n in names]
    Cf_std = FastCity(C)
    cands, records, snap_cands, snap_records = [], [], [], []
    for name, sel, m_own, done, cpu, snap_sel, snap_m_own in raw:
        m_std = build_state(Cf_std, sel.copy()).m
        cands.append((name, sel, m_std))
        records.append(dict(name=name, sel=sel, m_own=m_own,
                            m_std=m_std, done=done, cpu_s=cpu,
                            arm_iters=iters_of[name],
                            snapshot_iters=snap_of[name],
                            snap_sel=snap_sel))
        snap_m_std = build_state(Cf_std, snap_sel.copy()).m
        snap_cands.append((name, snap_sel, snap_m_std))
        snap_records.append(dict(name=name, sel=snap_sel,
                                 m_own=snap_m_own, m_std=snap_m_std,
                                 arm_iters=snap_of[name]))
    idx, info = _select_arm(cands, tcov, tdet, tcut)
    for rec, inf in zip(records, info):
        rec['feas_std'] = inf['feas_std']
        rec['adj'] = inf['adj']
        rec['std_obj'] = inf['std_obj']
        rec['chosen'] = False
    records[idx]['chosen'] = True
    if snapshot_iters is None:
        sidx, sinfo = idx, info
    else:
        sidx, sinfo = _select_arm(snap_cands, tcov, tdet, tcut)
    for rec, inf in zip(snap_records, sinfo):
        rec['feas_std'] = inf['feas_std']
        rec['adj'] = inf['adj']
        rec['std_obj'] = inf['std_obj']
        rec['chosen'] = False
    snap_records[sidx]['chosen'] = True
    snapshot = dict(sel=snap_cands[sidx][1], m_std=snap_cands[sidx][2],
                    chosen=snap_cands[sidx][0], records=snap_records)
    return cands[idx][1], cands[idx][2], records, snapshot


def _feas_strict(m, tcov, tdet, tcut):
    return (m['ncomp'] == 1 and m['cov'] >= tcov - 0.003
            and m['detour'] <= tdet + 0.003
            and m['cut'] <= tcut + 0.003)


def _adj3(m, tcov, tdet, tcut):
    """Adj internal post-geo thd bound chain (tcov-.01/tdet+.01/
    tcut+slack), formula adj seleksi arm persis (runtime_checkpoint
    adj_of thd gtgt3). Kandidat feas di bound -> adj3 = length
    (+guard ekor cut bila tcut+slack<=.025). Tanpa judge."""
    gtgt3 = (tcov - 0.01, tdet + 0.01,
             tcut + min(0.01, 0.2 * tcut))
    a = (m['length'] + 2000.0 * max(0.0, gtgt3[0] - m['cov'])
         + 300.0 * max(0.0, m['detour'] - gtgt3[1])
         + 500.0 * max(0.0, m['cut'] - gtgt3[2])
         + 2000.0 * (m['ncomp'] - 1))
    if gtgt3[2] <= 0.025:
        a += 6000.0 * max(0.0, m['cut'] - (gtgt3[2] - 0.005))
    return a


def _geo_candidate(city, nodes0, links0, m_port, targets, geo_iters,
                   geoext, label):
    """Geo pipeline penuh satu kandidat pre-geo: dua pass
    strict/slack @geo_iters seed11, chain 3600/1200/1200
    seed11/23/37 target tcov-.01, lalu (hanya geoext, kota
    edges>24000) A2 seed53+71 x1200 target tcov-.01 yang sama.
    Tiap pass diterima hanya di dalam bound-nya + len turun,
    fallback net sebelumnya. Return dict kandidat + adj3 + cpu."""
    tcov, tdet, tcut = targets
    t_geo = time.process_time()
    gn, gl, gm, _gobj = geo_weighted(city, nodes0, links0,
                                     (tcov, tdet, tcut),
                                     iters=geo_iters, seed=11)
    geo1_accept = bool(_feas_strict(gm, tcov, tdet, tcut)
                       and gm['length'] < m_port['length'] - 1e-9)
    if geo1_accept:
        cur_nodes, cur_links, m_cur = gn, gl, gm
    else:
        cur_nodes, cur_links, m_cur = nodes0, links0, m_port
    slack_cut = min(0.01, 0.2 * tcut)
    gtgt = (tcov - 0.005, tdet + 0.01, tcut + slack_cut)
    gn2, gl2, gm2, _gobj2 = geo_weighted(city, cur_nodes, cur_links,
                                         gtgt, iters=geo_iters,
                                         seed=11)
    geo2_accept = bool(gm2['ncomp'] == 1
                       and gm2['cov'] >= tcov - 0.005
                       and gm2['detour'] <= tdet + 0.01
                       and gm2['cut'] <= tcut + slack_cut
                       and gm2['length'] < m_cur['length'] - 1e-9)
    if geo2_accept:
        cur_nodes, cur_links, m_cur = gn2, gl2, gm2
    gtgt3 = (tcov - 0.01, tdet + 0.01, tcut + slack_cut)
    chain_passes = [(3600, 11), (1200, 23), (1200, 37)]
    if geoext:
        # A2 geoext: dua pass tambahan seed53/71 x1200 tcov-.01.
        # Hanya kota edges>24000 (lihat solve_full: tier1.0 satu
        # kandidat, geo1200, grasp cap mendanai cpu-nya).
        chain_passes = chain_passes + [(1200, 53), (1200, 71)]
    geo_chain_accept = []
    for _giters, _seed in chain_passes:
        gn3, gl3, gm3, _gobj3 = geo_weighted(
            city, cur_nodes, cur_links, gtgt3,
            iters=_giters, seed=_seed)
        _acc = bool(gm3['ncomp'] == 1
                    and gm3['cov'] >= gtgt3[0]
                    and gm3['detour'] <= gtgt3[1]
                    and gm3['cut'] <= gtgt3[2]
                    and gm3['length'] < m_cur['length'] - 1e-9)
        geo_chain_accept.append(_acc)
        if _acc:
            cur_nodes, cur_links, m_cur = gn3, gl3, gm3
    return dict(label=label, nodes=cur_nodes, links=cur_links,
                pre_nodes=nodes0, pre_links=links0,
                m=m_cur, m_portfolio=m_port,
                accept=bool(geo1_accept or geo2_accept
                            or any(geo_chain_accept)),
                accept_strict=geo1_accept, accept_slack=geo2_accept,
                accept_chain=geo_chain_accept[:3],
                accept_geoext=(geo_chain_accept[3:]
                               if geoext else []),
                m_strict=gm, m_slack=gm2,
                adj3=_adj3(m_cur, tcov, tdet, tcut),
                cpu_s=time.process_time() - t_geo)


def _geo_candidates(cand_args, parallel):
    """Jalankan kandidat geo; parallel=fork-2 (satu kandidat per
    proses, wall = max cpu), selain itu sekuensial. Hasil
    counted-iter identik kedua mode."""
    if not parallel or len(cand_args) < 2:
        return [_geo_candidate(*a) for a in cand_args]
    kids = []
    for args in cand_args:
        rfd, wfd = os.pipe()
        pid = os.fork()
        if pid == 0:  # child
            try:
                os.close(rfd)
                data = _pickle.dumps(_geo_candidate(*args))
                while data:
                    nw = os.write(wfd, data)
                    data = data[nw:]
                os.close(wfd)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        os.close(wfd)
        kids.append((pid, rfd))
    got, ok = [], True
    for pid, rfd in kids:
        chunks = []
        while True:
            chunk = os.read(rfd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        os.close(rfd)
        _pid, status = os.waitpid(pid, 0)
        if status != 0 or not chunks:
            ok = False
        else:
            got.append(_pickle.loads(b''.join(chunks)))
    if not ok or len(got) != len(cand_args):
        raise RuntimeError('geo worker gagal')
    return got


def solve_full(people, peaks, iters=None, arm_iters=None,
               geo_iters=None):
    """Pipeline penuh v12; return dict nodes/links/targets/records/
    geo/checkpoint. iters = budget T (arm T/2*ARM_SCALE*tier
    paralel 2-proc, snapshot tier1.0 @T/2*ARM_SCALE, T/5*ARM_SCALE
    sekuensial dgn snapshot rasio tier sama); arm_iters eksplisit
    (eval A/B) = sekuensial @arm_iters/arm final, snapshot
    @min(arm_iters, T//2), hasil counted-iter identik paralel.
    Kota edges>24000: grasp015 di-cap 25% iterasi + geoext A2
    (seed53+71 x1200 tcov-.01 sesudah chain). Alasan runtime
    generik (hanya edges, bukan nama kota): edges>24000 <=>
    T=24e6/edges<1000 <=> arm_tier1.0 (snapshot=final, SATU
    kandidat geo) dan geo_iters1200 (bukan 5000); cap grasp
    membebaskan makespan arm (Seoul-like terukur LPT 685->549,
    grasp tidak terpilih di kota edges>24000 terukur, gap adj
    +5,0..+19,2) yang mendanai geoext +~43 cpu -> LPT ~592<600.
    Kota edges<=24000 sebaliknya tier>=1.5 + geo5000 + dua
    kandidat geo paralel + grasp tanpa cap (sering terpilih)
    dgn headroom LPT tipis (Vienna-like 593; +geoext ~20 ->
    613>600), jadi geoext TIDAK dijalankan di sana."""
    (tcov, tdet, tcut), info = generic_targets(people, peaks)
    city = {'people': people, 'peaks': peaks}
    t_build = time.process_time()
    C = Union75City(city)
    build_cpu = time.process_time() - t_build
    edges = len(C.edges)
    if iters is None:
        iters = int(np.clip(round(24000000 / max(edges, 1)),
                            500, 2400))
    if geo_iters is None:
        # geo5000 kota kecil (madridvienna terukur), Seoul besar 1200
        geo_iters = 5000 if edges <= 24000 else 1200
    # arm tier skala final (madridvienna): T>=1300 x2, T>=1000 x1.5
    arm_tier = 2.0 if iters >= 1300 else 1.5 if iters >= 1000 else 1.0
    geoext = edges > 24000

    def grasp_cap(final_arm):
        return (max(1, int(0.25 * final_arm)) if geoext
                else final_arm)

    if arm_iters is not None:
        final_arm = arm_iters
        snapshot_arm = min(final_arm, iters // 2)
        grasp_arm = grasp_cap(final_arm)
        sel, m, records, snapshot = solve_portfolio(
            C, tcov, tdet, tcut, final_arm, parallel=False,
            snapshot_iters=snapshot_arm, grasp_iters=grasp_arm)
        mode = 'seq-eval'
        geo_parallel = False
    else:
        try:
            ncpu = len(os.sched_getaffinity(0))
        except Exception:
            ncpu = os.cpu_count() or 1
        done_par = False
        if ncpu >= 2:
            final_arm = max(1, int(iters // 2 * ARM_SCALE
                                   * arm_tier))
            snapshot_arm = max(1, int(iters // 2 * ARM_SCALE))
            grasp_arm = grasp_cap(final_arm)
            try:
                sel, m, records, snapshot = solve_portfolio(
                    C, tcov, tdet, tcut, final_arm, parallel=True,
                    snapshot_iters=snapshot_arm,
                    grasp_iters=grasp_arm)
                mode = 'par5'
                geo_parallel = True
                done_par = True
            except Exception:
                done_par = False
        if not done_par:
            final_arm = max(1, int(iters / 5 * ARM_SCALE))
            snapshot_arm = max(1, int(final_arm / arm_tier))
            grasp_arm = grasp_cap(final_arm)
            sel, m, records, snapshot = solve_portfolio(
                C, tcov, tdet, tcut, final_arm, parallel=False,
                snapshot_iters=snapshot_arm, grasp_iters=grasp_arm)
            mode = 'seq-split'
            geo_parallel = False
    chosen_final = [x for x in records if x['chosen']][0]['name']
    # Kandidat checkpoint post-geo: tier akhir selalu; tier1.0 hanya
    # bila sel snapshot terpilih beda dari sel akhir (tier1.0 kota
    # edges besar snapshot=final -> satu kandidat).
    cand_specs = [('final', chosen_final, sel, m)]
    if not np.array_equal(snapshot['sel'], sel):
        cand_specs.append(('tier1', snapshot['chosen'],
                           snapshot['sel'], snapshot['m_std']))
    cand_args = []
    for label, _arm, csel, cm in cand_specs:
        links0 = [[int(C.edges[i][0]), int(C.edges[i][1])]
                  for i in np.where(csel)[0]]
        cand_args.append((city, C.nodes.tolist(), links0, cm,
                          (tcov, tdet, tcut), geo_iters, geoext,
                          label))
    try:
        geo_cands = _geo_candidates(cand_args, geo_parallel)
    except Exception:
        geo_cands = _geo_candidates(cand_args, False)
    for (label, arm, _csel, _cm), gc in zip(cand_specs, geo_cands):
        gc['arm'] = arm
    # Pilih adj3 post-geo terendah; tie -> tier akhir (kandidat
    # pertama, hanya diganti bila adj3 lebih rendah >1e-9).
    chosen_geo = geo_cands[0]
    for gc in geo_cands[1:]:
        if gc['adj3'] < chosen_geo['adj3'] - 1e-9:
            chosen_geo = gc
    m_final = chosen_geo['m']
    if chosen_geo['accept']:
        nodes, links = chosen_geo['nodes'], chosen_geo['links']
    else:
        links0 = chosen_geo['pre_links']
        npeak = len(peaks)
        used = sorted(set([x for l in links0 for x in l])
                      | set(range(npeak)))
        order = list(range(npeak)) + [u for u in used if u >= npeak]
        remap = {old: i for i, old in enumerate(order)}
        nodes = [[float(x) for x in C.nodes[u]] for u in order]
        links = [[int(remap[a]), int(remap[b])] for a, b in links0]
        m_final = chosen_geo['m_portfolio']
    return dict(nodes=nodes, links=links, targets=(tcov, tdet, tcut),
                info=info, records=records, mode=mode,
                edges=edges, budget_T=iters, arm_tier=arm_tier,
                arm_iters=final_arm, snapshot_iters=snapshot_arm,
                grasp_iters=grasp_arm, geoext=geoext,
                chosen_arm=chosen_geo['arm'],
                chosen_candidate=chosen_geo['label'],
                snapshot=snapshot,
                build_cpu_s=build_cpu,
                m_portfolio=chosen_geo['m_portfolio'],
                m_final=m_final,
                pre_nodes=chosen_geo['pre_nodes'],
                pre_links=chosen_geo['pre_links'],
                geo=dict(iters=geo_iters,
                         accept=chosen_geo['accept'],
                         accept_strict=chosen_geo['accept_strict'],
                         accept_slack=chosen_geo['accept_slack'],
                         accept_chain=chosen_geo['accept_chain'],
                         accept_geoext=chosen_geo['accept_geoext'],
                         geoext=geoext,
                         chosen_label=chosen_geo['label'],
                         candidates=[dict(
                             label=gc['label'], arm=gc['arm'],
                             adj3=gc['adj3'], cpu_s=gc['cpu_s'],
                             accept=gc['accept'],
                             accept_strict=gc['accept_strict'],
                             accept_slack=gc['accept_slack'],
                             accept_chain=gc['accept_chain'],
                             accept_geoext=gc['accept_geoext'],
                             m=gc['m'],
                             m_portfolio=gc['m_portfolio'])
                             for gc in geo_cands],
                         m=m_final, m_strict=chosen_geo['m_strict'],
                         m_slack=chosen_geo['m_slack'],
                         # cpu_s = wall geo model paralel (max
                         # kandidat); cpu_sum_s = total cpu geo.
                         cpu_s=max(gc['cpu_s'] for gc in geo_cands),
                         cpu_sum_s=sum(gc['cpu_s']
                                       for gc in geo_cands)))


def solve(people, peaks, iters=None):
    """Return (nodes, links) terkompaksi; peaks = node 0..npeak-1."""
    r = solve_full(people, peaks, iters=iters)
    tcov, tdet, tcut = r['targets']
    m = r['m_final']
    print('target %.3f/%.2f/%.3f edges %d arm_iters %d mode %s arm %s '
          'cand %s geo%s geoext%s len %.1f cov %.3f det %.3f cut %.3f'
          % (tcov, tdet, tcut, r['edges'], r['arm_iters'], r['mode'],
             r['chosen_arm'], r['chosen_candidate'],
             r['geo']['accept'], r['geoext'], m['length'], m['cov'],
             m['detour'], m['cut']), flush=True)
    return r['nodes'], r['links']


def main(argv):
    if len(argv) != 3:
        sys.exit('Usage: python entry.py city.json network.json')
    with open(argv[1]) as f:
        city = json.load(f)
    people, peaks = city['people'], city['peaks']
    iters = os.environ.get('SLIME_ITERS')
    nodes, links = solve(people, peaks,
                         iters=int(iters) if iters else None)
    out = {'nodes': nodes, 'links': links,
           'peaks': list(range(len(peaks)))}
    with open(argv[2], 'w') as f:
        json.dump(out, f)


if __name__ == '__main__':
    main(sys.argv)
