"""Full-system unit commitment MILP per case, an approximation of the SHOP run that produced the labels.
No work at import time.

Network from Tokke_Vinje_topology.yaml (17 reservoirs, rivers, tunnels, 9 plants, 14 units), hourly over 168 h:
- unit u[g,h] binary, power p[g,h] in [pmin u, pmax u] (MW), discharge p / c_g (m3/s) with a constant conversion
  c_g = 9.81e-3 x head x best turbine efficiency x best generator efficiency (MW per m3/s); head from the start levels
  of intake and outlet (vol_head curves) or the plant outlet line.
- start / stop indicators with the unit start / stop costs (EUR); the state before hour 0 is free (unknown).
- rivers: bypass (b_), spill (s_) and main rivers (r_) as flows with their flow costs per (m3/s x h); rivers fed by
  other rivers or plants (r_Vest_Vassdraget) carry the sum of their inputs plus their own inflow.
- tunnels between reservoirs at the same height as free flows in [-TUN_MAX, TUN_MAX]; tunnels into a plant (Songa)
  as non-negative flows feeding it.
- storage balance per reservoir and hour; max volume, min volume (Totak, Byrtevatn, Staavatn) and min flow
  (6 rivers) as soft constraints with large penalties.
- objective: max sum price x p - start / stop costs - flow costs + sum_r wv_end[r] x EE[r] x V_end[r], where wv_end is
  the water value (EUR/MWh) at the end of the week and EE[r] the energy equivalent (MWh per Mm3) of reservoir r down
  to the sea. With value="local" EE[r] is only the first plant below r. With value="production" (default) every MWh
  of unit g costs the end water value of its plant's intake and stored water has no value of its own: on 2015-2018
  the intake water value alone is the best threshold for 10 of 14 units (Byrte AUC 0.984 vs 0.891 with the global
  energy equivalents, Vesle Kjela 0.984 vs 0.853), so SHOP does not credit water passed to the reservoir below.
Symmetric units are ordered as SHOP starts them (Tokke G1 >= G3 >= G4 >= G2, Vinje G1 >= G2 >= G3).
Returns per case the MILP schedule u (14 x 168) and the unit power as a fraction of p_max.
"""
import numpy as np

from src.data import UNITS, RES, INFLOW_COLS, MINF_COLS, MINV_COLS, H, INTAKE, plant_of

TUN_MAX = 300.0          # m3/s, bound on free tunnel flow
PEN_VOL = 1e6            # EUR per Mm3 of soft volume violation
PEN_FLOW = 1e4           # EUR per (m3/s x h) of min flow shortfall
M3S_H = 0.0036           # Mm3 per (m3/s x h)
# reservoirs whose LP shadow value is returned with shadows=True, each with a unit of the plant it feeds
SHADOW_RES = [("Vinjevatn", "Tokke_G1"), ("Vaamarvatn", "Vinje_G1"), ("Bandak", "Hogga_G1"), ("Byrtevatn", "Lio_G1"),
              ("Vatjern", "Haukeli_G1"), ("Foersvatn", "Kjela_G1")]
ORDER = [("Tokke_G1", "Tokke_G3"), ("Tokke_G3", "Tokke_G4"), ("Tokke_G4", "Tokke_G2"),
         ("Vinje_G1", "Vinje_G2"), ("Vinje_G2", "Vinje_G3")]
START_ORDER = {"Tokke": ["Tokke_G1", "Tokke_G3", "Tokke_G4", "Tokke_G2"], "Vinje": ["Vinje_G1", "Vinje_G2", "Vinje_G3"]}
FEED_TUNNEL = {"Vinje": "Totak_Vaamarvatn"}      # tunnel that carries the plant's discharge into its small intake


def _interp_curve(c, x):
    return float(np.interp(x, c["x"], c["y"]))


class System:
    """Static network built once from the topology."""

    def __init__(self, topo):
        m = topo["model"]
        self.res = m["reservoir"]
        self.riv = m["river"]
        self.gen = m["generator"]
        self.plant = m["plant"]
        self.tun = m["tunnel"]
        conns = topo["connections"]
        kind = {}
        for c in conns:
            kind[c["from"]] = c["from_type"]
            kind[c["to"]] = c["to_type"]
        self.kind = kind
        self.down = {}                                   # object -> list of downstream objects (non generator)
        self.up = {}
        for c in conns:
            if c["from_type"] == "generator":
                continue
            self.down.setdefault(c["from"], []).append(c["to"])
            self.up.setdefault(c["to"], []).append(c["from"])
        self.rivers = [o for o, k in kind.items() if k == "river"]
        self.tunnels = list(self.tun)
        self.plants = list(self.plant)
        # rivers whose flow is the sum of upstream rivers / plants (no reservoir source)
        self.agg = [r for r in self.rivers if any(kind[u] in ("river", "plant") for u in self.up.get(r, []))]
        self.free_tun = [t for t in self.tunnels if all(kind[d] == "reservoir" for d in self.down.get(t, []))]
        self.plant_src = {p: self.up.get(p, []) for p in self.plants}                  # reservoirs or tunnels
        self.plant_dst = {p: (self.down.get(p, [None]) or [None])[0] for p in self.plants}

    def level(self, r, v):
        return _interp_curve(self.res[r]["vol_head"], v)

    def conversions(self, V0, loss=False):
        """c_g (MW per m3/s) per unit and e_p (MWh per Mm3) per plant, from the start levels V0 (dict r -> Mm3). With
        loss=True c_g includes the head losses of the tunnel and penstocks at the best efficiency discharge: units start
        in START_ORDER and each gets the power it adds to the plant, so a later unit gets less out of the same water.
        With loss="tunnel" the loss of the feeding tunnel (FEED_TUNNEL) counts as tunnel loss too."""
        cg, ep = {}, {}
        for p in self.plants:
            src = self.plant_src[p][0]
            r_in = src if self.kind[src] == "reservoir" else self.up[src][0]
            h_in = self.level(r_in, V0[r_in])
            dst = self.plant_dst[p]
            h_out = self.plant[p]["outlet_line"]
            if dst is not None and self.kind[dst] == "reservoir":
                h_out = max(h_out, self.level(dst, V0[dst]))
            head = max(h_in - h_out, 1.0)
            best = 0.0
            main = float(self.plant[p].get("main_loss", [0])[0])       # YAML reads 6e-06 as text
            pens = [float(x) for x in self.plant[p].get("penstock_loss", [0])]
            if loss == "tunnel" and p in FEED_TUNNEL:
                main += float(self.tun[FEED_TUNNEL[p]]["loss_factor"])
            started, Qp, before = [], {}, 0.0
            for g in START_ORDER.get(p, [g for g in UNITS if plant_of(g) == p]):
                curves = self.gen[g]["turb_eff_curves"]
                cur = min(curves, key=lambda c: abs(c["ref"] - head))
                eta = max(cur["y"]) / 100 * max(self.gen[g]["gen_eff_curve"]["y"]) / 100
                cg[g] = 9.81e-3 * head * eta
                if loss:
                    q = float(cur["x"][int(np.argmax(cur["y"]))])
                    pen = self.gen[g].get("penstock", 1) - 1
                    Qp[pen] = Qp.get(pen, 0.0) + q
                    started.append((pen, q, eta))
                    Q = sum(Qp.values())
                    now = sum(9.81e-3 * (head - main * Q ** 2 - pens[pj] * Qp[pj] ** 2) * ej * qj for pj, qj, ej in started)
                    cg[g] = (now - before) / q
                    before = now
                best = max(best, cg[g])
            ep[p] = best / M3S_H
        return cg, ep

    def pq_segments(self, g, c):
        """Convex PQ curve of unit g at conversion c (MW per m3/s at the best point, so net head = c / (9.81e-3 x eta)):
        (pmin, qmin, pbest, qbest, pmax, qmax) from the turbine curve at that head and the generator curve."""
        gd = self.gen[g]
        ge = gd["gen_eff_curve"]
        eta_g = max(ge["y"]) / 100
        cur0 = gd["turb_eff_curves"]
        net = c / (9.81e-3 * max(cur0[0]["y"]) / 100 * eta_g)
        cur = min(cur0, key=lambda cc: abs(cc["ref"] - net))
        net = c / (9.81e-3 * max(cur["y"]) / 100 * eta_g)
        x, y = np.asarray(cur["x"], float), np.asarray(cur["y"], float)

        def power(q):
            pt = 9.81e-3 * net * float(np.interp(q, x, y)) / 100 * q
            return pt * float(np.interp(pt, ge["x"], ge["y"])) / 100

        qb = float(x[int(np.argmax(y))])
        return power(float(x[0])), float(x[0]), power(qb), qb, power(float(x[-1])), float(x[-1])

    def energy_equivalents(self, ep, value="global"):
        """MWh per Mm3 of water in each reservoir, following the main route to the sea: through the plant fed by the
        reservoir if there is one, else through a tunnel, a main river (r_), a bypass (b_) in that order."""
        memo = {}

        def plant_of_res(r):
            for p in self.plants:
                for s in self.plant_src[p]:
                    if s == r or (self.kind[s] == "tunnel" and self.up[s][0] == r):
                        return p
            return None

        def follow(obj, depth=0):
            """EE of water that arrives at obj (reservoir, river, plant outlet...)."""
            if obj is None or depth > 30:
                return 0.0
            k = self.kind[obj]
            if k == "reservoir":
                return ee(obj, depth + 1)
            if k == "river":
                d = self.down.get(obj, [])
                return follow(d[0], depth + 1) if d else 0.0
            if k == "tunnel":
                return follow(self.down[obj][0], depth + 1)
            if k == "plant":
                return ep[obj] + follow(self.plant_dst[obj], depth + 1)
            return 0.0

        def ee(r, depth=0):
            if r in memo:
                return memo[r]
            memo[r] = 0.0
            p = plant_of_res(r)
            if p is not None:
                val = ep[p] + (follow(self.plant_dst[p], depth) if value == "global" else 0.0)
            else:
                outs = self.down.get(r, [])
                pick = ([o for o in outs if self.kind[o] == "tunnel"] + [o for o in outs if o.startswith("r_")]
                        + [o for o in outs if o.startswith("b_")] + outs)
                val = follow(pick[0], depth) if pick else 0.0
                if value != "global" and pick:          # local: only the first plant below
                    val = follow(pick[0], depth)
            memo[r] = val
            return val

        return {r: ee(r) for r in RES}

    def water_potential(self, ep, wv_end):
        """g[obj]: EUR per Mm3 charged to water on its main route from obj to the sea when every plant passed costs its
        own intake water value per MWh, so g[intake] - g[outlet] = e_plant x wv_intake. Bypassing a plant then loses the
        same amount as producing there without the revenue."""
        memo = {}

        def fed_plant(r):
            for p in self.plants:
                for s_ in self.plant_src[p]:
                    if s_ == r or (self.kind[s_] == "tunnel" and self.up[s_][0] == r):
                        return p
            return None

        def follow(obj, depth=0):
            if obj is None or depth > 30:
                return 0.0
            k = self.kind[obj]
            if k == "reservoir":
                return pot(obj, depth + 1)
            if k in ("river", "tunnel"):
                d = self.down.get(obj, [])
                return follow(d[0], depth + 1) if d else 0.0
            if k == "plant":
                return charge(obj) + follow(self.plant_dst[obj], depth + 1)
            return 0.0

        def charge(p):
            return ep[p] * float(wv_end[RES.index(INTAKE[p])])

        def pot(r, depth=0):
            if r in memo:
                return memo[r]
            memo[r] = 0.0
            p = fed_plant(r)
            if p is not None:
                val = charge(p) + follow(self.plant_dst[p], depth)
            else:
                outs = self.down.get(r, [])
                pick = ([o for o in outs if self.kind[o] == "tunnel"] + [o for o in outs if o.startswith("r_")]
                        + [o for o in outs if o.startswith("b_")] + outs)
                val = follow(pick[0], depth) if pick else 0.0
            memo[r] = val
            return val

        return {r: pot(r) for r in RES}, follow


def _river_cost(rv):
    if "flow_cost_const" in rv:
        return float(rv["flow_cost_const"])
    if "flow_cost_curve" in rv:
        c = rv["flow_cost_curve"]
        return float(c["y"][1] / max(c["x"][1], 1e-6))
    return 0.0


def solve_case(sys_, T, i, value="production", time_limit=60.0, gap=1e-3, lp=False, fix_u=None, wv_scale=1.0,
               dump="free", loss=False, pq=False, sc_scale=1.0, node_limit=None):
    """MILP for case i of the tensors T. Returns (u (14, H), pfrac (14, H), status). With lp=True the LP relaxation is
    solved instead and the first array is the effective margin of each unit (EUR/MWh): price - intake water value -
    (shadow value of water in the intake - in the outlet) per MWh, from the duals of the reservoir balances; it is the
    threshold SHOP would see when the network (Vinjevatn room, spill, min flow) binds. fix_u (14, H) fixes the unit
    states (e.g. to the MILP schedule) before the LP, so the duals reflect that commitment. wv_scale multiplies every end
    water value (sensitivity of the network solution to the water value level). With dump="value" a river leaving a
    reservoir also costs the water value it skips (System.water_potential), so plants cannot run and pass the water
    around the plant below at the small bypass cost; with dump="free" only the flow costs of the topology apply. With
    loss=True the conversions include head losses (System.conversions) and an MWh of a later unit costs more water, so
    its share of the intake water value rises by the plant's best conversion over its own. With pq=True the discharge of
    a unit follows its convex PQ curve instead of p / c_g: water at the minimum load, then two slopes to the best point
    and to full load, and the water value is charged on the discharge. sc_scale multiplies the start and stop costs."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix

    G, R = len(UNITS), len(RES)
    rivers, ftun = sys_.rivers, sys_.free_tun
    ptun = [t for t in sys_.tunnels if t not in ftun]
    nR, nT, nP = len(rivers), len(ftun), len(ptun)
    # variable layout per hour: u G | p G | su G | sd G | river nR | free tunnel nT | plant tunnel nP | V R |
    #                           over R | under R | minf short 6 | minv short 3
    off = {}
    k = 0
    for name, n in (("u", G), ("p", G), ("su", G), ("sd", G), ("f", nR), ("t", nT), ("pt", nP), ("V", R),
                    ("over", R), ("under", R), ("mf", len(MINF_COLS)), ("mv", len(MINV_COLS)),
                    ("s1", G if pq else 0), ("s2", G if pq else 0)):
        off[name] = (k, n)
        k += n
    nv = k
    N = nv * H

    def ix(name, j, h):
        return h * nv + off[name][0] + j

    V0 = {r: float(T["VOL"][i, 0, RES.index(r)]) for r in RES}
    cg, ep = sys_.conversions(V0, loss)
    wv_ratio = {g: ep[plant_of(g)] * M3S_H / cg[g] for g in UNITS}
    pq_seg = {g: sys_.pq_segments(g, cg[g]) for g in UNITS} if pq else {}
    EE = sys_.energy_equivalents(ep, value)
    P = T["P"][i].astype(np.float64)
    wv_end = T["WV"][i, 7] * wv_scale
    INF = T["INF"][i]
    MINF, MINV = T["MINF"][i], T["MINV"][i]

    c = np.zeros(N)
    lb = np.zeros(N)
    ub = np.full(N, np.inf)
    integ = np.zeros(N)
    rows, cols, vals, lo, hi = [], [], [], [], []
    nrow = [0]

    def add(entries, l, u):
        r = nrow[0]
        for j, v in entries:
            rows.append(r)
            cols.append(j)
            vals.append(v)
        lo.append(l)
        hi.append(u)
        nrow[0] += 1

    gi = {g: j for j, g in enumerate(UNITS)}
    ri = {r: j for j, r in enumerate(RES)}
    bal = np.zeros((R, H), np.int64)                     # row index of each reservoir balance
    rvi = {r: j for j, r in enumerate(rivers)}
    dump_cost = {}
    if dump == "value":
        pot, follow = sys_.water_potential(ep, wv_end)
        for rname in rivers:
            src = [u for u in sys_.up.get(rname, []) if sys_.kind[u] == "reservoir"]
            if src:
                dump_cost[rname] = max(0.0, pot[src[0]] - follow(rname)) * M3S_H
    for h in range(H):
        for j, g in enumerate(UNITS):
            gd = sys_.gen[g]
            q = [cc["x"] for cc in gd["turb_eff_curves"]]
            pmax = min(gd["p_max"], cg[g] * max(x[-1] for x in q))
            pmin = min(gd["p_min"], pmax)
            integ[ix("u", j, h)] = 1
            ub[ix("u", j, h)] = 1
            if fix_u is not None and np.isfinite(fix_u[j, h]):
                lb[ix("u", j, h)] = ub[ix("u", j, h)] = float(fix_u[j, h])
            ub[ix("su", j, h)] = 1
            ub[ix("sd", j, h)] = 1
            c[ix("p", j, h)] = -P[h] + (float(wv_end[RES.index(INTAKE[plant_of(g)])]) * wv_ratio[g] if value == "production" else 0.0)
            c[ix("su", j, h)] = gd["startcost_const"] * sc_scale
            c[ix("sd", j, h)] = gd.get("stopcost_const", 0) * sc_scale
            add([(ix("p", j, h), 1), (ix("u", j, h), -pmax)], -np.inf, 0)
            add([(ix("p", j, h), 1), (ix("u", j, h), -pmin)], 0, np.inf)
            if pq:
                p0, q0, p1, q1, p2, q2 = pq_seg[g]
                charge = float(wv_end[RES.index(INTAKE[plant_of(g)])]) * ep[plant_of(g)] * M3S_H       # EUR per m3/s x h
                c[ix("p", j, h)] = -P[h]
                c[ix("u", j, h)] += charge * q0
                c[ix("s1", j, h)] = charge * (q1 - q0) / (p1 - p0)
                c[ix("s2", j, h)] = charge * (q2 - q1) / (p2 - p1)
                add([(ix("p", j, h), 1), (ix("u", j, h), -p0), (ix("s1", j, h), -1), (ix("s2", j, h), -1)], 0, 0)
                add([(ix("s1", j, h), 1), (ix("u", j, h), -(p1 - p0))], -np.inf, 0)
                add([(ix("s2", j, h), 1), (ix("u", j, h), -(p2 - p1))], -np.inf, 0)
            if h > 0:
                add([(ix("su", j, h), 1), (ix("u", j, h), -1), (ix("u", j, h - 1), 1)], 0, np.inf)
                add([(ix("sd", j, h), 1), (ix("u", j, h - 1), -1), (ix("u", j, h), 1)], 0, np.inf)
        for a, b in ORDER:
            add([(ix("u", gi[a], h), 1), (ix("u", gi[b], h), -1)], 0, np.inf)
        for j, rname in enumerate(rivers):
            rv = sys_.riv.get(rname, {})
            c[ix("f", j, h)] = _river_cost(rv) + dump_cost.get(rname, 0.0)
            ub[ix("f", j, h)] = float(rv.get("max_flow_const", 1e4))
        for j in range(nT):
            lb[ix("t", j, h)] = -TUN_MAX
            ub[ix("t", j, h)] = TUN_MAX
        for j in range(nP):
            ub[ix("pt", j, h)] = TUN_MAX
        for j, r in enumerate(RES):
            c[ix("over", j, h)] = PEN_VOL
            c[ix("under", j, h)] = PEN_VOL
            mx = float(sys_.res[r]["max_vol"])
            add([(ix("V", j, h), 1), (ix("over", j, h), -1)], -np.inf, mx)
            add([(ix("V", j, h), 1), (ix("under", j, h), 1)], 0, np.inf)
        for j, col in enumerate(MINF_COLS):
            c[ix("mf", j, h)] = PEN_FLOW
            add([(ix("f", rvi[col], h), 1), (ix("mf", j, h), 1)], float(MINF[h, j]), np.inf)
        for j, col in enumerate(MINV_COLS):
            c[ix("mv", j, h)] = PEN_VOL
            add([(ix("V", ri[col], h), 1), (ix("mv", j, h), 1)], float(MINV[h, j]), np.inf)

    def plant_q(p, h):
        """(index, coefficient) list for the plant discharge in m3/s."""
        if pq:
            out = []
            for g in UNITS:
                if plant_of(g) == p:
                    p0, q0, p1, q1, p2, q2 = pq_seg[g]
                    out += [(ix("u", gi[g], h), q0), (ix("s1", gi[g], h), (q1 - q0) / (p1 - p0)),
                            (ix("s2", gi[g], h), (q2 - q1) / (p2 - p1))]
            return out
        return [(ix("p", gi[g], h), 1.0 / cg[g]) for g in UNITS if plant_of(g) == p]

    def inflow_terms(obj, h):
        """Water arriving at obj from upstream objects (rivers, plants, tunnels), m3/s, as (index, coef) terms."""
        out = []
        for u in sys_.up.get(obj, []):
            k_ = sys_.kind[u]
            if k_ == "river":
                out.append((ix("f", rvi[u], h), 1.0))
            elif k_ == "plant":
                out += plant_q(u, h)
            elif k_ == "tunnel" and u in ftun:
                out.append((ix("t", ftun.index(u), h), 1.0))
        return out

    for h in range(H):
        # aggregating rivers: f = sum of inputs + own inflow
        for rname in sys_.agg:
            terms = [(ix("f", rvi[rname], h), 1.0)] + [(j, -v) for j, v in inflow_terms(rname, h)]
            own = float(INF[h, INFLOW_COLS.index(rname)]) if rname in INFLOW_COLS else 0.0
            add(terms, own, own)
        # plants fed by tunnels: discharge = sum of plant tunnel flows
        for p in sys_.plants:
            tsrc = [s for s in sys_.plant_src[p] if s in ptun]
            if tsrc:
                add(plant_q(p, h) + [(ix("pt", ptun.index(s), h), -1.0) for s in tsrc], 0, 0)
        # reservoir balances: V_h - V_{h-1} - 0.0036 (in - out) = 0.0036 inflow
        for r in RES:
            j = ri[r]
            terms = [(ix("V", j, h), 1.0)]
            if h > 0:
                terms.append((ix("V", j, h - 1), -1.0))
            ins = inflow_terms(r, h)
            outs = []
            for d in sys_.down.get(r, []):
                k_ = sys_.kind[d]
                if k_ == "river":
                    outs.append((ix("f", rvi[d], h), 1.0))
                elif k_ == "plant":
                    outs += plant_q(d, h)
                elif k_ == "tunnel":
                    outs.append((ix("t", ftun.index(d), h), 1.0) if d in ftun else (ix("pt", ptun.index(d), h), 1.0))
            terms += [(jj, -M3S_H * v) for jj, v in ins] + [(jj, M3S_H * v) for jj, v in outs]
            rhs = M3S_H * float(INF[h, INFLOW_COLS.index(r)]) + (V0[r] if h == 0 else 0.0)
            bal[j, h] = nrow[0]
            add(terms, rhs, rhs)
    # end value of water
    if value != "production":
        for j, r in enumerate(RES):
            c[ix("V", j, H - 1)] -= float(wv_end[j]) * EE[r]

    A = coo_matrix((vals, (rows, cols)), shape=(nrow[0], N)).tocsr()
    if lp:
        return _solve_lp(sys_, A, np.array(lo), np.array(hi), c, lb, ub, bal, cg, wv_end, P, nv, off, G, wv_ratio)
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit, "mip_rel_gap": gap, "disp": False,
                        # a node limit stops the search at the same point on every machine (a time limit does not)
                        **({} if node_limit is None else {"node_limit": node_limit})})
    u = np.full((G, H), np.nan, np.float32)
    pf = np.full((G, H), np.nan, np.float32)
    if res.x is not None:
        x = res.x.reshape(H, nv)
        u = x[:, off["u"][0]:off["u"][0] + G].T.round().astype(np.float32)
        pm = np.array([sys_.gen[g]["p_max"] for g in UNITS])[:, None]
        pf = (x[:, off["p"][0]:off["p"][0] + G].T / pm).astype(np.float32)
    return u, pf, res.status


def _solve_lp(sys_, A, lo, hi, c, lb, ub, bal, cg, wv_end, P, nv, off, G, wv_ratio):
    from scipy.optimize import linprog
    from scipy.sparse import vstack
    eq = lo == hi
    up = ~eq & np.isfinite(hi)
    dn = ~eq & np.isfinite(lo)
    A_ub = vstack([A[up], -A[dn]]).tocsr()
    b_ub = np.concatenate([hi[up], -lo[dn]])
    eq_idx = np.cumsum(eq) - 1                           # row -> position among equality rows
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A[eq], b_eq=lo[eq], bounds=np.c_[lb, ub], method="highs")
    marg = np.full((G, H), np.nan, np.float32)
    sh = np.full((len(SHADOW_RES), H), np.nan, np.float32)
    pf = np.full((G, H), np.nan, np.float32)
    if res.status == 0:
        v = -res.eqlin.marginals[eq_idx[bal]]            # (R, H) EUR per Mm3 of extra water
        for k, (r, g) in enumerate(SHADOW_RES):          # in EUR per MWh of the plant below the reservoir
            sh[k] = v[RES.index(r)] * M3S_H / cg[g]
        x = res.x.reshape(H, nv)
        pm = np.array([sys_.gen[g]["p_max"] for g in UNITS])[:, None]
        pf = (x[:, off["p"][0]:off["p"][0] + G].T / pm).astype(np.float32)
        for j, g in enumerate(UNITS):
            p = plant_of(g)
            src = sys_.plant_src[p][0]
            r_in = src if sys_.kind[src] == "reservoir" else sys_.up[src][0]
            dst = sys_.plant_dst[p]
            while dst is not None and sys_.kind[dst] == "river":          # Lio -> r_Vest_Vassdraget -> Bandak
                d = sys_.down.get(dst, [])
                dst = d[0] if d else None
            v_out = v[RES.index(dst)] if dst is not None else 0.0
            w = (v[RES.index(r_in)] - v_out) * M3S_H / cg[g]
            marg[j] = (P - float(wv_end[RES.index(INTAKE[p])]) * wv_ratio[g] - w).astype(np.float32)
    return marg, pf, res.status, sh


CHUNKS = 1024   # tasks of solve_cases (a few cases each)


def solve_cases(topo, T, idx, value="production", time_limit=60.0, gap=1e-3, n_jobs=-1, lp=False, shadows=False,
                fix_u=None, wv_scale=1.0, dump="free", loss=False, pq=False, sc_scale=1.0, node_limit=None):
    """Solve cases idx in parallel processes. Returns u (n, 14, H), pfrac (n, 14, H), status (n,) (with lp=True the
    first array is the effective margin, see solve_case)."""
    from joblib import Parallel, delayed

    def run(Tc, fu):
        s = System(topo)
        return [solve_case(s, Tc, j, value, time_limit, gap, lp, None if fu is None else fu[j], wv_scale, dump, loss, pq, sc_scale,
                           node_limit) for j in range(len(Tc["P"]))]

    # small tasks that carry only the tensors of their own cases: a few cases take much longer than the rest, and with
    # large chunks the other workers sit idle at the end. Every case is solved on its own, so the result is the same.
    idx = np.asarray(idx)
    chunks = np.array_split(idx, max(1, min(len(idx), CHUNKS)))
    keys = ("VOL", "P", "WV", "INF", "MINF", "MINV")
    parts = Parallel(n_jobs=n_jobs)(delayed(run)({k: T[k][ch] for k in keys}, None if fix_u is None else fix_u[ch])
                                    for ch in chunks if len(ch))
    flat = [r for p in parts for r in p]
    out = (np.stack([r[0] for r in flat]), np.stack([r[1] for r in flat]), np.array([r[2] for r in flat]))
    return out + (np.stack([r[3] for r in flat]),) if lp and shadows else out
