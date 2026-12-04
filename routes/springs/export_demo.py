"""Add a "bear" entry to a copy of the company's live demo player (../../live_demo.html stays untouched).

The bear record has the same shape as the page's cloth and rope records (`x`, `edges`, `L`, `p`, `art`)
plus what a 3D body needs: per-anchor neighbour lists and coefficients for the affine frames (`nb`,
`no`, `cj`, the 3D version of the cloth's `ng`/`ps`) and the creep pre-strain `e0`. The JavaScript is
patched minimally: the rope's bending term only runs for the rope, `maps` gets a bear branch, `step`
gets the creep law when `p.rate > 0`, and a Bear button. Coordinates: the page is z up with the table
at z = 0, so bear (x, y, z) -> (x - cx, -(z - cz), y - table_y) (a proper rotation).

Usage: .venv/bin/python -I export_demo.py [--variant full --mode onearm --test 4]
Writes demo/live_demo_bear.html.
"""
import argparse
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import body as B  # noqa: E402
import model as M  # noqa: E402
import splats as SP  # noqa: E402
import d360  # noqa: E402

SRC = HERE.parent.parent / "live_demo.html"
A = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # y-up -> z-up rotation


def b64(x, dtype):
    return base64.b64encode(np.ascontiguousarray(np.asarray(x, dtype=dtype)).tobytes()).decode()


def bear_record(variant, mode, k):
    fit = json.loads((HERE / "fits" / variant / f"{mode}_test{k}.json").read_text())
    cfg = M.Config(**{f: fit["config"][f] for f in ("K", "radius_factor", "min_degree", "skin_m", "skin_reg", "attach_min",
                                                     "creep", "push")})
    p = fit["params"]
    s = d360.load_session("163-bear", k)
    start, grip = d360.model_inputs(s)
    prep = M.prepare(start, grip, cfg)
    b = prep.body
    gs = p.get("gscale", 1.0)
    L, e0 = b.rest_lengths(p["k"], p["compression"], p["hardening"], gs)
    off = np.array([b.X[:, 0].mean(), b.table_y, b.X[:, 2].mean()])
    to_page = lambda X: (X - off) @ A.T
    X = to_page(b.X)
    assert abs(X[:, 2].min()) < 1e-12  # contact anchors on the page's table plane z = 0
    nb, Minv = B.frame_coeffs(b.X, b.edges, cfg.skin_reg)
    no, flat, cj = [0], [], []
    for a in range(len(X)):
        D = b.X[nb[a]] - b.X[a]
        C = (D @ Minv[a].T) @ A.T  # coefficient vectors c_j = Minv d_j, rotated into page coordinates
        flat += [int(x) for x in nb[a]]
        cj += C.reshape(-1).tolist()
        no.append(len(flat))
    g0 = SP.SplatArchive(k).load(0)
    I, W = SP.anchor_weights(g0["mean"], b.X, b.solid, m=cfg.skin_m)
    top = np.argsort(-W, axis=1)[:, :4]  # the page blends 4 anchors per Gaussian
    I4 = np.take_along_axis(I, top, 1)
    W4 = np.take_along_axis(W, top, 1)
    W4 /= W4.sum(1, keepdims=True)
    cov = np.einsum("ij,njk,lk->nil", A, g0["cov"], A)
    cov6 = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    rgba = np.concatenate([g0["rgb"] * 255, g0["alpha"][:, None] * 255], 1).round().clip(0, 255)
    ns = M.substeps_for(prep, p)
    rec = dict(kind="bear", x=X.reshape(-1).tolist(), edges=b.edges.reshape(-1).tolist(), L=L.tolist(), e0=e0.tolist(),
               nb=flat, no=no, cj=cj,
               p=dict(k=p["k"], mu=p["mu"], drag=p["drag"], bend=0.0, compression=p["compression"], hardening=p["hardening"],
                      maxdt=(1 / 30) / ns, gravity=9.81 * gs, table=0.0, rate=p["rate"] if cfg.creep else 0.0,
                      **{"yield": p["yield"]}),
               art=dict(n=int(len(g0["mean"])), p=b64(to_page(g0["mean"]), "<f4"), cov=b64(cov6, "<f4"),
                        rgba=b64(rgba, "u1"), bind=b64(I4, "u1"), w=b64(W4, "<f4")))
    assert len(X) < 256  # bind is Uint8 in the page
    info = (f"Bear: the springs route's fitted model ({variant}, fold {mode} test {k}: fitted on sessions "
            f"{fit['meta']['train_sessions']}, shape from session {k} frame 0). {len(X)} anchors, {len(b.edges)} springs, "
            f"k={p['k']:.0f}, drag={p['drag']:.0f}/s, mu={p['mu']:.2f}.")
    return rec, info


def patch(html, rec, info):
    def sub(old, new, count=1):
        nonlocal html
        assert html.count(old) == count, (old[:60], html.count(old))
        html = html.replace(old, new)
    sub('const MODELS={', 'const MODELS={"bear":' + json.dumps(rec, separators=(",", ":")) + ",")
    sub("else{for(let i=1;i<this.n-1;i++){let j=i*3,ux=", "else if(m.kind==='rope'){for(let i=1;i<this.n-1;i++){let j=i*3,ux=")
    sub("reset(){this.q.set(this.X);this.v.fill(0);this.a.fill(0);this.t=0}",
        "reset(){this.q.set(this.X);this.v.fill(0);this.a.fill(0);this.t=0;this.L.set(this.m.L)}\n"
        " creep(h){const {q,L,edges,m}=this,p=m.p,e0=m.e0,s=Math.min(1,p.rate*h),y=p.yield;for(let i=0;i<L.length;i++){"
        "let u=3*edges[2*i],v=3*edges[2*i+1],x=q[v]-q[u],yy=q[v+1]-q[u+1],z=q[v+2]-q[u+2],l=Math.sqrt(x*x+yy*yy+z*z),"
        "R=L[i]*(1+e0[i]);if(l>R*(1+y))R+=s*(l-R*(1+y));else if(l<R*(1-y))R+=s*(l-R*(1-y));else continue;L[i]=R/(1+e0[i])}}")
    sub("\n this.t+=h}", "\n if(this.m.kind==='bear'&&this.m.p.rate>0)this.creep(h);\n this.t+=h}")
    sub("for(let i=0;i<(m.kind==='cloth'?n:n-1);i++){let k=12*i,j=3*i;\n if(m.kind==='cloth'){",
        "for(let i=0;i<(m.kind==='rope'?n-1:n);i++){let k=12*i,j=3*i;\n"
        " if(m.kind==='bear'){for(let d=0;d<3;d++)for(let c=0;c<3;c++)F[k+4*d+c]=d===c?1:0;"
        "for(let jj=m.no[i];jj<m.no[i+1];jj++){let b=3*m.nb[jj];for(let d=0;d<3;d++){let dx=q[b+d]-q[j+d]-(X[b+d]-X[j+d]);"
        "for(let c=0;c<3;c++)F[k+4*d+c]+=dx*m.cj[3*jj+c]}}}\n else if(m.kind==='cloth'){")
    sub("near.slice(0,body.m.kind==='cloth'?2:1)", "near.slice(0,({cloth:2,rope:1,bear:4})[body.m.kind])")
    sub("$('modelinfo').textContent=(kind==='cloth'?", "$('modelinfo').textContent=(kind==='bear'?" + json.dumps(info) + ":kind==='cloth'?")
    sub('<button id="rope" aria-pressed="false">Rope</button>',
        '<button id="rope" aria-pressed="false">Rope</button><button id="bear" aria-pressed="false">Bear</button>')
    sub("$('rope').setAttribute('aria-pressed',body.m.kind==='rope')",
        "$('rope').setAttribute('aria-pressed',body.m.kind==='rope');$('bear').setAttribute('aria-pressed',body.m.kind==='bear')")
    sub("body.m.kind==='rope'?'Grab end':'Grab corner'", "body.m.kind==='rope'?'Grab end':body.m.kind==='bear'?'Grab limb':'Grab corner'")
    sub("$('rope').onclick=()=>start('rope');", "$('rope').onclick=()=>start('rope');$('bear').onclick=()=>start('bear');")
    sub("Pick up the cloth or rope.", "Pick up the cloth, rope or bear.")
    sub("<title>Cloth & rope · Live manipulation</title>", "<title>Cloth, rope & bear · Live manipulation</title>")
    return html


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    ap.add_argument("--mode", default="onearm")
    ap.add_argument("--test", type=int, default=4)
    a = ap.parse_args()
    rec, info = bear_record(a.variant, a.mode, a.test)
    html = patch(SRC.read_text(), rec, info)
    out = HERE / "demo" / "live_demo_bear.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    print(out, f"{len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
