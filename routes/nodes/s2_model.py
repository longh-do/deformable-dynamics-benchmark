"""Stage 2 predictor: a small transformer over node tokens, gripper tokens and one global token that
moves the node state (rigid pose + body-frame node displacements, see s2_data.py) forward in time.

Every input is expressed in the object's current body frame (given by the current rigid pose), plus
the up direction and the table height, so the model does not depend on where the bear sits on the
table or which way it faces. One call goes from frame t to the C frames t + s, ..., t + C s (s =
stride) at once ("chunked" autoregression: fewer sequential calls per rollout); it sees the gripper
at all of those frames.

  global token  -> C rigid increments relative to the current pose: rotation (axis-angle, body frame,
                   about the node centroid) and centroid shift (body frame)
  node tokens   -> C body-frame node displacement increments relative to the current displacement
"""
import torch
import torch.nn as nn

POS_S, VEL_S = 10.0, 100.0  # feature scales: positions in 10 cm units, motion in cm


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1),
                        torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def expmap(w):
    """Rodrigues, (..., 3) -> (..., 3, 3), safe at 0."""
    th2 = (w * w).sum(-1, keepdim=True).unsqueeze(-1)
    th = torch.sqrt(th2 + 1e-12)
    K = skew(w)
    a = torch.where(th2 < 1e-8, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(th2 < 1e-8, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th2 + 1e-12))
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(K.shape)
    return eye + a * K + b * (K @ K)


def logmap(R):
    """(..., 3, 3) -> (..., 3) rotation vectors (angles below pi)."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    c = ((tr - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
    th = torch.acos(c)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = torch.sin(th)
    f = torch.where(th < 1e-4, 0.5 + th**2 / 12, th / (2 * s.clamp_min(1e-12)))
    return v * f.unsqueeze(-1)


class NodeStepper(nn.Module):
    def __init__(self, d=128, layers=4, heads=4, arms=2, chunk=4, dropout=0.0, grasp_mem=False, restpos=True, prior=False):
        super().__init__()
        self.arms, self.C, self.grasp_mem, self.restpos, self.prior = arms, chunk, grasp_mem, restpos, prior
        C = chunk
        # rest pos, U, dU, height, near-table flag, per arm: offset to tip now and at the chunk end (+ distances)
        n_node = 3 + 3 + 3 + 1 + 1 + arms * (3 + 1 + 3 + 1) + (arms * 8 if grasp_mem else 0) + (3 * C if prior else 0)
        # tip rel. centroid at t..t+Cs, previous motion, rotation 6D now and at the end, openings and closed flags t..t+Cs, present
        n_grip = 3 * (C + 1) + 3 + 6 + 6 + 2 * (C + 1) + 1
        n_glob = 3 + 1 + 3 + 3 + (6 * C if prior else 0)  # up (body), centroid height, last rigid motion, prior increments
        mlp = lambda n: nn.Sequential(nn.Linear(n, d), nn.GELU(), nn.Linear(d, d))
        self.enc_node, self.enc_grip, self.enc_glob = mlp(n_node), mlp(n_grip), mlp(n_glob)
        self.type_emb = nn.Parameter(torch.zeros(3, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_node = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3 * C))
        self.out_glob = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 6 * C))
        for head in (self.out_node, self.out_glob):  # start as "nothing moves"
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, g, R, t, U, R_prev, t_prev, U_prev, tips, tip_prev, grot, grot_end, opens, closed, present, table_y, gmem=None,
                prior=None):
        """One chunk for a batch.

        g (B, K, 3) frame-0 node positions; R (B, 3, 3), t (B, 3) current rigid pose; U (B, K, 3) body-frame
        node displacements; *_prev the same one stride earlier; tips (B, C+1, A, 3) fingertips at t, t + s,
        ..., t + C s; tip_prev (B, A, 3) at t - s; grot, grot_end (B, A, 3, 3) gripper rotation at t and
        t + C s; opens, closed (B, C+1, A) opening and closed flag at those frames; present (B, A);
        table_y (B,). Returns lists (length C) of R (B, 3, 3), t (B, 3), U (B, K, 3)."""
        B, K, _ = g.shape
        C = self.C
        gbar = g.mean(1)  # (B, 3) rest centroid
        Rt = R.transpose(1, 2)
        body = lambda v: torch.einsum("bij,b...j->b...i", Rt, v)  # world vector -> body frame
        p = torch.einsum("bij,bkj->bki", R, g + U) + t[:, None]  # node world positions
        c = torch.einsum("bij,bj->bi", R, gbar) + t  # world position of the rest centroid
        h = (p[..., 1] - table_y[:, None]).unsqueeze(-1)
        rel_now = body(tips[:, 0, None] - p[:, :, None])  # (B, K, A, 3)
        rel_end = body(tips[:, -1, None] - p[:, :, None])
        node_f = [(g - gbar[:, None]) * POS_S * float(self.restpos), U * POS_S * 10, (U - U_prev) * VEL_S, h * POS_S, (h < 0.01).float(),
                  (rel_now * POS_S).flatten(2), rel_now.norm(dim=-1) * POS_S,
                  (rel_end * POS_S).flatten(2), rel_end.norm(dim=-1) * POS_S]
        if self.grasp_mem:  # gmem (B, K, A, 8): world targets now/at chunk end if rigidly held, start distance, active
            tg_now, tg_end = body(gmem[..., 0:3] - p[:, :, None]), body(gmem[..., 3:6] - p[:, :, None])
            node_f += [(tg_now * POS_S).flatten(2), (tg_end * POS_S).flatten(2), gmem[..., 6] * POS_S, gmem[..., 7]]
        if self.prior:  # prior (B, C, 6) rigid increments, (B, K, C, 3) node increments, body frame
            node_f += [(prior[1] * VEL_S).flatten(2)]
        node_f = torch.cat(node_f, -1)
        tip_c = body(tips - c[:, None, None])  # (B, C+1, A, 3)
        rot6 = lambda Rg: torch.einsum("bij,bajk->baik", Rt, Rg)[..., :2].flatten(-2)
        grip_f = torch.cat([tip_c.permute(0, 2, 1, 3).flatten(2) * POS_S, body(tips[:, 0] - tip_prev) * VEL_S,
                            rot6(grot), rot6(grot_end), opens.permute(0, 2, 1) * 10, closed.permute(0, 2, 1).float(),
                            present[..., None].float()], -1)
        up_b = Rt[:, :, 1]  # body-frame coordinates of the world up axis (+y)
        dR = logmap(R_prev.transpose(1, 2) @ R)
        glob_f = [up_b, (c[:, 1:2] - table_y[:, None]) * POS_S, dR * 10, body(t - t_prev) * VEL_S]
        if self.prior:
            glob_f += [(prior[0] * torch.tensor([10.0] * 3 + [VEL_S] * 3).to(g)).flatten(1)]
        glob_f = torch.cat(glob_f, -1)
        x = torch.cat([self.enc_node(node_f) + self.type_emb[0], self.enc_grip(grip_f) + self.type_emb[1],
                       self.enc_glob(glob_f)[:, None] + self.type_emb[2]], 1)
        pad = torch.cat([torch.zeros(B, K, dtype=torch.bool, device=g.device), ~present,
                         torch.zeros(B, 1, dtype=torch.bool, device=g.device)], 1)
        y = self.tf(x, src_key_padding_mask=pad)
        du = self.out_node(y[:, :K]).view(B, K, C, 3) / VEL_S
        rig = self.out_glob(y[:, -1]).view(B, C, 6)
        dth, dc = rig[..., :3] / 10, rig[..., 3:] / VEL_S
        if self.prior:  # learned corrections on top of the prior's increments (cumulative from the chunk start)
            dth, dc, du = dth + prior[0][..., :3], dc + prior[0][..., 3:], du + prior[1]
        Rs, ts, Us = [], [], []
        for j in range(C):
            R_new = R @ expmap(dth[:, j])
            t_new = c + torch.einsum("bij,bj->bi", R, dc[:, j]) - torch.einsum("bij,bj->bi", R_new, gbar)
            Rs.append(R_new), ts.append(t_new), Us.append(U + du[:, :, j])
        return Rs, ts, Us


class NodeGNN(nn.Module):
    """Local alternative to NodeStepper: message passing over each node's k nearest nodes (frame-0
    graph) with relative geometry only. No node is told where on the bear it sits; it sees its own
    displacement and velocity, its height above the table, the gripper relative to itself (offsets now
    and at the chunk end, opening/closed, grasp memory), and its neighbours' relative rest and current
    offsets. A global latent node (pooled each round) carries whole-body information and predicts the
    rigid increments; node latents predict the body-frame displacement increments. Same call
    signature and outputs as NodeStepper."""

    def __init__(self, d=64, layers=4, arms=2, chunk=4, k=8, grasp_mem=True, dropout=0.0, prior=False, rigid_simple=False, **_):
        super().__init__()
        self.arms, self.C, self.k, self.grasp_mem, self.prior, self.rigid_simple = arms, chunk, k, grasp_mem, prior, rigid_simple
        C = chunk
        n_node = 3 + 3 + 1 + 1 + 3 + arms * (3 + 1 + 3 + 1 + 3 * C + 3) + (arms * 8 if grasp_mem else 0) + (3 * C if prior else 0)
        n_edge = 3 + 1 + 3 + 1 + 1
        n_glob = 3 + 1 + 3 + 3 + arms * (3 * C + 3) + (6 * C if prior else 0)
        mlp = lambda n, o=d: nn.Sequential(nn.Linear(n, d), nn.GELU(), nn.Linear(d, o))
        self.enc_node, self.enc_edge, self.enc_glob = mlp(n_node), mlp(n_edge), mlp(n_glob)
        self.msg = nn.ModuleList([mlp(3 * d) for _ in range(layers)])
        self.upd = nn.ModuleList([mlp(3 * d) for _ in range(layers)])
        self.gup = nn.ModuleList([mlp(2 * d) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.out_node = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3 * C))
        self.out_glob = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 6 * C))
        heads = [self.out_node, self.out_glob]
        if rigid_simple:  # optional low-capacity rigid head: a few physical inputs only (no pooled node latents)
            self.simple_glob = nn.Sequential(nn.Linear(n_glob + arms * 3, 32), nn.GELU(), nn.Linear(32, 6 * C))
            heads.append(self.simple_glob)
        for head in heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, g, R, t, U, R_prev, t_prev, U_prev, tips, tip_prev, grot, grot_end, opens, closed, present, table_y, gmem=None,
                prior=None):
        B, K, _ = g.shape
        C, A = self.C, self.arms
        gbar = g.mean(1)
        Rt = R.transpose(1, 2)
        body = lambda v: torch.einsum("bij,b...j->b...i", Rt, v)
        p = torch.einsum("bij,bkj->bki", R, g + U) + t[:, None]
        c = torch.einsum("bij,bj->bi", R, gbar) + t
        h = (p[..., 1] - table_y[:, None]).unsqueeze(-1)
        up_b = Rt[:, :, 1]
        pres = present.float()[:, None, :, None]  # (B, 1, A, 1)
        rel_now = body(tips[:, 0, None] - p[:, :, None])  # (B, K, A, 3)
        rel_end = body(tips[:, -1, None] - p[:, :, None])
        gmove = body(tips[:, 1:] - tips[:, :1]).permute(0, 2, 1, 3).flatten(2)  # (B, A, 3C) gripper motion over the chunk
        gstat = torch.stack([opens[:, 0], closed[:, 0].float(), closed[:, -1].float()], -1)  # (B, A, 3)
        node_f = [U * POS_S * 10, (U - U_prev) * VEL_S, h * POS_S, (h < 0.01).float(), up_b[:, None].expand(B, K, 3),
                  (rel_now * POS_S * pres).flatten(2), (rel_now.norm(dim=-1, keepdim=True) * POS_S * pres).flatten(2),
                  (rel_end * POS_S * pres).flatten(2), (rel_end.norm(dim=-1, keepdim=True) * POS_S * pres).flatten(2),
                  (gmove * VEL_S * pres[:, 0])[:, None].expand(B, K, -1, -1).flatten(2),
                  (gstat * torch.tensor([10.0, 1.0, 1.0]).to(g) * pres[:, 0])[:, None].expand(B, K, -1, -1).flatten(2)]
        if self.grasp_mem:
            tg_now, tg_end = body(gmem[..., 0:3] - p[:, :, None]), body(gmem[..., 3:6] - p[:, :, None])
            node_f += [(tg_now * POS_S).flatten(2), (tg_end * POS_S).flatten(2), gmem[..., 6] * POS_S, gmem[..., 7]]
        if self.prior:
            node_f += [(prior[1] * VEL_S).flatten(2)]
        x = self.enc_node(torch.cat(node_f, -1))
        # frame-0 k-nearest-node graph (all batch items of a call share the node set)
        g0 = g[0]
        nbr = torch.cdist(g0, g0).topk(self.k + 1, largest=False).indices[:, 1:]  # (K, k)
        src = nbr.reshape(-1)
        dst = torch.arange(K, device=g.device).repeat_interleave(self.k)
        rest = g[:, src] - g[:, dst]  # (B, E, 3), body frame = frame-0 frame
        cur = (g + U)[:, src] - (g + U)[:, dst]
        rn, cn = rest.norm(dim=-1, keepdim=True), cur.norm(dim=-1, keepdim=True)
        e = self.enc_edge(torch.cat([rest * POS_S, rn * POS_S, cur * POS_S, cn * POS_S, (cn - rn) * VEL_S], -1))
        dR = logmap(R_prev.transpose(1, 2) @ R)
        glob_f = torch.cat([up_b, (c[:, 1:2] - table_y[:, None]) * POS_S, dR * 10, body(t - t_prev) * VEL_S,
                            (torch.cat([gmove * VEL_S, gstat * torch.tensor([10.0, 1.0, 1.0]).to(g)], -1) * pres[:, 0]).flatten(1)]
                           + ([(prior[0] * torch.tensor([10.0] * 3 + [VEL_S] * 3).to(g)).flatten(1)] if self.prior else []), -1)
        z = self.enc_glob(glob_f)  # (B, d)
        for msg, upd, gup, nrm in zip(self.msg, self.upd, self.gup, self.norm):
            m = msg(torch.cat([x[:, dst], x[:, src], e], -1))  # (B, E, d)
            e = e + m
            agg = torch.zeros_like(x).index_add_(1, dst, m) / self.k
            x = nrm(x + self.drop(upd(torch.cat([x, agg, z[:, None].expand(-1, K, -1)], -1))))
            z = z + gup(torch.cat([z, x.mean(1)], -1))
        du = self.out_node(x).view(B, K, C, 3) / VEL_S
        if self.rigid_simple:  # glob_f + fingertip positions relative to the centroid (body frame)
            rig = self.simple_glob(torch.cat([glob_f, (body(tips[:, 0] - c[:, None]) * POS_S * pres[:, 0]).flatten(1)], -1)).view(B, C, 6)
        else:
            rig = self.out_glob(z).view(B, C, 6)
        dth, dc = rig[..., :3] / 10, rig[..., 3:] / VEL_S
        if self.prior:
            dth, dc, du = dth + prior[0][..., :3], dc + prior[0][..., 3:], du + prior[1]
        Rs, ts, Us = [], [], []
        for j in range(C):
            R_new = R @ expmap(dth[:, j])
            t_new = c + torch.einsum("bij,bj->bi", R, dc[:, j]) - torch.einsum("bij,bj->bi", R_new, gbar)
            Rs.append(R_new), ts.append(t_new), Us.append(U + du[:, :, j])
        return Rs, ts, Us
