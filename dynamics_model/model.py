"""Latent-conditioned rigid-body dynamics model.

    point cloud (action frame) --encoder--> 128-d feature
    [feature, action (p_z, F, T), latent z]  --3-layer MLP (hidden 256)--> 6-DoF motion

The output is the block's rigid motion caused by the push, in the action frame: an axis-angle
rotation about the frame origin (the contact point on the table) and a translation.

Encoders (all see the push-conditioning c = [action, latent]; the head always sees it too):
  pointnet        per-point MLP + max pool; c only enters in the head (late fusion)
  pointnet_early  c is appended to every point before the per-point MLP, so the pooled feature
                  depends on the push (early fusion)
  cross_attn      per-point features; a query built from c attends over the points
                  ("which points matter for this push, with this physics") + max pool
  transformer     64 local groups of 16 points (farthest point centers + nearest neighbours)
                  -> mini-PointNet tokens -> 2 self-attention layers (geometry between groups)
                  -> the same c-query cross-attention readout + max pool
  joint_transformer  [action token, latent token, 64 patch tokens] in one transformer: the
                  points and the conditioning attend to each other both ways (points become
                  push/physics-aware, the latent reads the geometry), patches attend to each other
  bicross_transformer  same tokens, but each block is explicit cross-attention cond <- patches,
                  cross-attention patches <- cond, then patch self-attention (separate weights
                  per direction; see BiCrossBlock)
All of them take the point coordinates either raw or Fourier-embedded (pos_embed, see PosEmbed).

Each unique physics setting gets its own latent vector (a row of an nn.Embedding indexed by the
setting id), learned by backprop together with the model.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from dynamics_model.geometry import axis_angle_to_matrix, farthest_point_indices

POINT_SCALE = 0.05  # m; points are divided by this before the encoder
ACTION_SCALE = (0.04, 5.0, 1.2)  # p_z (m), F (N), T (s)
TRANSLATION_SCALE = 0.1  # m per unit of network output
ENCODERS = ["pointnet", "pointnet_early", "cross_attn", "transformer", "joint_transformer", "bicross_transformer"]


def mlp(dims):
    mods = []
    for i in range(len(dims) - 1):
        mods.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            mods.append(nn.ReLU())
    return nn.Sequential(*mods)


POS_EMBEDS = ["none", "fourier"]


class PosEmbed(nn.Module):
    """Point coordinates (in POINT_SCALE units) -> per-point input features.

    none     the raw coordinates (x, y, z)
    fourier  [x, y, z, sin(2 pi x / lambda_k), cos(2 pi x / lambda_k), ...] for n_freqs
             wavelengths lambda_k spaced geometrically from max_wavelength down to
             min_wavelength (m), per coordinate. Lets the point MLPs represent fine geometry
             (MLPs on raw coordinates are biased towards smooth functions of position).
    No learned parameters (the frequencies are a non-persistent buffer): checkpoints are the
    same either way, apart from the input width of the first layers.
    """

    def __init__(self, kind="none", n_freqs=8, min_wavelength=0.005, max_wavelength=1.0):
        super().__init__()
        assert kind in POS_EMBEDS, f"pos_embed must be one of {POS_EMBEDS}"
        self.kind = kind
        if kind == "fourier":
            wavelengths = max_wavelength * (min_wavelength / max_wavelength) ** torch.linspace(0, 1, n_freqs)
            # angular frequency per POINT_SCALE unit (the encoders get points divided by POINT_SCALE)
            self.register_buffer("freqs", 2 * torch.pi * POINT_SCALE / wavelengths, persistent=False)
            self.out_dim = 3 * (1 + 2 * n_freqs)
        else:
            self.out_dim = 3

    def forward(self, x):  # (..., 3) -> (..., out_dim)
        if self.kind == "none":
            return x
        proj = x[..., None] * self.freqs  # (..., 3, n_freqs)
        return torch.cat([x, proj.sin().flatten(-2), proj.cos().flatten(-2)], -1)


class PointNet(nn.Module):
    """Per-point MLP + max pool. cond_dim > 0: c is appended to every point (early fusion)."""

    def __init__(self, out_dim=128, cond_dim=0, embed=None):
        super().__init__()
        self.cond_dim = cond_dim
        self.embed = embed or PosEmbed()
        self.mlp = mlp([self.embed.out_dim + cond_dim, 64, 128, out_dim])

    def forward(self, pts, cond=None):  # (B, N, 3) -> (B, out_dim)
        x = self.embed(pts)
        if self.cond_dim:
            x = torch.cat([x, cond[:, None].expand(-1, pts.shape[1], -1)], -1)
        return self.mlp(x).max(dim=1).values


READOUTS = ["simple", "block"]


class CrossAttnBlock(nn.Module):
    """Pre-norm transformer cross-attention block for a query over tokens:
        q = q + Attention(LN(q), LN(tokens), LN(tokens))
        q = q + FFN(LN(q)),  FFN = Linear(dim, 2 dim) -> GELU -> Linear(2 dim, dim)"""

    def __init__(self, dim, heads=4, ffn_mult=2, dropout=0.0, ffn=True):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)
        self.ffn = ffn
        if ffn:
            self.norm_ff = nn.LayerNorm(dim)
            self.ff = nn.Sequential(nn.Linear(dim, ffn_mult * dim), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(ffn_mult * dim, dim))

    def forward(self, q, tokens):
        kv = self.norm_kv(tokens)
        q = q + self.attn(self.norm_q(q), kv, kv)[0]
        return q + self.ff(self.norm_ff(q)) if self.ffn else q


class CondReadout(nn.Module):
    """A query built from the conditioning attends over point/group tokens; the result is
    concatenated with the max-pooled tokens.

    kind "simple": a single bare attention step (no norm, residual or feed-forward).
    kind "block":  `layers` pre-norm cross-attention blocks (CrossAttnBlock), so the query keeps
                   the conditioning (residual), gets a non-linearity after attending (FFN), and
                   can re-attend after a first summary (layers > 1)."""

    def __init__(self, dim, cond_dim, heads=4, kind="simple", layers=1):
        super().__init__()
        assert kind in READOUTS, f"readout must be one of {READOUTS}"
        self.kind = kind
        self.query = mlp([cond_dim, dim, dim])
        if kind == "simple":
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        else:
            self.blocks = nn.ModuleList([CrossAttnBlock(dim, heads) for _ in range(layers)])
            self.norm_out = nn.LayerNorm(dim)
        self.out = nn.Linear(2 * dim, dim)

    def forward(self, tokens, cond):
        q = self.query(cond)[:, None]
        if self.kind == "simple":
            att = self.attn(q, tokens, tokens)[0]
        else:
            for block in self.blocks:
                q = block(q, tokens)
            att = self.norm_out(q)
        return self.out(torch.cat([att[:, 0], tokens.max(dim=1).values], -1))


class CrossAttnEncoder(nn.Module):
    def __init__(self, out_dim=128, cond_dim=11, embed=None, readout="simple", readout_layers=1):
        super().__init__()
        self.embed = embed or PosEmbed()
        self.point_mlp = mlp([self.embed.out_dim, 64, 128, out_dim])
        self.readout = CondReadout(out_dim, cond_dim, kind=readout, layers=readout_layers)

    def forward(self, pts, cond):
        return self.readout(self.point_mlp(self.embed(pts)), cond)


def group_points(pts, groups, group_size):
    """Local patches: `groups` centers by farthest point sampling, each with its `group_size`
    nearest points. pts (B, N, 3) -> offsets from the center (B, G, K, 3), centers (B, G, 3)."""
    B, N, _ = pts.shape
    with torch.no_grad():
        c_idx = farthest_point_indices(pts, torch.ones(B, N, dtype=torch.bool, device=pts.device), groups)
        centers = torch.gather(pts, 1, c_idx[..., None].expand(-1, -1, 3))  # (B, G, 3)
        nn_idx = torch.cdist(centers, pts).topk(group_size, largest=False).indices  # (B, G, K)
    grouped = torch.gather(pts[:, None].expand(-1, groups, -1, -1), 2,
                           nn_idx[..., None].expand(-1, -1, -1, 3))  # (B, G, K, 3)
    return grouped - centers[:, :, None], centers


class JointTransformerEncoder(nn.Module):
    """Action, latent and point patches attend to each other in one transformer.

    sequence = [action token, latent token, `groups` patch tokens] -> `layers` pre-norm
    self-attention layers (every token attends to every token: patches <-> patches for the
    geometry, patches <- latent/action for physics- and push-aware point features, latent/action
    <- patches to read the geometry) -> concat[action token, latent token, max-pooled patch tokens].
    Patch tokens: a mini-PointNet over each patch's offsets + an embedding of its center."""

    def __init__(self, out_dim=128, cond_dim=11, groups=64, group_size=16, layers=3, heads=4, embed=None,
                 dropout=0.0, ffn_mult=2):
        super().__init__()
        self.groups, self.group_size = groups, group_size
        self.embed = embed or PosEmbed()
        self.local = mlp([self.embed.out_dim, 64, out_dim])  # mini-PointNet on each patch
        self.pos = mlp([self.embed.out_dim, 64, out_dim])  # patch center embedding
        self.action_token = mlp([3, out_dim, out_dim])  # (p_z, F, T), scaled
        self.latent_token = mlp([cond_dim - 3, out_dim, out_dim])  # physics latent z
        self.type_emb = nn.Parameter(torch.zeros(3, out_dim))  # action / latent / patch token types
        nn.init.normal_(self.type_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(out_dim, heads, dim_feedforward=ffn_mult * out_dim, batch_first=True,
                                           dropout=dropout, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(out_dim)
        self.out = nn.Linear(3 * out_dim, out_dim)

    def forward(self, pts, cond):
        offsets, centers = group_points(pts, self.groups, self.group_size)
        patches = self.local(self.embed(offsets)).max(dim=2).values + self.pos(self.embed(centers)) + self.type_emb[2]
        a = self.action_token(cond[:, :3]) + self.type_emb[0]
        z = self.latent_token(cond[:, 3:]) + self.type_emb[1]
        h = self.norm(self.blocks(torch.cat([a[:, None], z[:, None], patches], 1)))
        return self.out(torch.cat([h[:, 0], h[:, 1], h[:, 2:].max(dim=1).values], -1))


class BiCrossBlock(nn.Module):
    """One block of explicit two-way cross-attention, then patch self-attention (all pre-norm,
    residual):
        cond    = cond + CrossAttn(LN(cond) <- LN(patches));  cond = cond + FFN(LN(cond))
        patches = patches + CrossAttn(LN(patches) <- LN(cond))       (each patch reads physics/push)
        patches = patches + SelfAttn(LN(patches)); patches = patches + FFN(LN(patches))
    Each direction has its own attention weights, and the patch <- cond step attends over only the
    2 conditioning tokens, so the latent is mixed into every patch in every block."""

    def __init__(self, dim, heads=4, ffn_mult=2, dropout=0.0):
        super().__init__()
        self.cond_from_patches = CrossAttnBlock(dim, heads, ffn_mult, dropout)
        self.patches_from_cond = CrossAttnBlock(dim, heads, ffn_mult, dropout, ffn=False)
        self.patch_self = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=ffn_mult * dim, batch_first=True,
                                                     dropout=dropout, norm_first=True, activation="gelu")

    def forward(self, cond, patches):
        cond = self.cond_from_patches(cond, patches)
        patches = self.patches_from_cond(patches, cond)
        return cond, self.patch_self(patches)


class BiCrossTransformerEncoder(JointTransformerEncoder):
    """Same patch tokenizer, action/latent tokens and readout as JointTransformerEncoder, but the
    single joint self-attention is replaced by `layers` BiCrossBlocks."""

    def __init__(self, out_dim=128, cond_dim=11, groups=64, group_size=16, layers=3, heads=4, embed=None,
                 dropout=0.0, ffn_mult=2):
        super().__init__(out_dim, cond_dim, groups, group_size, layers=1, heads=heads, embed=embed)
        del self.blocks
        self.blocks = nn.ModuleList([BiCrossBlock(out_dim, heads, ffn_mult, dropout) for _ in range(layers)])
        self.norm_patch = nn.LayerNorm(out_dim)

    def forward(self, pts, cond):
        offsets, centers = group_points(pts, self.groups, self.group_size)
        patches = self.local(self.embed(offsets)).max(dim=2).values + self.pos(self.embed(centers)) + self.type_emb[2]
        a = self.action_token(cond[:, :3]) + self.type_emb[0]
        z = self.latent_token(cond[:, 3:]) + self.type_emb[1]
        c = torch.stack([a, z], 1)
        for block in self.blocks:
            c, patches = block(c, patches)
        c, patches = self.norm(c), self.norm_patch(patches)
        return self.out(torch.cat([c[:, 0], c[:, 1], patches.max(dim=1).values], -1))


class TransformerEncoder(nn.Module):
    def __init__(self, out_dim=128, cond_dim=11, groups=64, group_size=16, layers=2, heads=4, embed=None,
                 readout="simple", readout_layers=1, dropout=0.0):
        super().__init__()
        self.groups, self.group_size = groups, group_size
        self.embed = embed or PosEmbed()
        self.local = mlp([self.embed.out_dim, 64, out_dim])  # mini-PointNet on each group (relative coordinates)
        self.pos = mlp([self.embed.out_dim, 64, out_dim])  # group center position embedding
        layer = nn.TransformerEncoderLayer(out_dim, heads, dim_feedforward=2 * out_dim, batch_first=True,
                                           dropout=dropout, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.readout = CondReadout(out_dim, cond_dim, heads, kind=readout, layers=readout_layers)

    def forward(self, pts, cond):
        offsets, centers = group_points(pts, self.groups, self.group_size)
        tokens = self.local(self.embed(offsets)).max(dim=2).values + self.pos(self.embed(centers))
        return self.readout(self.blocks(tokens), cond)


class DynamicsModel(nn.Module):
    def __init__(self, latent_dim=8, feat_dim=128, hidden=256, layers=3, encoder="pointnet",
                 action_scale=ACTION_SCALE, pos_embed="none", readout="simple", readout_layers=1,
                 tf_layers=None, dropout=0.0, ffn_mult=2):
        """action_scale: typical (p_z, F, T) of the task, the action features are divided by it.
        Stored in the state dict, so a loaded checkpoint keeps the scale it was trained with.
        pos_embed: how point coordinates enter the encoder ("none" = raw xyz, "fourier"; see PosEmbed).
        readout / readout_layers: the attention readout of cross_attn and transformer ("simple" or
        "block"; see CondReadout).
        tf_layers / dropout: number of self-attention layers (None = the encoder's default: 2 for
        transformer, 3 for joint_transformer / bicross_transformer) and dropout inside them (training only).
        ffn_mult: feed-forward width / token width in joint_transformer and bicross_transformer."""
        super().__init__()
        assert encoder in ENCODERS, f"encoder must be one of {ENCODERS}"
        self.latent_dim = latent_dim
        self.encoder_type = encoder
        cond_dim = 3 + latent_dim
        embed = PosEmbed(pos_embed)
        if encoder == "pointnet":
            self.encoder = PointNet(feat_dim, embed=embed)
        elif encoder == "pointnet_early":
            self.encoder = PointNet(feat_dim, cond_dim, embed=embed)
        elif encoder == "cross_attn":
            self.encoder = CrossAttnEncoder(feat_dim, cond_dim, embed=embed, readout=readout,
                                            readout_layers=readout_layers)
        elif encoder == "transformer":
            self.encoder = TransformerEncoder(feat_dim, cond_dim, embed=embed, readout=readout,
                                              readout_layers=readout_layers, dropout=dropout,
                                              **({} if tf_layers is None else {"layers": tf_layers}))
        else:
            cls = JointTransformerEncoder if encoder == "joint_transformer" else BiCrossTransformerEncoder
            self.encoder = cls(feat_dim, cond_dim, embed=embed, dropout=dropout, ffn_mult=ffn_mult,
                               **({} if tf_layers is None else {"layers": tf_layers}))
        dims = [feat_dim + cond_dim] + [hidden] * (layers - 1) + [6]
        mods = []
        for i in range(layers):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < layers - 1:
                mods.append(nn.ReLU())
        self.head = nn.Sequential(*mods)
        nn.init.zeros_(self.head[-1].weight)  # start by predicting "no motion"
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("action_scale", torch.tensor(action_scale, dtype=torch.float32))

    @classmethod
    def from_checkpoint(cls, ckpt, device=None):
        """Rebuild a saved model. Checkpoints store their constructor arguments in
        "model_kwargs"; older ones (default sizes) only stored the encoder."""
        kwargs = ckpt.get("model_kwargs") or dict(
            latent_dim=ckpt["latents"]["emb.weight"].shape[1],
            encoder=ckpt.get("encoder", ckpt.get("config", {}).get("encoder", "pointnet")))
        model = cls(**kwargs).to(device)
        model.load_state_dict(ckpt["model"])  # includes the action scale it was trained with
        return model

    def forward(self, pts_frame, act_feat, z):
        """pts_frame (B, N, 3): input cloud in the action frame; act_feat (B, 3): (p_z, F, T);
        z (B, latent_dim). Returns rotation matrices (B, 3, 3) and translations (B, 3), m."""
        cond = torch.cat([act_feat / self.action_scale, z], -1)
        if self.encoder_type == "pointnet":
            f = self.encoder(pts_frame / POINT_SCALE)
        else:
            f = self.encoder(pts_frame / POINT_SCALE, cond)
        out = self.head(torch.cat([f, cond], -1))
        return axis_angle_to_matrix(out[:, :3]), out[:, 3:] * TRANSLATION_SCALE


class LatentTable(nn.Module):
    """setting id -> latent vector."""

    def __init__(self, num_settings, latent_dim=8, init_std=0.01):
        super().__init__()
        self.emb = nn.Embedding(num_settings, latent_dim)
        nn.init.normal_(self.emb.weight, std=init_std)

    def forward(self, ids):
        return self.emb(ids)


class Ensemble(nn.Module):
    """Several dynamics models used as one. Each member has its own latent space, so the
    ensemble's latent is the members' latents concatenated (member k uses z[:, kL:(k+1)L]).

    Returns the mean R and mean t: since x' = R x + t is linear in R and t, moving points with
    them gives exactly the mean of the members' predicted points (mean R is not a rotation, but
    it is only ever applied to points)."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.latent_dim = members[0].latent_dim

    def forward(self, pts, act, z):
        L = self.latent_dim
        outs = [m(pts, act, z[:, k * L:(k + 1) * L]) for k, m in enumerate(self.members)]
        return torch.stack([R for R, _ in outs]).mean(0), torch.stack([t for _, t in outs]).mean(0)


def apply_rigid(pts, R, t):
    return pts @ R.transpose(-1, -2) + t[:, None, :]


def point_flow_loss(pts, R_pred, t_pred, R_gt, t_gt):
    """Mean distance (m) between the block's points moved by the predicted and by the true
    rigid motion. pts (B, N, 3) are the block's observed points in the action frame. Returns
    per-sample errors (B,)."""
    return (apply_rigid(pts, R_pred, t_pred) - apply_rigid(pts, R_gt, t_gt)).norm(dim=-1).mean(-1)


def true_flow_magnitude(pts, R_gt, t_gt):
    """How far the block's points actually moved (mean distance, m), per sample (B,)."""
    return (apply_rigid(pts, R_gt, t_gt) - pts).norm(dim=-1).mean(-1)


def training_objective(err, flow_mag, relative_floor=None):
    """Per-sample objective: the absolute point-flow error (m), or with relative_floor set, the
    error relative to how far the block moved: err / (flow_mag + relative_floor). The relative
    form makes small, physics-revealing pushes count as much as long slides."""
    return err if relative_floor is None else err / (flow_mag + relative_floor)
