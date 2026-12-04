"""Autoencoder builders for the Deform360 grid (32^3 latent over grid.BOUNDS).

    released    vendor models/build.py::make_vae, unchanged: sparse encoder (16, 32, 64) on a 256^3 input grid,
                dense decoder (128, 64) = two levels, 32^3 -> 64^3. No Deform360 configuration is released; this is the
                authors' other (ALOHA) configuration on the Deform360 grid.
    released3   the same with a third decoder level (128, 64, 32): 32^3 -> 64^3 -> 128^3.
    paper       the widths of the paper's Table 3 for Deform360: encoder (8, 16, 32, 64) on a 512^3 input grid, decoder
                (320, 160, 80): 32^3 -> 64^3 -> 128^3. Everything the table does not give is as in make_vae.
"""
from . import grid, paths  # noqa: F401  (paths puts the vendor code on sys.path)

VARIANTS = dict(
    released3=dict(encoder_channels=(16, 32, 64), grid_feat_dim=128, decoder_channels=(128, 64, 32)),
    paper=dict(encoder_channels=(8, 16, 32, 64), grid_feat_dim=320, decoder_channels=(320, 160, 80)),
)


def build_vae(variant="released"):
    from models.build import make_vae
    from models.particle_vae import ParticleVAE

    shape = (grid.LATENT,) * 3
    if variant == "released":
        return make_vae(shape, grid.X_RANGE, grid.Y_RANGE, grid.Z_RANGE)
    return ParticleVAE(
        in_channels=6,
        bottleneck_shape=shape,
        x_range=grid.X_RANGE,
        y_range=grid.Y_RANGE,
        z_range=grid.Z_RANGE,
        latent_channels=8,
        final_z_kernel=3,
        conv_decoder_mid=64,
        decoder_level0_blocks=2,
        decoder_n_refine=2,
        decoder_iso_levels=(),
        decoder_up1_scale=2,
        decoder_grad_ckpt=False,
        encoder_feat_skip=True,
        encoder_residual=True,
        latent_split=4,
        color_branch_channels=None,
        color_branch_rgb_only=True,
        decoder_residual=True,
        **VARIANTS[variant],
    )
