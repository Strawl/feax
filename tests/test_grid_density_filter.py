"""create_grid_density_filter against create_density_filter, on one and several devices.

XLA_FLAGS=--xla_force_host_platform_device_count=4 emulates the devices on the CPU."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import feax as fe
from feax.gene import create_density_filter, create_grid_density_filter

DIMS = (16, 7, 6)


@pytest.mark.parametrize("parts", [1, 2, 4])
@pytest.mark.parametrize("radius", [1.5, 3.0, 3.7])
def test_matches_neighbour_list_filter(parts, radius):
    if len(jax.devices()) < parts:
        pytest.skip(f"needs {parts} devices")
    grid = fe.StructuredGrid(DIMS)
    centroids = grid.cell_centroids(onp.arange(grid.num_cells))
    expected = create_density_filter(grid.to_mesh(), radius, points=centroids)
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(jax.devices()[:parts], ("x",)), jax.sharding.PartitionSpec("x"))
    smooth = create_grid_density_filter(DIMS, radius, sharding)
    rho, g = onp.random.default_rng(0).uniform(size=(2,) + DIMS)
    x = jax.device_put(jnp.asarray(rho), sharding)
    onp.testing.assert_allclose(smooth(x).reshape(-1), expected(jnp.asarray(rho.reshape(-1))), atol=1e-12)
    ours = jax.grad(lambda r: jnp.vdot(g, smooth(r)))(x)
    theirs = jax.grad(lambda r: jnp.vdot(g.reshape(-1), expected(r)))(jnp.asarray(rho.reshape(-1)))
    onp.testing.assert_allclose(ours.reshape(-1), theirs, atol=1e-12)


def test_part_narrower_than_the_filter():
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 devices")
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(jax.devices()[:4], ("x",)), jax.sharding.PartitionSpec("x"))
    with pytest.raises(ValueError, match="as wide"):
        create_grid_density_filter((8, 8, 8), 4.0, sharding)
