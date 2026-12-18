"""World-object extents and transforms keep their bottom-centred physical meaning."""
import numpy as np
import pytest

from avsectester.rendering import DiffusionHarmonizer, MeshAsset, MeshPart, ObjectAsset, PlacedObject, PlaneSurface


def test_plane_surface():
    corners = np.array([[0., -1., 3.], [0., 1., 3.], [0., 1., 1.], [0., -1., 1.]])
    texture = np.full((4, 8, 4), [220, 0, 0, 255], np.uint8)
    surface = PlaneSurface(corners, texture)
    corners[:] = 9.
    texture[:] = 0
    np.testing.assert_array_equal(surface.corners[0], [0., -1., 3.])
    np.testing.assert_array_equal(surface.texture[0, 0], [220, 0, 0, 255])
    with pytest.raises(ValueError, match="four finite"):
        PlaneSurface(np.zeros((3, 3)), surface.texture)

    nominal = np.full_like(texture, 255)
    edited = PlaneSurface(surface.corners, surface.texture, nominal)
    nominal[:] = 0
    np.testing.assert_array_equal(edited.nominal_texture, 255)
    assert surface.nominal_texture is None
    nominal[..., 3] = 255
    nominal[0, 0, 3] = 0
    with pytest.raises(ValueError, match="texture's shape and alpha"):
        PlaneSurface(surface.corners, np.full_like(texture, 255), nominal)


def test_object_asset():
    surface = PlaneSurface(np.array([[0., -1., 3.], [0., 1., 3.],
                                    [0., 1., 1.], [0., -1., 1.]]), np.full((4, 4, 4), 255, np.uint8))
    asset = ObjectAsset.from_surfaces((surface,), "stop_sign")
    assert asset.extent == (0., 2., 3.) and asset.category == "stop_sign"
    assert len(asset.surfaces) == 1
    assert ObjectAsset((surface,), (.1, 2., 3.), "sign").extent == (.1, 2., 3.)
    with pytest.raises(ValueError, match="at least one"):
        ObjectAsset.from_surfaces((), "sign")
    with pytest.raises(ValueError, match="nonempty"):
        ObjectAsset((surface,), (0., 2., 3.), "")
    with pytest.raises(ValueError, match="inside"):
        ObjectAsset((surface,), (0., 1., 3.), "sign")


def test_plane_surface_editable_mask():
    corners = np.array([[0., -1., 3.], [0., 1., 3.], [0., 1., 1.], [0., -1., 1.]])
    nominal = np.full((2, 3, 4), 255, np.uint8)
    texture = nominal.copy()
    texture[0, 0, :3] = 0
    editable = np.zeros(texture.shape[:2], dtype=bool)
    editable[0, 0] = True

    surface = PlaneSurface(corners, texture, nominal, editable)
    editable[0, 0] = False
    np.testing.assert_array_equal(
        surface.editable_mask, [[True, False, False], [False, False, False]],
    )
    np.testing.assert_array_equal(surface.editable_texels, surface.editable_mask)
    assert PlaneSurface(corners, texture, nominal).editable_texels.all()
    assert not PlaneSurface(corners, texture).editable_texels.any()
    with pytest.raises(ValueError, match="outside editable_mask"):
        PlaneSurface(corners, texture, nominal, editable)
    with pytest.raises(ValueError, match="height and width"):
        PlaneSurface(corners, texture, nominal, np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="must be bool"):
        PlaneSurface(corners, texture, nominal, np.ones(texture.shape[:2], dtype=np.uint8))
    with pytest.raises(ValueError, match="requires a nominal_texture"):
        PlaneSurface(corners, texture, editable_mask=editable)


def test_placed_object():
    surface = PlaneSurface(np.array([[0., -1., 2.], [0., 1., 2.],
                                    [0., 1., 0.], [0., -1., 0.]]), np.full((2, 2, 4), 255, np.uint8))
    asset = ObjectAsset.from_surfaces((surface,), "sign")
    pose = np.eye(4)
    pose[:3, 3] = (5., 2., 1.)
    placed = PlacedObject("sign", asset, pose)
    pose[:3, 3] = 0.
    np.testing.assert_array_equal(placed.world_from_object[:3, 3], [5., 2., 1.])
    nominal = np.full((2, 2, 4), [0, 0, 0, 255], np.uint8)
    edited = ObjectAsset.from_surfaces((PlaneSurface(surface.corners, surface.texture, nominal),), "sign")
    world_surface, = PlacedObject("sign", edited, placed.world_from_object).world_surfaces()
    np.testing.assert_allclose(world_surface.corners[0], [5., 1., 3.])
    np.testing.assert_array_equal(world_surface.nominal_texture, nominal)
    invalid = np.eye(4)
    invalid[0, 0] = 2.
    with pytest.raises(ValueError, match="rigid"):
        PlacedObject("sign", asset, invalid)
    with pytest.raises(TypeError, match="harmonizer must be callable"):
        PlacedObject("sign", asset, np.eye(4), harmonizer="classic")
    with pytest.raises(ValueError, match="Configure it on the simulator"):
        PlacedObject("sign", asset, np.eye(4), harmonizer=DiffusionHarmonizer())
    part = MeshPart(surface.corners[:3], np.array([[0, 1, 2]]), color=np.full(4, 255, np.uint8))
    with pytest.raises(TypeError, match="Only ObjectAsset has planar world_surfaces"):
        PlacedObject("mesh", MeshAsset((part,), (0., 2., 2.), "vehicle"), pose).world_surfaces()


def test_from_panel():
    face = np.full((32, 16, 4), [50, 80, 100, 255], np.uint8)
    panel = ObjectAsset.from_panel(face, category="billboard", width_m=.9,
                                   mount_height_m=1.5, post_count=1)
    assert panel.category == "billboard" and len(panel.surfaces) == 2
    np.testing.assert_allclose(panel.extent, [.06, .9, 3.3])
    post, board = panel.surfaces
    np.testing.assert_array_equal(board.texture, face)
    np.testing.assert_allclose(board.corners, [[0., -.45, 3.3], [0., .45, 3.3],
                                              [0., .45, 1.5], [0., -.45, 1.5]])
    np.testing.assert_allclose(post.corners[:, 2], [2.4, 2.4, 0., 0.])
    assert np.all(post.corners[:, 0] == -.03)
    assert np.all(post.texture[..., 3] == 255)
    assert np.all(post.texture[0, 8, :3] > post.texture[0, 0, :3])
    np.testing.assert_array_equal(post.texture[0], post.texture[-1])
    supported = ObjectAsset.from_panel(face, category="poster", width_m=2., post_count=3)
    np.testing.assert_allclose([surface.corners[:, 1].mean() for surface in supported.surfaces[:-1]],
                               [-.7, 0., .7])
    face_only = ObjectAsset.from_panel(face, category="poster", width_m=1.2)
    assert len(face_only.surfaces) == 1
    nominal = face.copy()
    nominal[0, 0, :3] = 255
    editable = np.zeros(face.shape[:2], dtype=bool)
    editable[0, 0] = True
    patched = ObjectAsset.from_panel(face, category="sign", width_m=.9, post_count=1,
                                     nominal_texture=nominal, editable_mask=editable)
    assert patched.surfaces[0].nominal_texture is None
    assert patched.surfaces[0].editable_mask is None
    np.testing.assert_array_equal(patched.surfaces[1].nominal_texture, nominal)
    np.testing.assert_array_equal(patched.surfaces[1].editable_mask, editable)
    np.testing.assert_allclose(face_only.extent, [0., 1.2, 2.4])
    with pytest.raises(ValueError, match="nonnegative integer"):
        ObjectAsset.from_panel(face, category="poster", width_m=1., post_count=-1)


def test_world_mesh():
    vertices = np.array([[0., -1., 0.], [0., 1., 0.], [0., 0., 2.]])
    first = MeshPart(vertices, np.array([[0, 1, 2]]), color=np.full(4, 255, np.uint8))
    second = MeshPart(vertices + [1., 0., 0.], np.array([[2, 1, 0]]),
                      color=np.full(4, 255, np.uint8))
    asset = MeshAsset((first, second), (2., 2., 2.), "vehicle")
    pose = np.array([[0., -1., 0., 5.], [1., 0., 0., 2.],
                     [0., 0., 1., 1.], [0., 0., 0., 1.]])
    placed = PlacedObject("mesh", asset, pose)
    world_vertices, world_faces = placed.world_mesh()
    np.testing.assert_array_equal(world_vertices, [
        [6., 2., 1.], [4., 2., 1.], [5., 2., 3.],
        [6., 3., 1.], [4., 3., 1.], [5., 3., 3.],
    ])
    np.testing.assert_array_equal(world_faces, [[0, 1, 2], [5, 4, 3]])
    world_vertices[:] = 0.
    world_faces[:] = 0
    np.testing.assert_array_equal(first.vertices, vertices)
    np.testing.assert_array_equal(second.faces, [[2, 1, 0]])
    assert placed.world_mesh()[0][0, 0] == 6.
    panel = ObjectAsset.from_panel(np.full((2, 2, 4), 255, np.uint8),
                                   category="panel", width_m=1.)
    with pytest.raises(TypeError, match="Only MeshAsset has a triangle world_mesh"):
        PlacedObject("panel", panel, np.eye(4)).world_mesh()
