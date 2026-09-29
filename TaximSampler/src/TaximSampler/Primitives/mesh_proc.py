import numpy as np
import trimesh
from math import sin, cos, radians

def invert_homogeneous(T):
    R = T[0:3, 0:3]
    t = T[0:3, 3]
    R_inv = R.T
    t_inv = -R_inv @ t
    T_inv = np.eye(4)
    T_inv[0:3, 0:3] = R_inv
    T_inv[0:3, 3] = t_inv
    return T_inv

def build_trimesh_from_mujoco_mesh(model, geom_id):
    """
    Construct a trimesh.Mesh from a MuJoCo mesh using trimesh utilities.

    Parameters
    ----------
    model : mjModel
    mesh_id : int
    n_points : int
        Number of points to sample on the surface.
    seed : int | None
        Random seed for deterministic sampling.

    Returns
    -------
    np.ndarray
        (n_points, 3) float array of sampled points.
    """
    # --- build trimesh from MuJoCo mesh buffers (same as before) ---
    mesh_id = model.geom_dataid[geom_id]
    start_vert = model.mesh_vertadr[mesh_id]
    num_vert = model.mesh_vertnum[mesh_id]
    vertices = model.mesh_vert[start_vert : start_vert + num_vert].reshape(-1, 3)

    start_face = model.mesh_faceadr[mesh_id]
    num_face = model.mesh_facenum[mesh_id]
    faces = model.mesh_face[start_face : start_face + num_face].reshape(-1, 3)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    return mesh

def build_trimesh_from_mujoco_primitive(model, geom_id, geom_type):
    """
    Construct a trimesh.Mesh from a MuJoCo primitive geom.
    Parameters
    ----------
    model : mjModel
    geom_id : int
    geom_type : int
        model.geom_type[geom_id]
    n_points : int
        Number of points to sample on the surface.
    seed : int | None
        Random seed for deterministic sampling.

    Returns
    -------
    np.ndarray
        (n_points, 3) float array of sampled points.
    """
    geom_type_map = {
        2: "sphere",     # mjGEOM_SPHERE
        3: "capsule",    # mjGEOM_CAPSULE
        4: "ellipsoid",  # mjGEOM_ELLIPSOID
        5: "cylinder",   # mjGEOM_CYLINDER
        6: "box",        # mjGEOM_BOX
    }

    kind = geom_type_map.get(geom_type, None)
    size = model.geom_size[geom_id]

    if kind == "sphere":
        radius = float(size[0])
        mesh = trimesh.creation.icosphere(radius=radius, subdivisions=5)

    elif kind == "cylinder":
        radius = float(size[0])
        height = float(2.0 * size[1])  # MuJoCo uses half-length
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=1000)

    elif kind == "box":
        extents = (2.0 * size[:3]).astype(float)  # MuJoCo uses half-extents
        mesh = trimesh.creation.box(extents=extents)

    elif kind == "capsule":
        radius = float(size[0])
        height = float(2.0 * size[1])  # MuJoCo uses half-length (cyl part)
        mesh = trimesh.creation.capsule(radius=radius, height=height, count=[32, 16])

    elif kind == "ellipsoid":
        # Approximate ellipsoid by scaling a unit sphere
        mesh = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        mesh.apply_scale(size[:3])

    else:
        raise NotImplementedError(
            f"Primitive geom_type '{kind}' not supported or unknown (type id: {geom_type})"
        )

    return mesh

def fuse_meshes_and_export(mesh_1, mesh_2, output_path="fused.obj"):
    """
    Fuses two trimesh meshes into a single mesh and exports it as OBJ.
    """

    # Ensure transforms are applied (important if meshes carry transforms)
    mesh_1_init = mesh_1.copy()
    mesh_2_init = mesh_2.copy()

    # Concatenate meshes (this properly offsets face indices)
    fused = trimesh.util.concatenate([mesh_1_init, mesh_2_init])

    # mesh_1_tf = mesh_1.copy()
    # mesh_2_tf = mesh_2.copy()
    # mesh_1_tf.apply_transform(mesh_1_tf.principal_inertia_transform)
    # mesh_2_tf.apply_transform(mesh_2_tf.principal_inertia_transform)
    # fused_tf = trimesh.util.concatenate([mesh_1_tf, mesh_2_tf])

    # Optional cleanup (recommended for MuJoCo)
    # fused.remove_duplicate_faces()
    fused.remove_unreferenced_vertices()
    fused.merge_vertices()
    fused.fix_normals()

    # fused_tf.remove_unreferenced_vertices()
    # fused_tf.merge_vertices()
    # fused_tf.fix_normals()

    # Export to OBJ
    fused.export(output_path)
    # tf_path = output_path.replace(".obj", "_tf.obj")
    # fused_tf.export(tf_path)


def feature_edge_vertices(
    mesh: trimesh.Trimesh,
    angle_threshold_deg: float = 30.0,
    *,
    include_boundary: bool = False,
    cleanup: bool = True,
) -> np.ndarray:
    """
    Return vertex indices that belong to 'feature' edges, defined as edges whose
    dihedral angle between adjacent faces exceeds angle_threshold_deg.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input triangle mesh.
    angle_threshold_deg : float
        Dihedral angle threshold in degrees. Edges with angle > threshold are features.
        Typical values: 15..60.
    include_boundary : bool
        If True, also include boundary edges (edges with only 1 adjacent face).
        Boundary edges do not have a dihedral angle, so they're included separately.
    cleanup : bool
        If True, run light cleanup (remove degenerates/duplicates/unreferenced vertices).
        Note: merging vertices can sometimes erase 'hard edges' represented by split vertices;
        this function does NOT merge vertices.

    Returns
    -------
    np.ndarray
        Sorted unique vertex indices (dtype=int64) that participate in feature edges.
        Shape: (k,)
    """
    if mesh.faces is None or len(mesh.faces) == 0:
        return np.array([], dtype=np.int64)

    m = mesh.copy()

    if cleanup:
        # Avoid merge_vertices() here: it can remove creases represented by split vertices.
        try:
            m.remove_degenerate_faces()
        except BaseException:
            pass
        try:
            m.remove_duplicate_faces()
        except BaseException:
            pass
        try:
            m.remove_unreferenced_vertices()
        except BaseException:
            pass

    # Edges shared by two faces and their dihedral angles (radians)
    adj_edges = m.face_adjacency_edges          # (a, 2) int
    adj_angles = m.face_adjacency_angles        # (a,) float, radians

    if adj_edges is None or len(adj_edges) == 0:
        # Possibly all faces are disconnected or mesh is weird
        verts = np.array([], dtype=np.int64)
        if include_boundary:
            b = m.edges_boundary
            if b is not None and len(b) > 0:
                verts = np.unique(b.reshape(-1))
        return verts.astype(np.int64)

    th = np.deg2rad(float(angle_threshold_deg))
    mask = adj_angles > th

    feat_edges = adj_edges[mask]                # (k, 2)
    feat_verts = np.unique(feat_edges.reshape(-1)).astype(np.int64)

    if include_boundary:
        b = m.facets_boundary                    # (b, 2)
        if b is not None and len(b) > 0:
            boundary_verts = np.unique(b.reshape(-1)).astype(np.int64)
            feat_verts = np.unique(np.concatenate([feat_verts, boundary_verts]))

    feat_pc = mesh.vertices[feat_verts]  # (k, 3) float
    feat_pc = trimesh.PointCloud(feat_pc)
    feat_pc.vertices.append(calculate_pc_mean_point(feat_pc))
    feat_pc.export("test.ply")
    return feat_verts

def calculate_pc_mean_point(pc: np.ndarray) -> np.ndarray:
    """
    Calculate the mean point of a trimesh.PointCloud.

    Parameters
    ----------
    pc : trimesh.PointCloud
        Input point cloud.

    Returns
    -------
    np.ndarray
        (3,) float array representing the mean point.
    """
    if pc.vertices is None or len(pc.vertices) == 0:
        raise ValueError("PointCloud has no vertices to calculate mean point.")
    mean_point = np.mean(pc.vertices, axis=0)
    return mean_point

def draw_normals(centers, normals, length=0.01):
    """
    Create a trimesh.PointCloud representing normals as line segments.

    Parameters
    ----------
    centers : np.ndarray
        (n, 3) float array of normal start points.
    normals : np.ndarray
        (n, 3) float array of normal directions.
    length : float
        Length of the normal lines.

    Returns
    -------
    np.ndarray
        Point cloud with line segments representing normals.
    """
    n = centers.shape[0]
    lines = np.zeros((n * 10, 3), dtype=np.float32)
    lines[0::10] = centers
    for i in range(1, 10):
        lines[i::10] = centers + normals * length * (i / 10.0)
    return lines

### Sampling point calculation for each primitive ### 

## Box
def get_sampling_points_box(mesh):

    # First fetch the 8 corner vertices of the box
    vertices = mesh.vertices
    # Sort the vertices, first by z
    sorted_vertices = vertices[np.lexsort((vertices[:, 0], vertices[:, 1], vertices[:, 2]))]
    sorted_vertices = sorted_vertices[::-1]
    box_center = np.mean(sorted_vertices, axis=0)
    edge_midpoints = []
    # sorting is done by z, y, x -> (0,1), (0,2), (1,3), (2,3) are top face edges
    # bottom is (4,5), (4,6), (5,7), (6,7)
    # verticals are (0,4), (1,5), (2,6), (3,7)
    edge_pairs = [(0,1), (0,2), (1,3), (2,3), (4,5), (4,6), (5,7), (6,7), (0,4), (1,5), (2,6), (3,7)]
    for (i,j) in edge_pairs:
        midpoint = (sorted_vertices[i] + sorted_vertices[j]) / 2.0
        edge_midpoints.append(midpoint)
    edge_midpoints = np.array(edge_midpoints)
    # Now calculate normals for each point
    normals_corners = sorted_vertices - box_center[None, :]
    normals_corners /= np.linalg.norm(normals_corners, axis=1, keepdims=True)
    normals_mp = edge_midpoints - box_center[None, :]
    normals_mp /= np.linalg.norm(normals_mp, axis=1, keepdims=True)

    # Calculate one full-contact point
    face_point = (edge_midpoints[0] + edge_midpoints[3]) / 2.0
    face_normal = face_point - box_center
    face_normal /= np.linalg.norm(face_normal)

    points = np.vstack([sorted_vertices[0], edge_midpoints[0]])
    normals = np.vstack([normals_corners[0], normals_mp[0]])
    return points, normals, face_point.reshape(1,3), face_normal.reshape(1,3)

def get_sampling_points_cylinder(mesh, radius):
    vertices = mesh.vertices
    # Sort the vertices, first by z
    sorted_vertices = vertices[np.lexsort((vertices[:, 0], vertices[:, 1], vertices[:, 2]))]
    sorted_vertices = sorted_vertices[::-1]
    # Find the top center and bottom center indices
    side_idx = -1
    corner_idx = -1
    top_idx = -1
    bot_idx = -1
    for i, v in enumerate(sorted_vertices):
        if np.all(np.isclose(v[:2], 0.0, atol=1e-4)):
            if v[2] > 0:
                top_center = v.copy()
                top_idx = i
            elif v[2] < 0:

                bot_center = v.copy()
                bot_idx = i
        else:
            if side_idx == -1:
                side_idx = i
            if corner_idx == -1 and v[2] > 0:
                corner_idx = i
    if top_idx == -1:
        top_center = np.mean(sorted_vertices[:len(sorted_vertices)//2], axis=0)
    if bot_idx == -1:
        bot_center = np.mean(sorted_vertices[len(sorted_vertices)//2:], axis=0)
    assert side_idx != top_idx and side_idx != bot_idx, "Side index should not be top or bottom center"
    assert corner_idx != top_idx and corner_idx != bot_idx, "Corner index should not be top or bottom center"    
    
    # Normal for the side
    middle_center = (top_center + bot_center)/2
     

    if top_idx != -1:
        face_idx = top_idx
        face_point = sorted_vertices[face_idx].copy()
    else:
        face_point = top_center.copy()
    face_normal = face_point.copy() - middle_center 
    face_normal /= np.linalg.norm(face_normal)

    # Normals for the rim
    top_center[2] -= radius 
    bot_center[2] += radius

    rim_point = sorted_vertices[corner_idx].copy()
    rim_normal = rim_point - top_center
    rim_normal /= np.linalg.norm(rim_normal)

    side_point = sorted_vertices[side_idx].copy()
    side_point[2] = middle_center[2]
    side_normal = side_point - middle_center
    side_normal /= np.linalg.norm(side_normal)

    edge_points = np.vstack([rim_point, side_point])
    edge_normals = np.vstack([rim_normal, side_normal])

    trimesh.PointCloud(np.vstack([sorted_vertices, 
                                draw_normals(edge_points, edge_normals, length=0.02), 
                                draw_normals(face_point.reshape(1,3), face_normal.reshape(1,3), length=0.02)])
                        ).export("debug_cylinder.ply")

    return edge_points, edge_normals, face_point.reshape(1,3), face_normal.reshape(1,3)

def get_sampling_points_sphere(mesh, num_points=1):
    vertices = mesh.vertices
    # Restrict the choice to the middle 10%, since top part generally has weird vertex geometry
    sorted_vertices = vertices[np.lexsort((vertices[:, 0], vertices[:, 1], vertices[:, 2]))]
    middle_start = len(sorted_vertices) // 2 - len(sorted_vertices) // 20
    middle_end = len(sorted_vertices) // 2 + len(sorted_vertices) // 20
    middle_vertices = sorted_vertices[middle_start:middle_end]
    random_idx = np.random.choice(len(middle_vertices), size=num_points, replace=False)
    face_verts = middle_vertices[random_idx]
    sphere_center = np.mean(vertices, axis=0)
    face_normals = face_verts - sphere_center
    return face_verts.reshape(-1,3), face_normals.reshape(-1,3)

def get_sampling_points_supertorus(mesh, size, mr, geom_mat):
    # For torus, y-z defines the circle, x is up
    # To get corners reliably, makes sense to rotate the torus about x-axis by 45 degrees first
    # First put the mesh in world coords
    world_mesh = mesh.copy()
    world_mesh.apply_transform(geom_mat)

    rot_z_p45 = trimesh.transformations.rotation_matrix(np.radians(45), [0, 0, 1])
    rot_z_m45 = trimesh.transformations.rotation_matrix(np.radians(-45), [0, 0, 1])
    
    mesh_rot = world_mesh.copy()
    mesh_rot.apply_transform(rot_z_p45)

    # Upper edge calculation
    center_point = np.mean(world_mesh.vertices, axis=0)
    y_edge = np.max(world_mesh.vertices[:,1])
    y_inner_edge = size - (y_edge - size)
    y_upper_edge = np.mean([y_edge, y_inner_edge])
    z_upper_edge = np.max(world_mesh.vertices[:,2])
    upper_edge_point = np.array([center_point[0], y_upper_edge, z_upper_edge])
    # Normal is simply x
    upper_edge_normal = np.array([0, 0, 1])

    # Recalculate some points after normal + copy
    center_point = np.mean(mesh_rot.vertices, axis=0)
    y_edge = np.max(mesh_rot.vertices[:,1])
    y_inner_edge = size - (y_edge - size)
    y_upper_edge = np.mean([y_edge, y_inner_edge])
    z_upper_edge = np.max(mesh_rot.vertices[:,2])
    # Middle corner point calculation
    # z can be 0, since after 45 rotation, corner z is aligned with z=0
    middle_corner_point = np.array([0, y_edge,0])
    middle_corner_normal = middle_corner_point - center_point
    middle_corner_normal /= np.linalg.norm(middle_corner_normal)

    # middle_corner_point = rot_z_m45[:3,:3] @ middle_corner_point 
    # middle_corner_normal = rot_z_m45[:3,:3] @ middle_corner_normal
    
    # Corner upper face calculation
    upper_corner_point = np.array([0, y_edge, z_upper_edge])
    # Normal of upper point is defined by the center of the 'rope' that forms the torus
    rope_center_x = 0
    rope_center_y = y_upper_edge
    rope_center_z = center_point[2]
    rope_center = np.array([rope_center_x, rope_center_y, rope_center_z])
    upper_corner_normal = upper_corner_point - rope_center
    upper_corner_normal /= np.linalg.norm(upper_corner_normal)

    middle_corner_point = rot_z_m45[:3,:3] @ middle_corner_point
    middle_corner_normal = rot_z_m45[:3,:3] @ middle_corner_normal
    upper_corner_point = rot_z_m45[:3,:3] @ upper_corner_point
    upper_corner_normal = rot_z_m45[:3,:3] @ upper_corner_normal

    # upper_edge_vis = draw_normals(upper_edge_point.reshape(1,3), upper_edge_normal.reshape(1,3), length=0.02)
    # middle_corner_vis = draw_normals(middle_corner_point.reshape(1,3), middle_corner_normal.reshape(1,3), length=0.02)
    # upper_corner_vis = draw_normals(upper_corner_point.reshape(1,3), upper_corner_normal.reshape(1,3), length=0.02)
    # trimesh.PointCloud(np.vstack([world_mesh.vertices, upper_edge_vis, middle_corner_vis, upper_corner_vis])).export("debug_supertorus.ply") 
    # breakpoint()

    points = np.vstack([upper_edge_point, middle_corner_point, upper_corner_point])
    normals = np.vstack([upper_edge_normal, middle_corner_normal, upper_corner_normal])
    return points, normals

def get_sampling_points_wedge(mesh, xmat):

    world_mesh = mesh.copy()
    world_mesh.apply_transform(xmat)

    # Now we know that cut_h affects how high the mesh is in z
    # cut_v affects mainly y
    z_top = np.max(world_mesh.vertices[:,2])
    # cut_v happens along x axis
    x_pos = 0 # we want touch to be at the center 
    y_edge = np.max(world_mesh.vertices[:,1])
    touch_point = np.array([x_pos, y_edge, z_top])
    normal = np.array([0, 1, 0])
    return touch_point.reshape(1,3), normal.reshape(1,3)

def get_sampling_points_supersphere(mesh, east, north, size):
    import numpy as np

    def horiz_diag_point(a, e):
        """Point on z=0 with x=y>0 on the superellipse section."""
        t = a * 2.0 ** (-e / 2.0)
        return np.array([t, t, 0.0])

    def horiz_axes_points(a):
        """Axis points on z=0."""
        return [np.array([a, 0.0, 0.0]), np.array([0.0, a, 0.0])]

    def vert_diag_points(a, n):
        """Diagonal points in xz and yz planes: x=z>0 (y=0) and y=z>0 (x=0)."""
        t = a * 2.0 ** (-n / 2.0)
        return [np.array([t, 0.0, t]), np.array([0.0, t, t])]

    def vert_axes_points(a):
        """Axis points in xz and yz planes."""
        # xz: (a,0,0) and (0,0,a); yz: (0,a,0) and (0,0,a)
        return [
            np.array([a, 0.0, 0.0]),
            np.array([0.0, 0.0, a]),
            np.array([0.0, a, 0.0]),
        ]

    def corner_and_complement(a, e, n, tol=1e-12):
        """
        Returns:
        - horizontal: corner points and complement points on z=0
        - vertical:   corner points and complement points in xz/yz
        The "corner" here follows the earlier diagonal-vs-axes rule.
        The "complement" swaps diagonal <-> axes.
        """
        out = {}

        # Horizontal (xy plane) — decide via e
        if np.isclose(e, 1.0, atol=tol):
            out["horizontal"] = {
                "note": "e≈1 (circle in xy) → no unique corner/complement",
                "corner": [horiz_diag_point(a,e)],
                "complement": [],
            }
        elif e < 1.0:
            # corner on diagonal, complement on axes
            out["horizontal"] = {
                "corner_type": "diagonal",
                "corner": [horiz_diag_point(a, e)],
                "complement_type": "axes",
                "complement": horiz_axes_points(a),
            }
        else:
            # corner on axes, complement on diagonal
            out["horizontal"] = {
                "corner_type": "axes",
                "corner": horiz_axes_points(a),
                "complement_type": "diagonal",
                "complement": [horiz_diag_point(a, e)],
            }

        # Vertical (xz/yz planes) — decide via n
        if np.isclose(n, 1.0, atol=tol):
            out["vertical"] = {
                "note": "n≈1 (circle in meridian planes) → no unique corner/complement",
                "corner": [vert_diag_points(a, n)[0]],
                "complement": [],
            }
        elif n < 1.0:
            # corner on diagonal (x=z or y=z), complement on axes
            out["vertical"] = {
                "corner_type": "diagonal",
                "corner": vert_diag_points(a, n),
                "complement_type": "axes",
                "complement": vert_axes_points(a),
            }
        else:
            # corner on axes, complement on diagonal
            out["vertical"] = {
                "corner_type": "axes",
                "corner": vert_axes_points(a),
                "complement_type": "diagonal",
                "complement": vert_diag_points(a, n),
            }

        return out
    
    points = corner_and_complement(size, east, north)
    h_corner = points["horizontal"]["corner"][0]
    h_edge = None if len(points["horizontal"]["complement"]) == 0 else points["horizontal"]["complement"][0]
    v_corner = points["vertical"]["corner"][0]
    v_edge = None if len(points["vertical"]["complement"]) == 0 else points["vertical"]["complement"][0]

    # Axis swap based on e/n values
    if east < north:
        # x is top 
        h_corner[[0,2]] = h_corner[[2,0]]
        v_corner[[0,2]] = v_corner[[2,0]]
        if h_edge is not None:
            h_edge[[0,2]] = h_edge[[2,0]]
        if v_edge is not None:
            v_edge[[0,2]] = v_edge[[2,0]]
        face_point = np.array([mesh.vertices[:,0].max(), 0, 0])
        face_normal = np.array([1, 0, 0])
    else:
        # z is top, no swap needed
        face_point = np.array([0, 0, mesh.vertices[:,2].max()])
        face_normal = np.array([0, 0, 1])
    normal_h_corner = h_corner - (-h_corner) / np.linalg.norm(h_corner)
    normal_h_edge = None if h_edge is None else h_edge - (-h_edge) / np.linalg.norm(h_edge)
    normal_v_corner = v_corner - (-v_corner) / np.linalg.norm(v_corner)
    normal_v_edge = None if v_edge is None else v_edge - (-v_edge) / np.linalg.norm(v_edge)

    if h_edge is not None and v_edge is not None:
        if np.linalg.norm(h_edge - v_edge) < 1e-6:
            # If the horizontal and vertical edge points are the same (can happen when e and n are both close to 1), only keep one to avoid duplicates
            v_edge = None
            ret_points = np.vstack([h_corner, v_corner, h_edge,])
            ret_normals = np.vstack([normal_h_corner, normal_v_corner, normal_h_edge,])
        else:
            ret_points = np.vstack([h_corner, v_corner, h_edge, v_edge])
            ret_normals = np.vstack([normal_h_corner, normal_v_corner, normal_h_edge, normal_v_edge])
    else:
        ret_points = np.vstack([h_corner, v_corner])
        ret_normals = np.vstack([normal_h_corner, normal_v_corner])

    # vis = draw_normals(ret_points, ret_normals, length=0.02)
    # trimesh.PointCloud(np.vstack([mesh.vertices, vis])).export("debug_supersphere.ply")
    if east < north:
        # Need to swap back the x and z for putting it in mujoco frame
        ret_points[:, [0,2]] = ret_points[:, [2,0]]
        ret_normals[:, [0,2]] = ret_normals[:, [2,0]]
        face_point[[0,2]] = face_point[[2,0]]
        face_normal[[0,2]] = face_normal[[2,0]]
                                                

    return ret_points, ret_normals, face_point.reshape(1,3), face_normal.reshape(1,3)


def get_sampling_points_doublering(mesh, size, mr, geom_mat):
    # For torus, y-z defines the circle, x is up
    # To get corners reliably, makes sense to rotate the torus about x-axis by 45 degrees first
    # First put the mesh in world coords
    world_mesh = mesh.copy()
    world_mesh.apply_transform(geom_mat)

    rot_z_p45 = trimesh.transformations.rotation_matrix(np.radians(45), [0, 0, 1])
    rot_z_m45 = trimesh.transformations.rotation_matrix(np.radians(-45), [0, 0, 1])
    
    mesh_rot = world_mesh.copy()
    mesh_rot.apply_transform(rot_z_p45)

    # Upper edge calculation
    center_point = np.mean(world_mesh.vertices, axis=0)
    y_edge = np.max(world_mesh.vertices[:,1])
    y_inner_edge = y_edge*0.9
    y_upper_edge = np.mean([y_edge, y_inner_edge])
    z_upper_edge = np.max(world_mesh.vertices[:,2])
    upper_edge_point = np.array([center_point[0], y_upper_edge, z_upper_edge])
    upper_edge_point = upper_edge_point.copy()
    # Normal is simply x
    upper_edge_normal = np.array([0, 0, 1])

    # Upper edge calculation
    center_point = np.mean(mesh_rot.vertices, axis=0)
    y_edge = np.max(mesh_rot.vertices[:,1])
    y_inner_edge = y_edge*0.9
    y_upper_edge = np.mean([y_edge, y_inner_edge])
    z_upper_edge = np.max(mesh_rot.vertices[:,2])
    upper_corner_point = np.array([center_point[0], y_upper_edge, z_upper_edge])
    # Normal is simply x
    upper_corner_normal = np.array([0, 0, 1])

    upper_corner_point = rot_z_m45[:3,:3] @ upper_corner_point
    upper_corner_normal = rot_z_m45[:3,:3] @ upper_corner_normal

    # upper_edge_vis = draw_normals(upper_edge_point.reshape(1,3), upper_edge_normal.reshape(1,3), length=0.02)
    # upper_corner_vis = draw_normals(upper_corner_point.reshape(1,3), upper_corner_normal.reshape(1,3), length=0.02)
    # trimesh.PointCloud(np.vstack([world_mesh.vertices, upper_edge_vis, upper_corner_vis])).export("debug_doublering.ply") 

    points = np.vstack([upper_edge_point, upper_corner_point])
    normals = np.vstack([upper_edge_normal, upper_corner_normal])
    return points, normals

def get_sampling_points_mesh_plane(mesh, num_points=10):
    # First fetch the 4 corner vertices of the plane
    vertices = mesh.vertices
    sorted_vertices = vertices[np.lexsort((vertices[:, 0], vertices[:, 1], vertices[:, 2]))]
    sorted_vertices = sorted_vertices[::-1]

    top_face_verts = sorted_vertices[:4]
    # Normal is always facing down the z-axis 
    normal = np.array([0, 0, 1])

    # Get the dimension of the plane in x and y by finding the max and min of the vertices
    x_min, y_min = np.min(top_face_verts[:, :2], axis=0)
    x_max, y_max = np.max(top_face_verts[:, :2], axis=0)
    z_max = np.max(top_face_verts[:, 2])

    # add a safety margin of 10% 
    x_margin = (x_max - x_min) * 0.2
    y_margin = (y_max - y_min) * 0.2
    x_min += x_margin
    x_max -= x_margin
    y_min += y_margin
    y_max -= y_margin

    # Sample N points randomly within the box
    xs = np.random.uniform(x_min, x_max, size=num_points)
    ys = np.random.uniform(y_min, y_max, size=num_points)
    zs = np.ones_like(xs) * z_max 
    points = np.stack([xs, ys, zs], axis=-1)
    normals = np.repeat(normal[None, :], repeats=num_points, axis=0)
    # face_pn_vis = draw_normals(points, normal, length=0.02)
    # trimesh.PointCloud(np.vstack([mesh.vertices, face_pn_vis])).export("debug_mesh_plane.ply")
    # breakpoint()
    
    return points, normals

def get_sampling_points_mesh_box(mesh, num_points=10):
    if num_points <= 0:
        return np.empty((0, 3)), np.empty((0, 3))

    # First fetch all vertices on the top face
    vertices = mesh.vertices
    z_max = np.max(vertices[:, 2])
    top_face_verts = vertices[np.isclose(vertices[:, 2], z_max)]
    # Normal is always facing down the z-axis 
    normal = np.array([0, 0, 1])

    # Get the dimension of the plane in x and y by finding the max and min of the vertices
    x_min, y_min = np.min(top_face_verts[:, :2], axis=0)
    x_max, y_max = np.max(top_face_verts[:, :2], axis=0)

    x_edge = x_max - x_min
    y_edge = y_max - y_min
    corner_radius = 0.2 * min(x_edge, y_edge)
    corner_centers = np.array(
        [
            [x_min, y_min],
            [x_min, y_max],
            [x_max, y_min],
            [x_max, y_max],
        ],
        dtype=float,
    )

    accepted_xy = []
    while sum(len(batch) for batch in accepted_xy) < num_points:
        remaining = num_points - sum(len(batch) for batch in accepted_xy)
        batch_size = max(remaining * 4, 16)
        candidates = np.column_stack(
            (
                np.random.uniform(x_min, x_max, size=batch_size),
                np.random.uniform(y_min, y_max, size=batch_size),
            )
        )
        corner_distances = np.linalg.norm(
            candidates[:, None, :] - corner_centers[None, :, :],
            axis=-1,
        )
        keep = np.all(corner_distances > corner_radius, axis=1)
        if np.any(keep):
            accepted_xy.append(candidates[keep][:remaining])

    xy = np.vstack(accepted_xy)[:num_points]
    xs = xy[:, 0]
    ys = xy[:, 1]
    zs = np.ones_like(xs) * z_max
    points = np.stack([xs, ys, zs], axis=-1)
    normals = np.repeat(normal[None, :], repeats=num_points, axis=0)
    # face_pn_vis = draw_normals(points, normal, length=0.02)
    # trimesh.PointCloud(np.vstack([mesh.vertices, face_pn_vis])).export("debug_mesh_box.ply")
    
    return points, normals
