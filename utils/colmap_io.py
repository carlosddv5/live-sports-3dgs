"""Read and write COLMAP calibration files (cameras, images, points3D) in .bin or .txt format.

Also includes helpers to pass COLMAP cameras to other models (Depth Anything 3),
to read the camera sampling CSV, and to generate an initial point cloud for
datasets that ship without one (BASKET).
"""
import struct
import numpy as np

CAMERA_MODEL_NUM_PARAMS = {
    0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12,
}
CAMERA_MODEL_NAMES = {
    0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL",
    4: "OPENCV", 5: "OPENCV_FISHEYE", 6: "FULL_OPENCV", 7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE", 9: "RADIAL_FISHEYE", 10: "THIN_PRISM_FISHEYE",
}


def _read_bytes(fid, num_bytes, fmt, endian="<"):
    return struct.unpack(endian + fmt, fid.read(num_bytes))


def _params_to_K(model_id, params):
    """Build the 3x3 intrinsic matrix from the camera model parameters."""
    if model_id in (0, 2, 7, 8):  # single focal length models: f, cx, cy, ...
        f, cx, cy = params[0], params[1], params[2]
        fx = fy = f
    else:  # separate fx, fy: PINHOLE, OPENCV, ...
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def qvec2rotmat(qvec):
    qw, qx, qy, qz = qvec
    return np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2],
    ])


# ---------- cameras ----------

def _read_cameras_bin(path):
    cameras = {}
    with open(path, "rb") as fid:
        num_cameras = _read_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_id, model_id, width, height = _read_bytes(fid, 24, "iiQQ")
            num_params = CAMERA_MODEL_NUM_PARAMS[model_id]
            params = _read_bytes(fid, 8 * num_params, "d" * num_params)
            cameras[camera_id] = _params_to_K(model_id, params)
    return cameras


def _read_cameras_txt(path):
    cameras = {}
    with open(path, "r") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            model_name = parts[1]
            model_id = {v: k for k, v in CAMERA_MODEL_NAMES.items()}[model_name]
            params = [float(p) for p in parts[4:]]
            cameras[camera_id] = _params_to_K(model_id, params)
    return cameras


def read_cameras(path):
    """Return dict[camera_id] -> intrinsic matrix K (3x3). Format is detected from the extension."""
    return _read_cameras_bin(path) if str(path).endswith(".bin") else _read_cameras_txt(path)


# ---------- images ----------

def _read_images_bin(path):
    images = {}
    with open(path, "rb") as fid:
        num_images = _read_bytes(fid, 8, "Q")[0]
        for _ in range(num_images):
            props = _read_bytes(fid, 64, "idddddddi")
            qvec = np.array(props[1:5])
            tvec = np.array(props[5:8])
            camera_id = props[8]
            name = ""
            c = _read_bytes(fid, 1, "c")[0]
            while c != b"\x00":
                name += c.decode("utf-8", errors="replace")
                c = _read_bytes(fid, 1, "c")[0]
            num_points2D = _read_bytes(fid, 8, "Q")[0]
            fid.read(24 * num_points2D)  # x, y, point3D_id: not needed here
            images[name] = (qvec, tvec, camera_id)
    return images


def _read_images_txt(path):
    images = {}
    with open(path, "r") as fid:
        # Only comment lines are dropped. An image with no 2D points has an empty
        # POINTS2D line, and it must be kept or the 2-line pairing breaks.
        lines = [l.rstrip("\n") for l in fid if not l.strip().startswith("#")]
    if len(lines) % 2 == 1:
        lines.pop()  # trailing line without its pair
    for i in range(0, len(lines), 2):  # 2 lines per image, the POINTS2D line is ignored
        parts = lines[i].split()
        qvec = np.array([float(x) for x in parts[1:5]])
        tvec = np.array([float(x) for x in parts[5:8]])
        camera_id = int(parts[8])
        name = parts[9]
        images[name] = (qvec, tvec, camera_id)
    return images


def read_images(path):
    """Return dict[image_name] -> (qvec, tvec, camera_id). Format is detected from the extension."""
    return _read_images_bin(path) if str(path).endswith(".bin") else _read_images_txt(path)


# ---------- points3D ----------

def _read_points3D_bin(path):
    xyz, rgb = [], []
    with open(path, "rb") as fid:
        num_points = _read_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            props = _read_bytes(fid, 43, "QdddBBBd")
            xyz.append(props[1:4])
            rgb.append(props[4:7])
            track_length = _read_bytes(fid, 8, "Q")[0]
            fid.read(8 * track_length)
    return np.array(xyz), np.array(rgb)


def _read_points3D_txt(path):
    xyz, rgb = [], []
    with open(path, "r") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            xyz.append([float(p) for p in parts[1:4]])
            rgb.append([int(p) for p in parts[4:7]])
    return np.array(xyz), np.array(rgb)


def read_points3D(path):
    """Return (xyz Nx3, rgb Nx3). Format is detected from the extension."""
    return _read_points3D_bin(path) if str(path).endswith(".bin") else _read_points3D_txt(path)


# ---------- combined ----------

def get_camera_for_image(name, cameras, images):
    """Return (K, R, t) for one image: intrinsics plus world-to-camera rotation and translation."""
    qvec, tvec, camera_id = images[name]
    K = cameras[camera_id]
    R = qvec2rotmat(qvec)
    t = tvec
    return K, R, t


# ---------- helpers to pass cameras to other models (e.g. DA3) ----------

def build_extrinsics(R, t):
    """Turn (R, t) from get_camera_for_image into a 4x4 world-to-camera matrix."""
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = t
    return E


def load_scene_cameras(images_dir, cameras_path, images_path, camera_ids):
    """For a subset of cameras, return image paths, extrinsics (N,4,4) and
    intrinsics (N,3,3), all in the same order as camera_ids."""
    cams = read_cameras(cameras_path)
    imgs = read_images(images_path)
    name_by_camera_id = {v[2]: k for k, v in imgs.items()}

    image_paths, extrinsics, intrinsics = [], [], []
    for cam_id in camera_ids:
        name = name_by_camera_id[cam_id]
        K, R, t = get_camera_for_image(name, cams, imgs)
        image_paths.append(f"{images_dir}/{name}")
        extrinsics.append(build_extrinsics(R, t))
        intrinsics.append(K)
    return image_paths, np.array(extrinsics), np.array(intrinsics)


def read_camera_sampling(csv_path, column):
    """Read the camera sampling CSV and return the camera_ids marked "SI" (yes)
    in the given column: ground_truth_5pct, train_12pct, train_35pct or train_100pct."""
    import csv
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    return [int(r["camera_id"]) for r in rows if r[column] == "SI"]


# ---------- full read/write (to filter and rewrite a subset of cameras) ----------

def _read_cameras_full_bin(path):
    cameras = {}
    with open(path, "rb") as fid:
        num_cameras = _read_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_id, model_id, width, height = _read_bytes(fid, 24, "iiQQ")
            num_params = CAMERA_MODEL_NUM_PARAMS[model_id]
            params = _read_bytes(fid, 8 * num_params, "d" * num_params)
            cameras[camera_id] = (model_id, width, height, params)
    return cameras


def _read_cameras_full_txt(path):
    cameras = {}
    with open(path, "r") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            model_id = {v: k for k, v in CAMERA_MODEL_NAMES.items()}[parts[1]]
            width, height = int(parts[2]), int(parts[3])
            params = tuple(float(p) for p in parts[4:])
            cameras[camera_id] = (model_id, width, height, params)
    return cameras


def read_cameras_full(path):
    """Like read_cameras, but keeps (model_id, width, height, params) so the
    file can be written back."""
    return _read_cameras_full_bin(path) if str(path).endswith(".bin") else _read_cameras_full_txt(path)


def _read_images_full_bin(path):
    images = {}
    with open(path, "rb") as fid:
        num_images = _read_bytes(fid, 8, "Q")[0]
        for _ in range(num_images):
            props = _read_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec, tvec, camera_id = props[1:5], props[5:8], props[8]
            name = ""
            c = _read_bytes(fid, 1, "c")[0]
            while c != b"\x00":
                name += c.decode("utf-8", errors="replace")
                c = _read_bytes(fid, 1, "c")[0]
            num_points2D = _read_bytes(fid, 8, "Q")[0]
            points2d = []
            for _ in range(num_points2D):
                x, y, point3d_id = _read_bytes(fid, 24, "ddq")
                points2d.append((x, y, point3d_id))
            images[camera_id] = (image_id, qvec, tvec, name, points2d)
    return images


def _read_images_full_txt(path):
    images = {}
    with open(path, "r") as fid:
        lines = [l.rstrip("\n") for l in fid if not l.strip().startswith("#")]
    if len(lines) % 2 == 1:
        lines.pop()  # trailing line without its pair (an empty POINTS2D line is a valid pair)
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        image_id = int(parts[0])
        qvec = tuple(float(x) for x in parts[1:5])
        tvec = tuple(float(x) for x in parts[5:8])
        camera_id = int(parts[8])
        name = parts[9]
        p2d_parts = lines[i + 1].split()
        points2d = [(float(p2d_parts[j]), float(p2d_parts[j + 1]), int(p2d_parts[j + 2]))
                    for j in range(0, len(p2d_parts), 3)]
        images[camera_id] = (image_id, qvec, tvec, name, points2d)
    return images


def read_images_full(path):
    """Like read_images, but keeps image_id and the 2D-3D correspondences
    (x, y, point3D_id). make_depth_scale.py needs them to align monocular depth
    with the COLMAP points. Without them every depth scale comes out as 0."""
    return _read_images_full_bin(path) if str(path).endswith(".bin") else _read_images_full_txt(path)


def write_cameras_txt(cameras_full, path):
    """Write cameras.txt from read_cameras_full output.

    SIMPLE_PINHOLE is written as PINHOLE (fx = fy = f, same cx, cy), which is an
    exact conversion. The text reader in gaussian-splatting (colmap_loader.py)
    only accepts PINHOLE, while its binary reader accepts more models.
    """
    with open(path, "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(cameras_full)}\n")
        for camera_id, (model_id, width, height, params) in cameras_full.items():
            if model_id == 0:  # SIMPLE_PINHOLE (f, cx, cy) -> PINHOLE (fx, fy, cx, cy)
                model_name = "PINHOLE"
                f_, cx, cy = params
                params = (f_, f_, cx, cy)
            else:
                model_name = CAMERA_MODEL_NAMES[model_id]
            params_str = " ".join(str(p) for p in params)
            f.write(f"{camera_id} {model_name} {width} {height} {params_str}\n")


def write_images_txt(images_full, camera_ids, path):
    """Write images.txt for the given camera_ids only, including the 2D-3D
    correspondences needed by make_depth_scale.py (see read_images_full)."""
    with open(path, "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(camera_ids)}\n")
        for cam_id in camera_ids:
            image_id, qvec, tvec, name, points2d = images_full[cam_id]
            qw, qx, qy, qz = qvec
            tx, ty, tz = tvec
            f.write(f"{image_id} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {cam_id} {name}\n")
            f.write(" ".join(f"{x} {y} {pid}" for x, y, pid in points2d) + "\n")


def write_points3D_txt(xyz, rgb, path):
    """Write points3D.txt without tracks. Tracks are not needed by the
    training code, the file only has to be valid."""
    with open(path, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(xyz)}\n")
        for i, ((x, y, z), (r, g, b)) in enumerate(zip(xyz, rgb)):
            f.write(f"{i} {x} {y} {z} {int(r)} {int(g)} {int(b)} 0.0\n")


def generate_floor_pointcloud(images, num_points=100000, floor_margin=0.6, floor_thickness=1.0):
    """Random initial point cloud for datasets without a COLMAP reconstruction
    (BASKET ships cameras but no points3D).

    Points are drawn uniformly in a slab of height floor_thickness that starts at
    the lowest camera position (z axis), over the central floor_margin fraction
    of the area spanned by the cameras. This keeps the initial points near the
    court instead of filling the whole volume between cameras. The original
    repository uses a similar random init for Blender data.
    """
    positions = []
    for qvec, tvec, _ in images.values():
        R = qvec2rotmat(qvec)
        positions.append(-R.T @ tvec)
    positions = np.array(positions)

    cx, cy = positions[:, 0].mean(), positions[:, 1].mean()
    x_half = (positions[:, 0].max() - positions[:, 0].min()) / 2 * floor_margin
    y_half = (positions[:, 1].max() - positions[:, 1].min()) / 2 * floor_margin
    floor_z = positions[:, 2].min()

    xyz = np.random.uniform(
        low=[cx - x_half, cy - y_half, floor_z],
        high=[cx + x_half, cy + y_half, floor_z + floor_thickness],
        size=(num_points, 3),
    )
    rgb = np.random.randint(100, 200, size=(num_points, 3))
    return xyz, rgb
