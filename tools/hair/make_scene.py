"""Make the scene folder of a hairstyle: cameras, GT strands, head mesh and soft masks.

Usage:
    python tools/hair/make_scene.py --ply <strands.ply> --head <head.obj> --dst data/hair/<model>

The soft masks need an NVIDIA GPU with EGL, PyOpenGL and pyrender. tools/hair/render_blender.py renders the images.
"""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Frame of the scene: each hairstyle takes the centre (metres) and the scale (units per metre) of GeomHair model 380.
SCENE_CENTER = np.array([-0.006382197141647339, 1.6876536011695862, -0.03693801909685135])
SCENE_SCALE = 8.969097229361594
POINTS_PER_STRAND = 100              # points of one strand in the PLY file, strand after strand
HAIR_RADIUS_M = 0.00013333           # radius of a strand, in metres
# Cameras on a spherical cap that look at the origin; view i is a test view when i % TEST_EVERY == TEST_EVERY - 1.
NUM_VIEWS = 100
TEST_EVERY = 8
WIDTH, HEIGHT = 1200, 800            # image size, in pixels
FOVX = 0.889                         # horizontal field of view, in radians
CAMERA_DISTANCE = 8.5                # distance of each camera from the origin
ELEVATION_DEG = (-15.0, 75.0)        # sin(elevation) is uniform between these limits
NEAR, FAR = 0.1, 100.0               # clip planes of the projection
# Soft masks: an ID pass at SUPERSAMPLE x the image size, a Gaussian pixel filter, then a box downsample.
SUPERSAMPLE = 8
PIXEL_SIGMA = 0.5                    # sigma of the pixel filter, in output pixels
TUBE_SIDES = 6                       # a strand segment is a hexagonal tube
MAX_BUFFER_BYTES = 1 << 30           # largest vertex buffer of one draw call
EGL_DEVICE_UUID_EXT = 0x335C
MASK_FORMAT = ("16-bit grey PNG; coverage = value / 65535. hair: visible hair coverage M (the head occludes); "
               "head: visible head coverage H (the hair occludes)")

VERTEX_SHADER = """
#version 410 core
layout(location = 0) in vec3 a_pos;
uniform mat4 u_vp;
void main() { gl_Position = u_vp * vec4(a_pos, 1.0); }
"""
FRAGMENT_SHADER = """
#version 410 core
uniform vec3 u_id;
out vec4 o_col;
void main() { o_col = vec4(u_id, 1.0); }
"""


# x, y, z [n, 3] float32 of the vertex element of a binary little-endian PLY file; the vertex element comes first.
def read_ply_points(path) -> np.ndarray:
    types = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
             "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}
    lines = []
    with open(path, "rb") as handle:
        while not lines or lines[-1] != "end_header":
            line = handle.readline()
            if not line:
                raise ValueError(f"{path}: the header has no end_header line")
            lines.append(line.decode("ascii").strip())
        offset = handle.tell()
    if lines[0] != "ply" or "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"{path} is not a binary little-endian PLY file")
    first = next(i for i, line in enumerate(lines) if line.startswith("element "))
    _, name, count = lines[first].split()
    if name != "vertex":
        raise ValueError(f"{path}: the first element is {name}, not vertex")
    fields = []
    for line in lines[first + 1:]:
        tokens = line.split()
        if tokens[0] in ("comment", "obj_info"):
            continue
        if tokens[0] != "property":
            break
        if len(tokens) != 3:
            raise ValueError(f"{path}: the vertex element has a list property")
        fields.append((tokens[2], "<" + types[tokens[1]]))
    data = np.fromfile(path, dtype=np.dtype(fields), count=int(count), offset=offset)
    if len(data) != int(count):
        raise ValueError(f"{path}: {len(data)} vertices in the file, {count} in the header")
    return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)


# Vertices [n, 3] float64, triangles [m, 3] int64 (0-based) and the group name of each triangle of an OBJ file.
def read_obj(path):
    vertices, faces, groups, group = [], [], [], ""
    with open(path) as handle:
        for line in handle:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "v":
                vertices.append([float(x) for x in tokens[1:4]])
            elif tokens[0] == "g":
                group = line.split(maxsplit=1)[1].strip() if len(tokens) > 1 else ""
            elif tokens[0] == "f":
                if len(tokens) != 4:
                    raise ValueError(f"{path}: a face has {len(tokens) - 1} vertices; the mesh must have triangles")
                faces.append([int(token.split("/")[0]) for token in tokens[1:]])
                groups.append(group)
    vertices = np.array(vertices, np.float64).reshape(-1, 3)
    faces = np.array(faces, np.int64).reshape(-1, 3)
    if faces.size and (faces.min() < 1 or faces.max() > len(vertices)):
        raise ValueError(f"{path}: a face vertex is not in 1..{len(vertices)}")
    return vertices, faces - 1, np.array(groups, dtype=str)


# Points of the hairstyle (metres, float64) in the frame of the scene, float32: (v - center) * scale.
def normalize(points: np.ndarray) -> np.ndarray:
    return ((points - SCENE_CENTER) * SCENE_SCALE).astype(np.float32)


# Write a mesh in the frame of the scene: a comment line, the v records (%.9g of float32) and the f records.
def write_normalized_obj(path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with open(path, "x") as handle:
        handle.write("# vertices in the frame of the scene: (v - center) * scale\n")
        np.savetxt(handle, np.asarray(vertices, np.float32), fmt="v %.9g %.9g %.9g")
        np.savetxt(handle, np.asarray(faces).astype(np.int64) + 1, fmt="f %d %d %d")


# Strands [N, POINTS_PER_STRAND, 3] of a PLY file in the frame of the scene; the file must hold whole strands.
def read_strands(path) -> np.ndarray:
    raw = read_ply_points(path)
    if len(raw) % POINTS_PER_STRAND != 0:
        raise SystemExit(f"{path}: {len(raw)} points do not make strands of {POINTS_PER_STRAND} points")
    points = raw.reshape(-1, POINTS_PER_STRAND, 3).astype(np.float64)
    step_in = float(np.median(np.linalg.norm(np.diff(points, axis=1), axis=-1)))
    step_across = float(np.median(np.linalg.norm(points[1:, 0] - points[:-1, -1], axis=-1)))
    if not step_across > 20.0 * step_in:
        raise SystemExit(f"{path} does not hold consecutive strands of {POINTS_PER_STRAND} points")
    return normalize(points)


# World-to-camera matrix of a camera at eye that looks at center, with the up vector up.
def look_at(eye, center, up):
    z = eye - center
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, eye
    return np.linalg.inv(pose)


# OpenGL perspective projection.
def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(fovy / 2)
    m = np.zeros((4, 4), np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


# Camera-to-world matrices (Blender camera axes: x right, y up, z back) on a spherical cap; golden-angle azimuths.
def camera_poses() -> list:
    golden = math.pi * (3.0 - math.sqrt(5.0))
    s0, s1 = (math.sin(math.radians(angle)) for angle in ELEVATION_DEG)
    poses = []
    for i in range(NUM_VIEWS):
        elevation = math.asin(s0 + (i + 0.5) / NUM_VIEWS * (s1 - s0))
        azimuth = (i * golden) % (2.0 * math.pi)
        direction = np.array([math.cos(elevation) * math.sin(azimuth), math.sin(elevation),
                              math.cos(elevation) * math.cos(azimuth)])
        poses.append(np.linalg.inv(look_at(CAMERA_DISTANCE * direction, np.zeros(3), np.array([0.0, 1.0, 0.0]))))
    return poses


# Split ("train" or "test") of each view.
def view_splits() -> list:
    return ["test" if i % TEST_EVERY == TEST_EVERY - 1 else "train" for i in range(NUM_VIEWS)]


# World-to-clip matrix of each camera pose.
def view_projections(poses: list) -> list:
    fovy = 2.0 * math.atan(math.tan(FOVX / 2.0) * HEIGHT / WIDTH)
    projection = perspective(fovy, math.tan(FOVX / 2) / math.tan(fovy / 2), NEAR, FAR)
    return [projection @ np.linalg.inv(pose) for pose in poses]


# Flags [n] of the points [n, 3] outside the image and in front of the near plane, in one view or more.
def view_flags(points: np.ndarray, projections: list):
    homogeneous = np.concatenate([np.asarray(points, np.float64), np.ones((len(points), 1))], axis=1)
    outside = np.zeros(len(points), dtype=bool)
    near = np.zeros(len(points), dtype=bool)
    for matrix in projections:
        x, y, z, w = (homogeneous @ np.asarray(matrix, np.float64).T).T
        outside |= (w > 0) & ((np.abs(x) > w) | (np.abs(y) > w))
        near |= z < -w
    return outside, near


# Strands, head mesh and cameras of the scene; stop when a strand point or a head vertex is not usable in a view.
def prepare_scene(ply, head) -> dict:
    points = read_strands(ply)
    head_vertices, head_faces, _ = read_obj(head)
    head_vertices = normalize(head_vertices)
    poses = camera_poses()
    projections = view_projections(poses)
    _, hair_near = view_flags(points.reshape(-1, 3), projections)
    head_outside, head_near = view_flags(head_vertices, projections)
    if hair_near.any() or head_outside.any() or head_near.any():
        raise SystemExit(f"{int(hair_near.sum())} strand points lie in front of the near plane, and "
                         f"{int((head_outside | head_near).sum())} head vertices leave a view")
    print(f"strands: {len(points)}; head: {len(head_vertices)} vertices, {len(head_faces)} faces")
    return {"points": points, "head_vertices": head_vertices, "head_faces": head_faces, "poses": poses,
            "projections": projections, "splits": view_splits()}


# Write strands_gt.pt, head_normalized.obj and transforms_{train,test}.json to the new folder dst.
def write_scene(dst: Path, scene: dict) -> None:
    dst.mkdir(parents=True)
    torch.save({"points": torch.from_numpy(scene["points"]), "center": torch.from_numpy(SCENE_CENTER),
                "scale": SCENE_SCALE, "sigma": HAIR_RADIUS_M * SCENE_SCALE}, dst / "strands_gt.pt")
    write_normalized_obj(dst / "head_normalized.obj", scene["head_vertices"], scene["head_faces"])
    for split in ("train", "test"):
        frames = [{"file_path": f"{split}/r_{i:03d}", "transform_matrix": pose.tolist()}
                  for i, pose in enumerate(scene["poses"]) if scene["splits"][i] == split]
        with open(dst / f"transforms_{split}.json", "w") as handle:
            json.dump({"camera_angle_x": FOVX, "frames": frames}, handle, indent=2)


# Vertices [S * (P - 1) * 12, 3] float32 and triangles of hexagonal tubes with the radius around the strands [S, P, 3].
def tube_mesh(points: np.ndarray, radius: float):
    a = points[:, :-1].reshape(-1, 3).astype(np.float64)
    b = points[:, 1:].reshape(-1, 3).astype(np.float64)
    tangent = b - a
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True).clip(1e-8)
    reference = np.where(np.abs(tangent[:, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
    n1 = np.cross(tangent, reference)
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True).clip(1e-8)
    n2 = np.cross(tangent, n1)
    angle = np.linspace(0, 2 * np.pi, TUBE_SIDES, endpoint=False)
    ring = (np.cos(angle)[None, :, None] * n1[:, None, :] + np.sin(angle)[None, :, None] * n2[:, None, :]) * radius
    vertices = np.concatenate([a[:, None, :] + ring, b[:, None, :] + ring], axis=1).astype(np.float32)
    k = np.arange(TUBE_SIDES)
    k1 = (k + 1) % TUBE_SIDES
    side = np.concatenate([np.stack([k, k1, k + TUBE_SIDES], 1), np.stack([k1, k1 + TUBE_SIDES, k + TUBE_SIDES], 1)], 0)
    faces = (side[None] + (np.arange(len(a)) * 2 * TUBE_SIDES)[:, None, None]).reshape(-1).astype(np.uint32)
    return np.ascontiguousarray(vertices.reshape(-1, 3)), faces


# Parts (vertices, triangles from 0) of the tube mesh of whole strands, each part with at most max_bytes of vertices.
def tube_chunks(vertices: np.ndarray, faces: np.ndarray, strand_count: int, max_bytes: int) -> list:
    vertices_per_strand, faces_per_strand = len(vertices) // strand_count, len(faces) // strand_count
    strands_per_chunk = max_bytes // (vertices.nbytes // strand_count)
    chunks = []
    for first in range(0, strand_count, strands_per_chunk):
        end = min(first + strands_per_chunk, strand_count)
        v0 = first * vertices_per_strand
        chunks.append((vertices[v0:end * vertices_per_strand],
                       faces[first * faces_per_strand:end * faces_per_strand] - np.uint32(v0)))
    return chunks


# Separable Gaussian blur of a [C, H, W] tensor, sigma in pixels of the tensor.
def gaussian_pixel_filter(image: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=image.dtype, device=image.device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    c = image.shape[0]
    image = image.unsqueeze(0)
    image = F.conv2d(F.pad(image, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    image = F.conv2d(F.pad(image, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return image.squeeze(0)


# EGL context on the EGL device of CUDA device 0 (the order of the EGL devices can differ from the CUDA order).
def egl_context(width: int, height: int):
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    from pyrender.platforms import egl as pegl  # pyrender first: it installs the EGL platform of PyOpenGL
    from OpenGL import EGL
    query = pegl._get_egl_func("eglQueryDeviceBinaryEXT", EGL.EGLBoolean, pegl._EGLDeviceEXT,
                               EGL.EGLint, EGL.EGLint, ctypes.c_void_p, ctypes.POINTER(EGL.EGLint))
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda_device, cuda_uuid = ctypes.c_int(0), (ctypes.c_ubyte * 16)()
    if (cuda.cuInit(0) != 0 or cuda.cuDeviceGet(ctypes.byref(cuda_device), 0) != 0
            or cuda.cuDeviceGetUuid(cuda_uuid, cuda_device) != 0):
        raise SystemExit("cannot read the UUID of CUDA device 0")
    for device in pegl.query_devices():
        uuid, size = (ctypes.c_ubyte * 16)(), EGL.EGLint(0)
        if (query is not None and query(device._display, EGL_DEVICE_UUID_EXT, 16, ctypes.cast(uuid, ctypes.c_void_p),
                                        ctypes.byref(size)) and bytes(uuid) == bytes(cuda_uuid)):
            platform = pegl.EGLPlatform(width, height, device=device)
            platform.init_context()
            platform.make_current()
            return platform
    raise SystemExit("no EGL device has the UUID of CUDA device 0")


# Write the soft masks hair/ (M) and head/ (H) of each view and masks.json to mask_dir; the hair and the head occlude.
def render_masks(mask_dir: Path, scene: dict) -> None:
    radius = HAIR_RADIUS_M * SCENE_SCALE
    width, height = WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE
    tube_vertices, tube_faces = tube_mesh(scene["points"], radius)
    chunks = tube_chunks(tube_vertices, tube_faces, len(scene["points"]), MAX_BUFFER_BYTES)
    platform = egl_context(width, height)
    from OpenGL import GL
    from OpenGL.GL import shaders
    program = shaders.compileProgram(shaders.compileShader(VERTEX_SHADER, GL.GL_VERTEX_SHADER),
                                     shaders.compileShader(FRAGMENT_SHADER, GL.GL_FRAGMENT_SHADER))

    # One vertex array (positions and triangles) for each mesh part.
    def vertex_array(vertices, faces):
        array = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(array)
        vertex_buffer, index_buffer = GL.glGenBuffers(2)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vertex_buffer)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, index_buffer)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, faces.nbytes, faces, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 12, ctypes.c_void_p(0))
        return array, faces.size

    head = vertex_array(np.ascontiguousarray(scene["head_vertices"], np.float32),
                        np.ascontiguousarray(scene["head_faces"], np.uint32))
    tubes = [vertex_array(vertices, faces) for vertices, faces in chunks]
    framebuffer = GL.glGenFramebuffers(1)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, framebuffer)
    colour, depth = GL.glGenRenderbuffers(2)
    for buffer, storage, attachment in ((colour, GL.GL_RGBA8, GL.GL_COLOR_ATTACHMENT0),
                                        (depth, GL.GL_DEPTH_COMPONENT24, GL.GL_DEPTH_ATTACHMENT)):
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, buffer)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, storage, width, height)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, attachment, GL.GL_RENDERBUFFER, buffer)
    if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
        raise SystemExit("the EGL framebuffer is not complete")
    GL.glUseProgram(program)
    GL.glDisable(GL.GL_CULL_FACE)
    GL.glEnable(GL.GL_DEPTH_TEST)
    GL.glDisable(GL.GL_BLEND)
    GL.glViewport(0, 0, width, height)
    GL.glClearColor(0.0, 0.0, 0.0, 0.0)
    for sub in ("hair", "head"):
        for split in ("train", "test"):
            (mask_dir / sub / split).mkdir(parents=True)
    for i, projection in enumerate(scene["projections"]):
        # Head in green, then the hair in red with the depth test.
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(program, "u_vp"), 1, GL.GL_TRUE, projection.astype(np.float32))
        for parts, rgb in (([head], (0.0, 1.0, 0.0)), (tubes, (1.0, 0.0, 0.0))):
            GL.glUniform3f(GL.glGetUniformLocation(program, "u_id"), *rgb)
            for array, count in parts:
                GL.glBindVertexArray(array)
                GL.glDrawElements(GL.GL_TRIANGLES, count, GL.GL_UNSIGNED_INT, None)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
        pixels = GL.glReadPixels(0, 0, width, height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
        ids = np.frombuffer(pixels, np.uint8).reshape(height, width, 4)[::-1].copy()   # GL rows start at the bottom
        ids = torch.from_numpy(ids).cuda().permute(2, 0, 1).float() / 255.0
        coverage = F.avg_pool2d(gaussian_pixel_filter(ids, PIXEL_SIGMA * SUPERSAMPLE).unsqueeze(0), SUPERSAMPLE)[0]
        for sub, mask in (("hair", coverage[0]), ("head", coverage[1])):
            value = (mask.clamp(0.0, 1.0) * 65535.0).round().to(torch.int32).cpu().numpy().astype(np.uint16)
            Image.fromarray(value).save(mask_dir / sub / scene["splits"][i] / f"r_{i:03d}.png")
    platform.make_uncurrent()
    platform.delete_context()
    (mask_dir / "masks.json").write_text(json.dumps(
        {"format": MASK_FORMAT, "center": SCENE_CENTER.tolist(), "scale": SCENE_SCALE, "tube_radius": radius},
        indent=1) + "\n")


# Make the scene folder: strands_gt.pt, head_normalized.obj, the transforms and the soft masks.
def main() -> None:
    parser = argparse.ArgumentParser(description="Make the scene folder of a hairstyle")
    parser.add_argument("--ply", type=Path, required=True,
                        help=f"strand PLY file in metres: {POINTS_PER_STRAND} points per strand, strand after strand")
    parser.add_argument("--head", type=Path, required=True, help="head mesh (OBJ) in the frame of the strands")
    parser.add_argument("--dst", type=Path, required=True, help="new scene folder")
    options = parser.parse_args()
    if options.dst.exists():
        raise SystemExit(f"{options.dst} exists; give a new folder")
    scene = prepare_scene(options.ply, options.head)
    write_scene(options.dst, scene)
    render_masks(options.dst / "masks", scene)
    print(f"wrote {options.dst}")


if __name__ == "__main__":
    main()
