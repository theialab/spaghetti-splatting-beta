"""Render the training and test images of a hair scene folder with Blender Cycles (Blender 4.0).

Usage:
    blender -b --factory-startup -P tools/hair/render_blender.py -- --scene data/hair/<model> \
        [--melanin 0.75] [--redness 0.25] [--samples 2048] [--views r_007,r_023]

The script reads transforms_{train,test}.json, head_normalized.obj and strands_gt.pt of the scene folder. It writes
RGBA images (straight alpha over a transparent film) to train/ and test/. Cycles renders on the OptiX GPUs; with no
OptiX GPU, it renders on the CPU.
"""
import argparse
import collections
import io
import json
import pickle
import sys
import time
import zipfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

WIDTH, HEIGHT = 1200, 800            # image size, in pixels
EXPOSURE = -1.5                      # exposure of the AgX view transform
HEAD_GREY = 0.70                     # sRGB albedo of the head
LIGHT_STRENGTH = 0.9                 # energy factor of the key, fill and rim lights
WORLD_STRENGTH = 0.8                 # strength of the white world light
TORCH_STORAGES = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "LongStorage": "<i8", "IntStorage": "<i4"}


# Content of a torch file (zip format) with numpy arrays in place of the tensors, without torch.
def load_torch_file(path):
    with zipfile.ZipFile(path) as archive:
        pickle_name = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        root = pickle_name[:-len("data.pkl")]

        # Unpickler that reads the tensors of the archive as numpy arrays.
        class Unpickler(pickle.Unpickler):

            # Globals of a tensor file: the tensor rebuild, the storage types and OrderedDict, nothing else.
            def find_class(self, module, name):
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return rebuild_tensor
                if module == "torch" and name in TORCH_STORAGES:
                    return np.dtype(TORCH_STORAGES[name])
                if (module, name) == ("collections", "OrderedDict"):
                    return collections.OrderedDict
                raise pickle.UnpicklingError(f"{path}: {module}.{name} is not a tensor type")

            # Storage of a tensor: the array of its record in the archive.
            def persistent_load(self, saved_id):
                _, dtype, key, _, _ = saved_id
                return np.frombuffer(archive.read(f"{root}data/{key}"), dtype=dtype)

        return Unpickler(io.BytesIO(archive.read(pickle_name))).load()


# Array of a tensor from its storage, element offset, shape and strides (in elements).
def rebuild_tensor(storage, offset, shape, strides, *_):
    return np.lib.stride_tricks.as_strided(storage[offset:], shape, [step * storage.itemsize for step in strides])


# Linear value of an sRGB value.
def srgb_to_linear(c):
    c = float(np.clip(c, 0, 1))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


# Remove the objects and the data blocks of the start scene.
def clear():
    for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.hair_curves, bpy.data.materials,
                       bpy.data.lights, bpy.data.cameras, bpy.data.worlds, bpy.data.images):
        for block in list(collection):
            collection.remove(block)


# Principled Hair BSDF, Chiang model, melanin parametrization.
def hair_material(melanin: float, redness: float):
    material = bpy.data.materials.new("hair")
    material.use_nodes = True
    nodes = material.node_tree
    nodes.nodes.clear()
    output = nodes.nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.nodes.new("ShaderNodeBsdfHairPrincipled")
    shader.model = "CHIANG"
    shader.parametrization = "MELANIN"
    shader.inputs["Melanin"].default_value = melanin
    shader.inputs["Melanin Redness"].default_value = redness
    nodes.links.new(shader.outputs[0], output.inputs["Surface"])
    return material


# Grey diffuse material of the head.
def head_material():
    material = bpy.data.materials.new("head")
    material.use_nodes = True
    nodes = material.node_tree
    nodes.nodes.clear()
    output = nodes.nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.nodes.new("ShaderNodeBsdfDiffuse")
    grey = srgb_to_linear(HEAD_GREY)
    shader.inputs["Color"].default_value = (grey, grey, grey, 1)
    nodes.links.new(shader.outputs[0], output.inputs["Surface"])
    return material


# GT strands as Cycles curves with the strand radius "sigma"; returns the vertices [V, 3].
def build_strands(gt: dict, material):
    points = gt["points"]
    vertices = np.ascontiguousarray(points.reshape(-1, 3), dtype=np.float32)
    curves = bpy.data.hair_curves.new("strands")
    curves.add_curves([int(points.shape[1])] * int(points.shape[0]))
    curves.position_data.foreach_set("vector", vertices.reshape(-1))
    curves.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
        "value", np.full(len(vertices), gt["sigma"], np.float32))
    curves.materials.append(material)
    strands = bpy.data.objects.new("strands", curves)
    bpy.context.scene.collection.objects.link(strands)
    return vertices


# Head mesh of an OBJ file with smooth shading.
def build_head(path: Path, material) -> None:
    vertices, faces = [], []
    for line in open(path):
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(token.split("/")[0]) - 1 for token in line.split()[1:]])
    mesh = bpy.data.meshes.new("head")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    mesh.materials.append(material)
    head = bpy.data.objects.new("head", mesh)
    bpy.context.scene.collection.objects.link(head)


# Disk area light at location that points at target.
def area_light(name, location, target, size, energy, colour=(1, 1, 1)):
    light = bpy.data.lights.new(name, "AREA")
    light.shape, light.size, light.energy, light.color = "DISK", size, energy, colour
    light_object = bpy.data.objects.new(name, light)
    light_object.location = Vector(location)
    light_object.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(light_object)


# White world, then the key, fill and rim lights, placed once from the camera frame of one view.
def world_and_lights(camera_to_world, center, extent) -> None:
    world = bpy.data.worlds.new("w")
    bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (1, 1, 1, 1)
    background.inputs["Strength"].default_value = WORLD_STRENGTH
    right, up, forward = camera_to_world[:3, 0], camera_to_world[:3, 1], -camera_to_world[:3, 2]
    k, e, s = extent * 2.5, extent, LIGHT_STRENGTH
    c = np.asarray(center)
    key = c + k * (-1.2 * right + 1.6 * up - 1.4 * forward) / np.linalg.norm([1.2, 1.6, 1.4])
    fill = c + k * (1.6 * right + 0.6 * up - 0.9 * forward) / np.linalg.norm([1.6, 0.6, 0.9])
    rim = c + k * (0.4 * right + 1.4 * up + 1.8 * forward) / np.linalg.norm([0.4, 1.4, 1.8])
    area_light("key", key, c, 2.0 * e, 900 * s * e * e)
    area_light("fill", fill, c, 3.0 * e, 250 * s * e * e, (0.92, 0.95, 1.0))
    area_light("rim", rim, c, 1.5 * e, 700 * s * e * e, (1.0, 0.95, 0.9))


# Cycles on the OptiX GPUs with a fixed seed and no adaptive sampling or denoising; AgX, 8-bit RGBA PNG.
def setup_render(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == "OPTIX"
    gpus = [device.name for device in preferences.devices if device.use]
    print(f"Cycles devices: {', '.join(gpus) if gpus else 'CPU (no OptiX GPU)'}", flush=True)
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.cycles.max_bounces = 16
    scene.cycles.glossy_bounces = 16
    scene.cycles.transmission_bounces = 16
    scene.cycles_curves.shape = "THICK"
    scene.cycles_curves.subdivisions = 2
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = EXPOSURE
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100


# Split, camera-to-world matrix and horizontal field of view of each view of the scene folder.
def read_views(scene: Path) -> dict:
    views = {}
    for split in ("train", "test"):
        transforms = json.loads((scene / f"transforms_{split}.json").read_text())
        for frame in transforms["frames"]:
            views[Path(frame["file_path"]).name] = (
                split, np.array(frame["transform_matrix"], np.float64), float(transforms["camera_angle_x"]))
    return views


# Render the views of the scene folder to <scene>/<split>/<view>.png.
def main() -> None:
    parser = argparse.ArgumentParser(description="Render the images of a hair scene folder with Blender Cycles")
    parser.add_argument("--scene", type=Path, required=True, help="scene folder of tools/hair/make_scene.py")
    parser.add_argument("--melanin", type=float, default=0.75, help="melanin of the hair")
    parser.add_argument("--redness", type=float, default=0.25, help="melanin redness of the hair")
    parser.add_argument("--samples", type=int, default=2048, help="Cycles samples per pixel")
    parser.add_argument("--light_view", default="r_023", help="view whose camera frame places the lights")
    parser.add_argument("--views", default="", help="comma-separated view names; empty = all views")
    options = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    clear()
    views = read_views(options.scene)
    names = [name for name in options.views.split(",") if name] or sorted(views)
    setup_render(options.samples)
    vertices = build_strands(load_torch_file(options.scene / "strands_gt.pt"),
                             hair_material(options.melanin, options.redness))
    build_head(options.scene / "head_normalized.obj", head_material())
    low, high = np.quantile(vertices, 0.01, 0), np.quantile(vertices, 0.99, 0)
    world_and_lights(views[options.light_view][1], (low + high) / 2, float(np.linalg.norm(high - low) / 2))
    camera_data = bpy.data.cameras.new("cam")
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.clip_start, camera_data.clip_end = 0.01, 100
    camera = bpy.data.objects.new("cam", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    for name in names:
        split, camera_to_world, fovx = views[name]
        camera_data.angle_x = fovx
        camera.matrix_world = Matrix(camera_to_world.tolist())
        (options.scene / split).mkdir(exist_ok=True)
        bpy.context.scene.render.filepath = str(options.scene / split / f"{name}.png")
        start = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"rendered {split}/{name}.png in {time.time() - start:.1f} s", flush=True)


main()
