# From Gaussian Haircut, src/preprocessing/calc_orientation_maps.py (CC BY-NC-SA 4.0); see LICENSE_GaussianHaircut.md
import numpy as np
from skimage.filters import gabor_kernel
from skimage.filters import difference_of_gaussians
import math
import torch
from torch import nn
from torch.nn import functional as F


def rgb2gray(rgb):
    r, g, b = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    return gray


def generate_gabor_filters(num_frequencies, num_filters, num_sigmas_x, num_sigmas_y, num_offsets):
    thetas = np.linspace(0, math.pi * (num_filters - 1) / num_filters, num_filters)
    offsets = np.linspace(0, math.pi * (num_offsets - 1) / num_offsets, num_offsets)
    sigmas_x = [1.8] if num_sigmas_x == 1 else 2**np.arange(num_sigmas_x)
    sigmas_y = [2.4] if num_sigmas_y == 1 else 2**np.arange(num_sigmas_y)
    frequencies = [0.23] if num_frequencies == 1 else 2.0**(-np.arange(num_frequencies))
    weight_list = []
    kernel_size = 0
    for theta in thetas:
        for sigma_x in sigmas_x:
            for sigma_y in sigmas_y:
                for offset in offsets:
                    for frequency in frequencies:
                        weight = np.real(gabor_kernel(frequency=frequency, theta=math.pi - theta, sigma_x=sigma_x, sigma_y=sigma_y, offset=offset))
                        kernel_size = max(max(weight.shape[0], weight.shape[1]), kernel_size)
                        weight_list.append(weight)
    kernel_size += 1 - (kernel_size % 2)
    weight = np.zeros((num_filters * num_sigmas_x * num_sigmas_y * num_offsets * num_frequencies, kernel_size, kernel_size))
    for i in range(weight.shape[0]):
        kernel_size_i = weight_list[i].shape[:2]
        pad_y = (kernel_size - kernel_size_i[0]) // 2
        pad_x = (kernel_size - kernel_size_i[1]) // 2
        weight[i, pad_y : pad_y + kernel_size_i[0], pad_x : pad_x + kernel_size_i[1]] = weight_list[i]
    kernel = nn.Conv2d(1, len(thetas) * len(sigmas_x) * len(sigmas_y) * len(offsets), kernel_size=kernel_size, bias=False)
    kernel.weight.data = torch.from_numpy(weight[:, None, :, :]).float().cuda()

    return kernel, thetas


def calc_orients(img, dog_low, dog_high, num_frequencies, num_filters, num_sigmas_x, num_sigmas_y, num_offsets, patch_size):
    H, W = img.shape[:2]
    gray_img = rgb2gray(img)
    filtered_image = difference_of_gaussians(gray_img, dog_low, dog_high)
    filtered_image_cuda = torch.from_numpy(filtered_image).float().cuda()

    kernel, thetas = generate_gabor_filters(num_frequencies, num_filters, num_sigmas_x, num_sigmas_y, num_offsets)
    assert kernel.kernel_size[0] == kernel.kernel_size[1]
    padding = kernel.kernel_size[0] // 2
    filtered_image_cuda_padded = F.pad(filtered_image_cuda, (padding, padding, padding, padding))
    thetas_cuda = torch.from_numpy(thetas).float().cuda()

    orients_deg = torch.zeros(H, W).long()
    orients_var = torch.zeros(H, W)
    
    i_grid, j_grid = torch.meshgrid(*[torch.arange(patch_size)]*2)

    with torch.no_grad():
        for i in range(0, H, patch_size):
            for j in range(0, W, patch_size):
                input_patch = filtered_image_cuda_padded[i : i + patch_size + 2 * padding, j : j + patch_size + 2 * padding]
                input_patch_height, input_patch_width = input_patch.shape
                output_patch_height = input_patch_height - 2 * padding
                output_patch_width = input_patch_width - 2 * padding
                gabor_filtered_patch = kernel(input_patch[None, None])
                F_patch = gabor_filtered_patch.abs().view(num_filters, num_sigmas_x * num_sigmas_y * num_offsets * num_frequencies, output_patch_height, output_patch_width)
                F_patch_norm = F.normalize(F_patch, p=1.0, dim=0)
                orients_deg_patch = F_patch.argmax(0) # [num_sigmas_x * num_sigmas_y * num_offsets * num_frequencies, output_patch_height, output_patch_width]
                orients_rad_patch = orients_deg_patch / num_filters * math.pi
                dists = torch.minimum((orients_rad_patch[None] - thetas_cuda[:, None, None, None]).abs(),
                                    torch.minimum((orients_rad_patch[None] - thetas_cuda[:, None, None, None] - math.pi).abs(),
                                                  (orients_rad_patch[None] - thetas_cuda[:, None, None, None] + math.pi).abs()))
                orients_var_patch = (dists**2 * F_patch_norm).sum(0)
                
                # Select the filter output with the minimum variance
                idx_patch = orients_var_patch.argmin(0).reshape(-1)
                i_grid_patch = i_grid[:output_patch_height, :output_patch_width].reshape(-1)
                j_grid_patch = j_grid[:output_patch_height, :output_patch_width].reshape(-1)
                orients_deg[i : i + patch_size, j : j + patch_size] = orients_deg_patch[idx_patch, i_grid_patch, j_grid_patch].view(output_patch_height, output_patch_width).cpu()
                orients_var[i : i + patch_size, j : j + patch_size] = orients_var_patch[idx_patch, i_grid_patch, j_grid_patch].view(output_patch_height, output_patch_width).cpu()
    
    orients_deg = orients_deg.numpy()
    orients_var = orients_var.numpy()

    return orients_deg, orients_var, filtered_image
