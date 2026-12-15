"""Reduce V3's convolution workspace while preserving the full context of each output."""
import torch
from torch import nn
from torch.nn import functional as F


def _positive_integer(value):
    return type(value) is int and value > 0


def slab_conv3d(x, weight, bias, planes=2, rows=None):
    if x.ndim != 5 or tuple(weight.shape[2:]) != (3, 3, 3):
        raise ValueError("Expected a 5D input and a 3×3×3 convolution kernel.")
    if not _positive_integer(planes) or (rows is not None and not _positive_integer(rows)):
        raise ValueError("Each tile dimension must be a positive integer.")
    batch, _, depth, height, width = x.shape
    output = x.new_empty((batch, weight.shape[0], depth, height, width))
    if rows is None:
        padded = F.pad(x, (0, 0, 0, 0, 1, 1))
        for start in range(0, depth, planes):
            stop = min(start + planes, depth)
            output[:, :, start:stop] = F.conv3d(
                padded[:, :, start:stop + 2], weight, bias, padding=(0, 1, 1))
        return output

    for z in range(0, depth, planes):
        end_z = min(z + planes, depth)
        z_slice = slice(max(0, z - 1), min(depth, end_z + 1))
        for y in range(0, height, rows):
            end_y = min(y + rows, height)
            y_slice = slice(max(0, y - 1), min(height, end_y + 1))
            # Interior tile boundaries use their measured neighbors. Only image edges get zeros.
            padding = (0, 0, int(y == 0), int(end_y == height), int(z == 0), int(end_z == depth))
            local = F.pad(x[:, :, z_slice, y_slice], padding)
            output[:, :, z:end_z, y:end_y] = F.conv3d(local, weight, bias, padding=(0, 0, 1))
    return output


class SlabConv(nn.Module):
    def __init__(self, conv, planes, rows=None):
        super().__init__()
        if not (isinstance(conv, nn.Conv3d) and conv.kernel_size == (3, 3, 3)
                and conv.padding == conv.stride == conv.dilation == (1, 1, 1)
                and conv.groups == 1 and conv.padding_mode == "zeros"):
            raise ValueError("The loaded reader does not have the expected V3 depth convolution.")
        self.weight = conv.weight
        self.bias = conv.bias
        self.planes = planes
        self.rows = rows

    def forward(self, x):
        return slab_conv3d(x, self.weight, self.bias, self.planes, self.rows)


def use_depth_slabs(reader, planes=2, rows=None):
    """Set row count to 64 for the lowest peak measured on the tested Apple CPU."""
    if not _positive_integer(planes) or (rows is not None and not _positive_integer(rows)):
        raise ValueError("Each tile dimension must be a positive integer.")
    layers = reader.depth_fusion.features
    replacements = {}
    for index in (0, 3):
        if not isinstance(layers[index], SlabConv):
            replacements[index] = SlabConv(layers[index], planes, rows)
    for index in (0, 3):
        if index in replacements:
            layers[index] = replacements[index]
        else:
            layers[index].planes = planes
            layers[index].rows = rows
    return reader
