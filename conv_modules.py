from __future__ import print_function
from pyclbr import Class
import torch
import torch.nn as nn
import torch.nn.functional as F

class basic_conv(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(basic_conv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))

class basic_conv_stride_2(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=2):
        super(basic_conv_stride_2, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False, stride=stride)
        self.bn = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))

class DepthwiseSeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            padding=padding, groups=in_channels, bias=False, stride=stride
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return F.relu(self.bn(x))
        # return F.relu(x)

class dilated_conv(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=2, dilation=2, stride=2):
        super(dilated_conv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, dilation=dilation, bias=False, stride=stride)
        self.bn = nn.BatchNorm2d(out_channels)  
    def forward(self, x):
        x = self.conv(x)
        return F.relu(self.bn(x))
        

class pointwise_conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, padding=0):
        super(pointwise_conv, self).__init__()
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        x= self.pointwise(x)
        return F.relu(self.bn(x))

class maxpool(nn.Module):
    def __init__(self, kernel_size=2, stride=2):
        super(maxpool, self).__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride)
    def forward(self, x):
        return self.maxpool(x)

class avgpool(nn.Module):
    def __init__(self, kernel_size=2, stride=2):
        super(avgpool, self).__init__()
        self.avgpool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
    def forward(self, x):
        return self.avgpool(x)

class gap(nn.Module):
    def __init__(self):
        super(gap, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        return self.gap(x)

