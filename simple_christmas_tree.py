from conv_modules import *


class christmas_tree_Net(nn.Module):
    def __init__(self):
        super(christmas_tree_Net, self).__init__()
        self.block1 = nn.Sequential(
            basic_conv(3, 16), # 16x32x32 RF= 3
            basic_conv(16, 32), # 32x32x32 RF= 5
            basic_conv_stride_2(32, 64), # 64x16x16 RF= 9
            pointwise_conv(64, 16), # 16x16x16 RF= 9
        )
        self.block2 = nn.Sequential(
            basic_conv(16,32), # 32x16x16 RF= 13
            basic_conv(32, 64), # 64x16x16 RF= 17   
            basic_conv_stride_2(64, 128), # 128x8x8 RF= 25
            pointwise_conv(128, 32), # 32x8x8 RF= 25
        )
        self.block3 = nn.Sequential(
            DepthwiseSeparableConv(32, 64), # 64x8x8 RF= 33
            DepthwiseSeparableConv(64, 128 ), # 128x8x8 RF= 41
            dilated_conv(128, 256), # 256x4x4 RF= 57
            pointwise_conv(256, 64), # 64x4x4 RF= 57
        )
        self.block4 = nn.Sequential(
            DepthwiseSeparableConv(64, 128), # 128x4x4 RF= 73
            DepthwiseSeparableConv(128, 256 ), # 256x4x4 RF= 89
            dilated_conv(256, 512), # 512x4x4 RF= 121
            pointwise_conv(512, 64), # 64x4x4 RF= 121
        )
        self.final_conv = pointwise_conv(64, 10) # 10x4x4 RF= 121
        self.gap = gap() 
        

    def forward(self, x):
        x_block_1 = self.block1(x) # 16x16x16
        x_block_2 = self.block2(x_block_1) # 32x8x8
        x_block_3 = self.block3(x_block_2) # 64x4x4
        x_block_4 = self.block4(x_block_3) # 64x4x4
        x_final = self.final_conv(x_block_4)
        x_gap = self.gap(x_final).view(x_final.size(0), -1)
        
        return x_gap 



