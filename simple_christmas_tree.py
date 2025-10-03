from conv_modules import *


class christmas_tree_Net(nn.Module):
    def __init__(self):
        super(christmas_tree_Net, self).__init__()
        self.block1 = nn.Sequential(
            basic_conv(3, 16), # 16x32x32 RF= 3
            basic_conv(16, 32), # 32x32x32 RF= 5
            pointwise_conv(32, 16), # 16x32x32 RF= 5
            # basic_conv_stride_2(16, 16), # 64x16x16 RF= 9
            # 16x16x16 RF= 5
        )
        self.block2 = nn.Sequential(
            basic_conv(16,32), # 32x32x32 RF= 7
            basic_conv(32, 64), # 64x32x32 RF= 9   
            pointwise_conv(64, 32), # 32x32x32 RF= 9
            basic_conv_stride_2(32, 32), # 32x16x16 RF= 11
             # 32x16x16 RF= 11
        )
        self.block3 = nn.Sequential(
            DepthwiseSeparableConv(32, 64), # 64x16x16 RF= 15
            DepthwiseSeparableConv(64, 128 ), # 128x16x16 RF= 19
            pointwise_conv(128, 64), # 64x16x16 RF= 19
            dilated_conv(64, 64), # 64x8x8 RF= 27
            # 64x4x4 RF= 27
        )
        self.block4 = nn.Sequential(
            DepthwiseSeparableConv(64, 128), # 128x8x8 RF= 35
            DepthwiseSeparableConv(128, 256 ), # 256x8x8 RF= 43
            pointwise_conv(256, 64), # 64x8x8 RF= 43
            # dilated_conv(64, 64), # 64x4x4 RF= 55
            # 64x4x4 RF= 43
        )
        self.final_conv = pointwise_conv(64, 10) # 10x4x4 RF= 43
        self.gap = gap() 
        

    def forward(self, x):
        x_block_1 = self.block1(x) # 16x16x16 RF= 5
        x_block_2 = self.block2(x_block_1) # 32x16x16 RF= 11    
        x_block_3 = self.block3(x_block_2) # 64x4x4 RF= 27
        x_block_4 = self.block4(x_block_3) # 64x4x4 RF= 43
        x_final = self.final_conv(x_block_4)
        x_gap = self.gap(x_final).view(x_final.size(0), -1)
        
        return x_gap 



