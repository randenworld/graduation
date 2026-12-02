import torch
import torch.nn as nn
import torch.nn.functional as F
from config import CHANNEL,INPUT

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, y_pred, y_true):
        y_pred = torch.sigmoid(y_pred)  # 確保輸出值在 0-1 之間
        y_true = y_true.float()  # 確保標籤是浮點數

        intersection = torch.sum(y_pred * y_true)
        dice = (2. * intersection + self.smooth) / (torch.sum(y_pred) + torch.sum(y_true) + self.smooth)
        return 1 - dice  # 因為 Loss = 1 - Dice 係數


class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super(CombinedLoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss(weight=torch.Tensor([0.004,0.996]))  # 假設有兩個類別，並且給予類別權重
        self.dice_loss = DiceLoss()
        self.alpha = alpha  # 調整交叉熵與 Dice Loss 的比重

    def forward(self, y_pred, y_true):
        if self.alpha == 0:
            return self.dice_loss(y_pred, y_true)
        elif self.alpha == 1:
            return self.ce_loss(y_pred, y_true)
        else:
            return self.alpha * self.ce_loss(y_pred, y_true) + (1 - self.alpha) * self.dice_loss(y_pred, y_true)

class UNet2_5D(nn.Module):
    def __init__(self):
        super(UNet2_5D, self).__init__()

        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                # nn.Dropout2d(p=0.2),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                # nn.Dropout2d(p=0.2)
            )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder1 = conv_block(INPUT, CHANNEL)
        self.encoder2 = conv_block(CHANNEL, CHANNEL*2)
        self.encoder3 = conv_block(CHANNEL*2, CHANNEL*4)
        self.encoder4 = conv_block(CHANNEL*4, CHANNEL*8)

        self.bridge = conv_block(CHANNEL*8, CHANNEL*16)

        self.upconv6 = nn.ConvTranspose2d(CHANNEL*16, CHANNEL*8, kernel_size=2, stride=2)
        self.decoder6 = conv_block(CHANNEL*16, CHANNEL*8)

        self.upconv7 = nn.ConvTranspose2d(CHANNEL*8, CHANNEL*4, kernel_size=2, stride=2)
        self.decoder7 = conv_block(CHANNEL*8, CHANNEL*4)

        self.upconv8 = nn.ConvTranspose2d(CHANNEL*4, CHANNEL*2, kernel_size=2, stride=2)
        self.decoder8 = conv_block(CHANNEL*4, CHANNEL*2)

        self.upconv9 = nn.ConvTranspose2d(CHANNEL*2, CHANNEL, kernel_size=2, stride=2)
        self.decoder9 = conv_block(CHANNEL*2, CHANNEL)

        self.final_conv = nn.Conv2d(CHANNEL, 1, kernel_size=1)
    
    def forward(self, x):
        c1 = self.encoder1(x)
        p1 = self.pool(c1)

        c2 = self.encoder2(p1)
        p2 = self.pool(c2)

        c3 = self.encoder3(p2)
        p3 = self.pool(c3)

        c4 = self.encoder4(p3)
        p4 = self.pool(c4)

        c5 = self.bridge(p4)

        u6 = self.upconv6(c5)
        u6 = torch.cat([u6, c4], dim=1)
        c6 = self.decoder6(u6)

        u7 = self.upconv7(c6)
        u7 = torch.cat([u7, c3], dim=1)
        c7 = self.decoder7(u7)

        u8 = self.upconv8(c7)
        u8 = torch.cat([u8, c2], dim=1)
        c8 = self.decoder8(u8)

        u9 = self.upconv9(c8)
        u9 = torch.cat([u9, c1], dim=1)
        c9 = self.decoder9(u9)

        out = torch.sigmoid(self.final_conv(c9))
        return out

class Conv2DBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bottleneck=False, use_dropout=False, dropout_p=0.2) -> None:
        super(Conv2DBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels // 2)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout2d(p=dropout_p) if use_dropout else nn.Identity()
        self.bottleneck = bottleneck
        if not bottleneck:
            self.pooling = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, input):
        res = self.relu(self.bn1(self.conv1(input)))
        res = self.dropout(res)
        res = self.relu(self.bn2(self.conv2(res)))
        res = self.dropout(res)
        if not self.bottleneck:
            out = self.pooling(res)
        else:
            out = res
        return out, res

class UpConv2DBlock(nn.Module):
    """
    The basic block for upsampling followed by double 3x3x3 convolutions in the synthesis path
    -- __init__()
    :param in_channels -> number of input channels
    :param out_channels -> number of residual connections' channels to be concatenated
    :param last_layer -> specifies the last output layer
    :param num_classes -> specifies the number of output channels for dispirate classes
    -- forward()
    :param input -> input Tensor
    :param residual -> residual connection to be concatenated with input
    :return -> Tensor
    """

    def __init__(self, in_channels, res_channels=0, last_layer=False, num_classes=None) -> None:
        super(UpConv2DBlock, self).__init__()
        assert (last_layer==False and num_classes==None) or (last_layer==True and num_classes!=None), 'Invalid arguments'
        self.upconv1 = nn.ConvTranspose2d(in_channels=in_channels, out_channels=in_channels, kernel_size=(2, 2), stride=2)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(num_features=in_channels//2)
        self.conv1 = nn.Conv2d(in_channels=in_channels+res_channels, out_channels=in_channels//2, kernel_size=(3,3), padding=(1,1))
        self.conv2 = nn.Conv2d(in_channels=in_channels//2, out_channels=in_channels//2, kernel_size=(3,3), padding=(1,1))
        self.last_layer = last_layer
        if last_layer:
            self.conv3 = nn.Conv2d(in_channels=in_channels//2, out_channels=num_classes, kernel_size=(1,1))
            
        
    def forward(self, input, residual=None):
        out = self.upconv1(input)
        if residual!=None: out = torch.cat((out, residual), 1)
        out = self.relu(self.bn(self.conv1(out)))
        out = self.relu(self.bn(self.conv2(out)))
        if self.last_layer: out = self.conv3(out)
        return out
    
class UNet2D(nn.Module):
    """
    The 3D UNet model
    -- __init__()
    :param in_channels -> number of input channels
    :param num_classes -> specifies the number of output channels or masks for different classes
    :param level_channels -> the number of channels at each level (count top-down)
    :param bottleneck_channel -> the number of bottleneck channels 
    :param device -> the device on which to run the model
    -- forward()
    :param input -> input Tensor
    :return -> Tensor
    """
    
    def __init__(self, in_channels, num_classes, level_channels=[CHANNEL, CHANNEL*2, CHANNEL*4], bottleneck_channel=CHANNEL*8,use_dropout=True) -> None:
        super(UNet2D, self).__init__()
        level_1_chnls, level_2_chnls, level_3_chnls = level_channels[0], level_channels[1], level_channels[2]
        self.a_block1 = Conv2DBlock(in_channels=in_channels, out_channels=level_1_chnls,use_dropout=use_dropout)
        self.a_block2 = Conv2DBlock(in_channels=level_1_chnls, out_channels=level_2_chnls,use_dropout=use_dropout)
        self.a_block3 = Conv2DBlock(in_channels=level_2_chnls, out_channels=level_3_chnls,use_dropout=use_dropout)
        self.bottleNeck = Conv2DBlock(in_channels=level_3_chnls, out_channels=bottleneck_channel, bottleneck= True)
        self.s_block3 = UpConv2DBlock(in_channels=bottleneck_channel, res_channels=level_3_chnls,)
        self.s_block2 = UpConv2DBlock(in_channels=level_3_chnls, res_channels=level_2_chnls,)
        self.s_block1 = UpConv2DBlock(in_channels=level_2_chnls, res_channels=level_1_chnls, num_classes=num_classes, last_layer=True)

    
    def forward(self, input):
        #Analysis path forward feed
        out, residual_level1 = self.a_block1(input)
        out, residual_level2 = self.a_block2(out)
        out, residual_level3 = self.a_block3(out)
        out, _ = self.bottleNeck(out)

        #Synthesis path forward feed
        out = self.s_block3(out, residual_level3)
        out = self.s_block2(out, residual_level2)
        out = self.s_block1(out, residual_level1)
        return out