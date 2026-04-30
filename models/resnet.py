from typing import Any, Callable, Optional, Union

from torch import Tensor, nn
from torch.ao.nn.quantized import FloatFunctional
from torch.quantization import fuse_modules
from torchvision.models._api import WeightsEnum
from torchvision.models._utils import _ovewrite_named_param
from torchvision.models.resnet import (
    ResNet,
    ResNet18_Weights,
    ResNet50_Weights,
    conv1x1,
    conv3x3,
)


class QuantizableBasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.relu2 = nn.ReLU(inplace=False)
        self.downsample = downsample
        self.stride = stride
        self.quantized = False
        self.ff = FloatFunctional()

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.ff.add(out, identity)
        out = self.relu2(out)

        return out

    def _fuse_modules(self):
        modules_to_fuse = [["conv1", "bn1", "relu1"], ["conv2", "bn2"]]
        fuse_modules(self, modules_to_fuse, inplace=True)
        if self.downsample is not None:
            fuse_modules(self.downsample, ["0", "1"], inplace=True)


class QuantizableBottleneck(nn.Module):
    # Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
    # while original implementation places the stride at the first 1x1 convolution(self.conv1)
    # according to "Deep residual learning for image recognition" https://arxiv.org/abs/1512.03385.
    # This variant is also known as ResNet V1.5 and improves accuracy according to
    # https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.relu1 = nn.ReLU(inplace=False)

        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.relu2 = nn.ReLU(inplace=False)

        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu3 = nn.ReLU(inplace=False)

        self.downsample = downsample
        self.stride = stride
        self.ff = FloatFunctional()
        self.quantized = False

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.ff.add(out, identity)
        out = self.relu3(out)

        return out

    def _fuse_modules(self):
        modules_to_fuse = [
            ["conv1", "bn1", "relu1"],
            ["conv2", "bn2", "relu2"],
            ["conv3", "bn3"],
        ]
        fuse_modules(self, modules_to_fuse, inplace=True)
        if self.downsample is not None:
            fuse_modules(self.downsample, ["0", "1"], inplace=True)


class QuantizableResnet(ResNet):
    def __init__(self, *args, **kwargs):
        super(QuantizableResnet, self).__init__(*args, **kwargs)

    def fuse_all_modules(self):
        fuse_modules(self, ["conv1", "bn1", "relu"], inplace=True)
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for idx, block in layer._modules.items():
                block._fuse_modules()


def _quantizable_resnet(
    block: type[Union[QuantizableBasicBlock, QuantizableBottleneck]],
    layers: list[int],
    weights: Optional[WeightsEnum],
    progress: bool,
    **kwargs: Any,
) -> QuantizableResnet:
    if weights is not None:
        _ovewrite_named_param(kwargs, "num_classes", len(weights.meta["categories"]))

    model = QuantizableResnet(block, layers, **kwargs)

    if weights is not None:
        model.load_state_dict(
            weights.get_state_dict(progress=progress, check_hash=True)
        )

    return model


def quantizable_resnet50(
    *, weights: Optional[ResNet50_Weights] = None, progress: bool = True, **kwargs: Any
) -> ResNet:
    weights = ResNet50_Weights.verify(weights)

    return _quantizable_resnet(
        QuantizableBottleneck, [3, 4, 6, 3], weights, progress, **kwargs
    )


def quantizable_resnet18(
    *, weights: Optional[ResNet50_Weights] = None, progress: bool = True, **kwargs: Any
) -> ResNet:
    weights = ResNet18_Weights.verify(weights)

    return _quantizable_resnet(
        QuantizableBasicBlock, [2, 2, 2, 2], weights, progress, **kwargs
    )
