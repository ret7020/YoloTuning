import torch
import torch.nn as nn
from thop import profile
from ultralytics import YOLO
from ultralytics.nn.modules import DSConv
from ultralytics.nn.modules.block import DSBottleneck, DSC3k, DSC3k2


def dsconv_flops_counter_hook(module, input, output):
    x = input[0]  # input tensor
    Cin = module.dw.in_channels
    Cout = module.pw.out_channels
    Hout, Wout = output.shape[2], output.shape[3]
    k = module.dw.kernel_size[0]

    macs_dw = Hout * Wout * Cin * (k * k)
    macs_pw = Hout * Wout * Cin * Cout
    module.__flops__ = 2 * (macs_dw + macs_pw)

def dsbottleneck_flops_counter_hook(module, input, output):
    flops = 0
    for m in [module.cv1, module.cv2]:
        x = input[0]
        Cin = m.dw.in_channels
        Cout = m.pw.out_channels
        Hout, Wout = output.shape[2], output.shape[3]
        k = m.dw.kernel_size[0]
        macs_dw = Hout * Wout * Cin * (k * k)
        macs_pw = Hout * Wout * Cin * Cout
        flops += 2 * (macs_dw + macs_pw)
    module.__flops__ = flops

def dsc3k_flops_counter_hook(module, input, output):
    module.__flops__ = sum(getattr(m, "__flops__", 0) for m in module.modules())


config_name = "ds_cfg_all.yaml"
model = YOLO(config_name)
print(model.info())
model = model.model
dummy = torch.randn(1, 3, 640, 640)

flops, params = profile(model, inputs=(dummy,),
                        custom_ops={DSConv: dsconv_flops_counter_hook, 
                                    DSBottleneck: dsbottleneck_flops_counter_hook,
                                    DSC3k: dsc3k_flops_counter_hook,
                                    DSC3k2: dsc3k_flops_counter_hook})

print(f"Config: {config_name}:")
print(f"FLOPs: {flops/1e9:.3f} GFLOPs")
print(f"MACs: {flops/2/1e9:.3f} GMACs")
