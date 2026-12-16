from .base import Intervention
from .pai import PAI
from .vcd import VCD
from .vti import VTI

METHODS = {'baseline': Intervention, 'pai': PAI, 'vti': VTI, 'vcd': VCD}


def build(name, vlm, cfg):
    return METHODS[name](vlm, cfg.get(name, {}), cfg['seed'])
