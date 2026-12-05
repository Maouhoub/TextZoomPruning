"""SGENet (ICASSP 2024, github.com/SijieLiu518/SGENet) with our TSRN's interface, for speed tests (route 2).

SGENet's repository has no licence file, so its code is not copied into this repository. `prepare` copies
the two files that hold its network (model/sgenet.py and model/Position_aware_module.py) from a clone, at
run time, into a package of its own, and changes only their import lines:
- every other module they import is identical to LEMMA's (checked on 2026-12-05 at the commits below),
  so the copies in lemma_net/ are used;
- SVTR-Tiny, the reader SGENet runs at inference, comes from sgenet_svtr.py, because SGENet's repository
  leaves that code out.

Settings as in SGENet's run.sh (`python main.py --srb 2`): 2 SR blocks, mask channel, no STN.
"""
import copy
import importlib
import os
import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict

import lemma_teacher
import sgenet_svtr

SGENET_COMMIT = 'adcf3b29d8685741a9c0068f735544f7f74ac2de'  # the commit checked on 2026-12-05
PACKAGE = 'sgenet_runtime'
SR_BLOCKS = 2

# file in SGENet's model/ folder: [(import line in SGENet, import line used here)], each line found once.
REWRITES = {
    'sgenet.py': [
        ('from model.Position_aware_module import Visual_Semantic_Alignment',
         'from .Position_aware_module import Visual_Semantic_Alignment'),
        ('from .tps_spatial_transformer import TPSSpatialTransformer',
         'from lemma_net.tps_spatial_transformer import TPSSpatialTransformer'),
        ('from .stn_head import STNHead', 'from lemma_net.stn_head import STNHead'),
        ('from model.PaddleOCR2Pytorch.load_svtrnet import load_svtrnet', 'from sgenet_svtr import load_svtrnet'),
    ],
    'Position_aware_module.py': [
        ('from model.transformer import (', 'from lemma_net.transformer import ('),
        ('from setup import CharsetMapper', 'from lemma_net.charset import CharsetMapper'),
        ('from model.attention import *', 'from lemma_net.attention import *'),
        ('from model.backbone import ResTranformer', 'from lemma_net.backbone import ResTranformer'),
        ('from model.resnet import resnet45', 'from lemma_net.resnet import resnet45'),
    ],
}


def git_commit(folder):
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=folder, capture_output=True, text=True)
    return result.stdout.strip() or None


def prepare(sgenet_dir, paddleocr_dir, work_dir):
    """Make SGENet buildable: its network files copied into <work_dir>/sgenet_runtime with our import lines,
    and PaddleOCR2Pytorch importable. Returns the commits of both clones."""
    target = os.path.join(os.path.abspath(work_dir), PACKAGE)
    os.makedirs(target, exist_ok=True)
    for name, rewrites in REWRITES.items():
        with open(os.path.join(sgenet_dir, 'model', name), encoding='utf-8') as f:
            text = f.read()
        for old, new in rewrites:
            count = text.count(old)
            if count != 1:
                raise RuntimeError(f'SGENet model/{name}: expected the line {old!r} once, found it {count} times '
                                   f'(commit {SGENET_COMMIT[:7]} is the one checked)')
            text = text.replace(old, new)
        with open(os.path.join(target, name), 'w', encoding='utf-8') as f:
            f.write(text)
    with open(os.path.join(target, '__init__.py'), 'w', encoding='utf-8') as f:
        f.write('"""SGENet\'s network, copied at run time by sgenet_net.prepare (import lines changed only)."""\n')
    if os.path.dirname(target) not in sys.path:
        sys.path.append(os.path.dirname(target))
    sgenet_svtr.use_paddleocr(paddleocr_dir)
    commits = {'sgenet': git_commit(sgenet_dir), 'paddleocr2pytorch': git_commit(paddleocr_dir)}
    for name, commit, checked in (('SGENet', commits['sgenet'], SGENET_COMMIT),
                                  ('PaddleOCR2Pytorch', commits['paddleocr2pytorch'], sgenet_svtr.PADDLEOCR_COMMIT)):
        if commit != checked:
            print(f'   note: {name} is at {commit}, not the checked commit {checked}')
    return commits


def guidance_config():
    """The only settings SGENet's alignment module reads: text length and character set (36 characters, as in
    LEMMA, on which SGENet is built)."""
    return EasyDict({'PositionAware': {'dataset_max_length': 25, 'dataset_charset_path': lemma_teacher.CHARSET}})


class SGENetSR(nn.Module):
    """SGENet with our TSRN's interface: forward(LR image, 4 channels) returns only the SR image."""

    def __init__(self, srb_nums=SR_BLOCKS):
        super().__init__()
        sgenet = importlib.import_module(f'{PACKAGE}.sgenet')  # after prepare()
        self.net = sgenet.SGENet(scale_factor=2, width=128, height=32, STN=False, mask=True, srb_nums=srb_nums,
                                 cfg=guidance_config(), parser=None)
        sgenet_svtr.tensors_to_buffers(self.net)

    def forward(self, x):
        return self.net(x)[0]


def reader_input(x):
    """The reader's input, as in SGENet.forward: the RGB channels upscaled x2 (bicubic)."""
    return F.interpolate(x.clone()[:, :3, :, :].detach(), scale_factor=2, mode='bicubic', align_corners=True)


class ReaderOnly(nn.Module):
    """SGENet up to its reader's output (SVTR-Tiny's text probabilities). Shares the model's layers."""

    def __init__(self, model):
        super().__init__()
        self.net = model.net

    def forward(self, x):
        return self.net.position_prior(reader_input(x))[1]


class GuidanceOnly(nn.Module):
    """SGENet up to its guidance map (64 x 16 x 64): reader, first convolution and alignment module."""

    def __init__(self, model):
        super().__init__()
        self.net = model.net

    def forward(self, x):
        attn_map, text = self.net.position_prior(reader_input(x))
        guidance, _ = self.net.guidanceGen({'attn_map': attn_map, 'text_logits': text}, self.net.block1(x))
        return guidance


def sr_blocks(net):
    return [getattr(net, f'block{index}') for index in net.block_range]


def without_grus(model):
    """A copy whose SR blocks have identities in place of their two GRUs: the most that removing the GRUs could
    give, as if what replaces them cost nothing."""
    cut = copy.deepcopy(model)
    for block in sr_blocks(cut.net):
        block.gru1 = nn.Identity()
        block.gru2 = nn.Identity()
    return cut


class _NoReader(nn.Module):
    def forward(self, x):
        return None, None


class _ZeroGuidance(nn.Module):
    def forward(self, highlevel, image_feature):
        return torch.zeros_like(image_feature), None


def without_guidance(model):
    """A copy with no reader and a zero guidance map: the most that removing the guidance branch could give."""
    cut = copy.deepcopy(model)
    cut.net.position_prior = _NoReader()
    cut.net.guidanceGen = _ZeroGuidance()
    return cut
