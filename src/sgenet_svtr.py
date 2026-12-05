"""SVTR-Tiny, the text reader SGENet runs at inference (its "position prior"), for speed tests (route 2).

SGENet (ICASSP 2024, github.com/SijieLiu518/SGENet) builds it with PaddleOCR2Pytorch's TextRecognizer from
configs/rec/rec_svtr/rec_svtr_tiny_6local_6global_stn_en.yml, but its repository leaves that code out
(its issues #3, #8 and #10). Here the same four parts are built from PaddleOCR2Pytorch
(github.com/frotms/PaddleOCR2Pytorch, Apache-2.0, cloned at run time, not copied here) with that config:
STN_ON (TPS rectifier, runs at inference) -> SVTRNet -> reshape -> CTC head, 37 classes (blank, 0-9, a-z).
Weights are random: only speed and size are measured with it.

SGENet's alignment module also takes an `attn_map` from SVTR. The code that makes it was never released
(issue #10, unanswered). Its shape is fixed by the alignment code: (N, 25 characters, 256 positions of the
8 x 32 feature map). Here it is a uniform map that costs no time. The real map is a by-product of SVTR's own
attention, so SGENet's measured time can only be slightly too low, never too high.
"""
import os
import sys

import torch
import torch.nn as nn
import yaml

SVTR_CONFIG = os.path.join('configs', 'rec', 'rec_svtr', 'rec_svtr_tiny_6local_6global_stn_en.yml')
PADDLEOCR_COMMIT = 'c05307fbd61e575d55f0fef0334026c7536aec76'  # the commit checked on 2026-12-05
NUM_CLASSES = 37  # CTC blank + 36 characters (PaddleOCR's English dictionary, character_type: en)
TEXT_LENGTH = 25  # out_char_num in the config
ATTN_POSITIONS = 8 * 32  # SGENet's alignment halves the 16 x 64 feature map

_paddleocr_dir = None


def use_paddleocr(paddleocr_dir):
    """Make PaddleOCR2Pytorch's `pytorchocr` package importable. Appended to sys.path, so it never hides our
    own modules (both projects have folders such as `tools`)."""
    global _paddleocr_dir
    paddleocr_dir = os.path.abspath(paddleocr_dir)
    if not os.path.isfile(os.path.join(paddleocr_dir, 'pytorchocr', 'modeling', 'backbones', 'rec_svtrnet.py')):
        raise FileNotFoundError(f'{paddleocr_dir} is not a PaddleOCR2Pytorch clone')
    if paddleocr_dir not in sys.path:
        sys.path.append(paddleocr_dir)
    _paddleocr_dir = paddleocr_dir
    return paddleocr_dir


def tensors_to_buffers(model):
    """PaddleOCR2Pytorch keeps some constant tensors as plain attributes (the TPS matrices, SVTR's
    local-attention masks), which .to(device) does not move: on a GPU the model then fails with a device
    mismatch. Register them as buffers so they follow the model. Returns their names."""
    moved = []
    for module_name, module in model.named_modules():
        for name, value in list(vars(module).items()):
            if isinstance(value, torch.Tensor) and not isinstance(value, nn.Parameter):
                delattr(module, name)
                module.register_buffer(name, value, persistent=False)
                moved.append(f'{module_name}.{name}' if module_name else name)
    return moved


def _settings(architecture, key):
    settings = dict(architecture[key])
    settings.pop('name')
    return settings


class SvtrTinyPrior(nn.Module):
    """SVTR-Tiny with SGENet's interface: forward(RGB image) returns (attn_map, text probabilities)."""

    def __init__(self):
        super().__init__()
        if _paddleocr_dir is None:
            raise RuntimeError('call sgenet_svtr.use_paddleocr(<PaddleOCR2Pytorch folder>) first')
        # Imported here: pytorchocr is only importable after use_paddleocr.
        from pytorchocr.modeling.backbones.rec_svtrnet import SVTRNet
        from pytorchocr.modeling.heads.rec_ctc_head import CTCHead
        from pytorchocr.modeling.necks.rnn import SequenceEncoder
        from pytorchocr.modeling.transforms.stn import STN_ON
        with open(os.path.join(_paddleocr_dir, SVTR_CONFIG)) as f:
            architecture = yaml.safe_load(f)['Architecture']
        self.transform = STN_ON(in_channels=3, **_settings(architecture, 'Transform'))
        self.backbone = SVTRNet(in_channels=3, **_settings(architecture, 'Backbone'))
        self.neck = SequenceEncoder(in_channels=self.backbone.out_channels, **_settings(architecture, 'Neck'))
        self.head = CTCHead(in_channels=self.neck.out_channels, out_channels=NUM_CLASSES,
                            **_settings(architecture, 'Head'))
        self.moved_to_buffers = tensors_to_buffers(self)

    def forward(self, x):
        text = self.head(self.neck(self.backbone(self.transform(x))))  # (N, 25, 37); softmax in eval mode
        attn_map = text.new_full((text.shape[0], text.shape[1], ATTN_POSITIONS), 1.0 / ATTN_POSITIONS)
        return attn_map, text


def load_svtrnet(parser=None):
    """Stands in for SGENet's model/PaddleOCR2Pytorch/load_svtrnet.py (same name and use, random weights)."""
    return SvtrTinyPrior()
