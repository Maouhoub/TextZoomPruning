"""A cut-down LEMMA built from LEMMA's released weights (notebook section 25).

Section 24 picked B3_L0_w0.5: 3 of LEMMA's 5 SR blocks, no transformer layer in the vision backbone, and
ResNet45 at half width. This module builds that model from LEMMA's own weights:

- SR blocks: the kept blocks keep their weights, in order (LEMMA's blocks 2-6). By default blocks 4, 5, 6
  are kept: for TSRN, whose blocks are the same, the greedy choice by validation reading removed the first
  blocks (block2, then block3; section 18).
- ResNet45: channels are kept by the size of their batch-norm scale (|gamma|, network slimming, Liu et
  al. 2017). Channels joined by a residual sum (one stage's output) are kept or removed together, scored
  by the sum over the batch norms that write them; the middle channels of every block are scored by its
  first batch norm. Stage 5's 512 outputs (the interface to the rest of the reader) are all kept.
- Transformer: the first `layers` encoder layers are kept, their feed-forward units scored by the norm of
  their input row times the norm of their output column.
- Everything else (first layer, refine block, upsampler, the reader after the backbone, the alignment) is
  copied as released.
"""
import re

import torch
import torch.nn.functional as F

import check_lemma_reader as reader_checks
import lemma_backbone
import lemma_teacher
import tsrn_experiment as exp

BACKBONE = 'net.position_prior.vision.backbone.'
LEMMA_BLOCKS = (2, 3, 4, 5, 6)


def keep_largest(scores, keep):
    """Indices of the `keep` largest scores, in their original order."""
    return torch.sort(torch.topk(scores, keep).indices).values


def stage_batch_norms(resnet, stage):
    """The batch norms that write a stage's output channels (joined by the residual sums)."""
    layer = getattr(resnet, f'layer{stage}')
    norms = [block.bn2 for block in layer]
    if layer[0].downsample is not None:
        norms.append(layer[0].downsample[1])
    return norms


def gamma_score(norms):
    return sum(norm.weight.detach().abs() for norm in norms)


@torch.no_grad()
def copy_conv(dst, src, out_idx, in_idx):
    dst.weight.copy_(src.weight[out_idx][:, in_idx])
    if src.bias is not None:
        dst.bias.copy_(src.bias[out_idx])


@torch.no_grad()
def copy_norm(dst, src, idx):
    for name in ('weight', 'bias', 'running_mean', 'running_var'):
        getattr(dst, name).copy_(getattr(src, name)[idx])
    dst.num_batches_tracked.copy_(src.num_batches_tracked)


def slim_resnet_from(resnet, width):
    """A SlimResNet45 holding the largest channels of LEMMA's ResNet45; also returns the kept indices."""
    device = resnet.conv1.weight.device
    slim = lemma_backbone.SlimResNet45(width).to(device)
    outs, mids = slim.outs, slim.mids
    stem = keep_largest(gamma_score([resnet.bn1]), outs[0])
    copy_conv(slim.conv1, resnet.conv1, stem, torch.arange(3, device=device))
    copy_norm(slim.bn1, resnet.bn1, stem)
    kept, previous = {'stem': stem.tolist()}, stem
    for stage in range(1, 6):
        out_idx = keep_largest(gamma_score(stage_batch_norms(resnet, stage)), outs[stage - 1])
        for b, (src, dst) in enumerate(zip(getattr(resnet, f'layer{stage}'), getattr(slim, f'layer{stage}'))):
            in_idx = previous if b == 0 else out_idx
            mid_idx = keep_largest(gamma_score([src.bn1]), mids[stage - 1])
            copy_conv(dst.conv1, src.conv1, mid_idx, in_idx)
            copy_norm(dst.bn1, src.bn1, mid_idx)
            copy_conv(dst.conv2, src.conv2, out_idx, mid_idx)
            copy_norm(dst.bn2, src.bn2, out_idx)
            if (src.downsample is None) != (dst.downsample is None):
                raise ValueError(f'width {width} changes the shortcut of layer{stage} block {b}; use another width')
            if src.downsample is not None:
                copy_conv(dst.downsample[0], src.downsample[0], out_idx, in_idx)
                copy_norm(dst.downsample[1], src.downsample[1], out_idx)
        kept[f'stage{stage}'] = out_idx.tolist()
        previous = out_idx
    return slim, kept


@torch.no_grad()
def slim_backbone_from(backbone, width, layers):
    """A SlimBackbone from LEMMA's ResTranformer: slim ResNet45 plus its first `layers` encoder layers."""
    if layers > len(backbone.transformer.layers):
        raise ValueError(f'LEMMA has {len(backbone.transformer.layers)} transformer layers')
    slim = lemma_backbone.SlimBackbone(width, layers).to(backbone.resnet.conv1.weight.device)
    slim.resnet, kept = slim_resnet_from(backbone.resnet, width)
    if layers > 0:
        slim.pos_encoder.load_state_dict(backbone.pos_encoder.state_dict())
        for src, dst in zip(backbone.transformer.layers, slim.transformer.layers):
            units = keep_largest(src.linear1.weight.norm(dim=1) * src.linear2.weight.norm(dim=0), slim.ffn)
            for name in ('self_attn', 'norm1', 'norm2'):
                getattr(dst, name).load_state_dict(getattr(src, name).state_dict())
            dst.linear1.weight.copy_(src.linear1.weight[units])
            dst.linear1.bias.copy_(src.linear1.bias[units])
            dst.linear2.weight.copy_(src.linear2.weight[:, units])
            dst.linear2.bias.copy_(src.linear2.bias)
    return slim, kept


def empty_model(keep_blocks, width, layers):
    """The cut model's structure with random weights (for loading a saved cut model)."""
    model = lemma_teacher.LemmaSR(srb_nums=len(keep_blocks))
    model.net.position_prior.vision.backbone = lemma_backbone.SlimBackbone(width, layers)
    model.cut_config = {'keep_blocks': list(keep_blocks), 'width': width, 'layers': layers}
    return model


def cut_lemma(lemma, keep_blocks=(4, 5, 6), width=0.5, layers=0):
    """A cut-down copy of LEMMA (lemma_teacher.LemmaSR): the SR blocks `keep_blocks` (LEMMA's numbers,
    2-6, in order) and a slim backbone, all with LEMMA's weights. LEMMA itself is not changed."""
    keep_blocks = list(keep_blocks)
    if not keep_blocks or keep_blocks != sorted(set(keep_blocks)) or not set(keep_blocks) <= set(LEMMA_BLOCKS):
        raise ValueError(f'keep_blocks must be increasing LEMMA SR blocks out of {LEMMA_BLOCKS}')
    device = next(lemma.parameters()).device
    model = empty_model(keep_blocks, width, layers).to(device)
    backbone, kept = slim_backbone_from(lemma.net.position_prior.vision.backbone, width, layers)
    model.net.position_prior.vision.backbone = backbone
    model.kept_channels = kept
    renumber = {old: new for new, old in enumerate(keep_blocks, start=2)}
    renumber[lemma.net.srb_nums + 2] = len(keep_blocks) + 2  # refine conv + batch norm
    renumber[lemma.net.srb_nums + 3] = len(keep_blocks) + 3  # upsampler
    state = {}
    for key, value in lemma.state_dict().items():
        if key.startswith(BACKBONE):
            continue  # built above
        match = re.match(r'net\.block(\d+)\.(.*)', key)
        if match is None:
            state[key] = value
        elif int(match.group(1)) == 1:
            state[key] = value
        elif int(match.group(1)) in renumber:
            state[f'net.block{renumber[int(match.group(1))]}.{match.group(2)}'] = value
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith(BACKBONE) for key in missing):
        raise RuntimeError(f'cut model does not match: missing {missing[:5]}, unexpected {unexpected[:5]}')
    return model.eval()


def read_from_features(reader, features):
    """The rest of LEMMA's reader (as in BaseVision.forward and PositionAwareModule.forward) from the
    backbone's output: position attention, classifier, language model, maps upscaled x2."""
    vision = reader.vision
    attn_vecs, attn_scores = vision.attention(features)
    logits = vision.cls(attn_vecs)
    lengths = vision._get_length(logits).clamp(2, reader.max_length)
    language = reader.language(torch.softmax(logits, dim=-1), lengths)
    attn_map = F.interpolate(attn_scores, scale_factor=2, mode='bicubic', align_corners=True)
    return {'attn_map': attn_map, 'text_logits': language['logits'],
            'pt_lengths': language['pt_lengths'].clamp(2, reader.max_length)}


def forward_pieces(net, x):
    """One pass of LEMMA (or a cut LEMMA) keeping the backbone's output and the guidance map, without the
    STN (as at inference): (backbone features, guidance map, SR image)."""
    reader = net.position_prior
    first = net.block1(x)
    features = reader.vision.backbone(reader_checks.normalize(reader, reader_checks.upscale(x)))
    guidance, _ = net.guidanceGen(read_from_features(reader, features), first)
    return features, guidance, lemma_teacher.sr_branch(net, first, guidance)


def save(model, path, **info):
    exp.save_atomic({'state_dict': model.state_dict(), 'cut_config': model.cut_config, 'info': info}, path)


def load(path, device):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = empty_model(**saved['cut_config'])
    model.load_state_dict(saved['state_dict'])
    return model.to(device).eval()


def saved_info(path):
    return torch.load(path, map_location='cpu', weights_only=True)['info']
