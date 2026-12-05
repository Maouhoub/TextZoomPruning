"""Route 2, step 1: where does SGENet's time go, and could a faster SGENet beat CFASR? Speed only.

SGENet (ICASSP 2024) reports parameters and FLOPs, never measured time. At inference it runs a text reader
(SVTR-Tiny), an alignment module and 2 of TSRN's GRU blocks, and our section 17 showed that GRU steps,
not MACs, set TSRN's single-image time. This script times, in one session, with random weights (weights
do not change the speed; SGENet's are not released anyway):
- SGENet, and SGENet stopped at its reader's output and at its guidance map, to split its time into parts;
- SGENet with identities in place of its GRUs, and SGENet with no guidance branch: the most that removing
  each part could give (their reading is not measured here);
- LEMMA, TSRN and T (TSRN with 2 blocks), the models of route 1, as references.
Every model is counted with the same tools: parameters of the layers a forward pass calls, MACs (ptflops
aten backend, as in sections 20-25, and PyTorch's FLOP counter), and GRU steps per image.

Rule fixed before the run (project/route2/plan.md, step 2): route 2 continues only if removing the GRUs or
the guidance branch, at zero cost, would make SGENet
  - at least x2 faster than SGENet on CPU batch 1 and on GPU batch 64, and
  - more than x2.60 faster than LEMMA at GPU batch 1, the speed-up of CFASR over LEMMA
    (Sci. Rep. 2026, doi 10.1038/s41598-026-65761-5, Table 3: 21.35 / 8.22 ms per image).
Otherwise route 2 stops and we go back to route 1's paper.

    python measure_sgenet_latency.py --sgenet_dir <SGENet clone> --paddleocr_dir <PaddleOCR2Pytorch clone> \
        --out_dir <folder>

Writes sgenet_latency.json.
"""
import argparse
import copy
import os
import tempfile

import torch
import torch.nn as nn

import evaluate_lemma
import lemma_teacher
import sgenet_net
import sgenet_svtr
import tsrn_depth
import tsrn_experiment as exp
import tsrn_pruning

LEMMA_MS, CFASR_MS = 21.35, 8.22  # Sci. Rep. 2026, Table 3, ms per image (FPS = 1000 / ms: one image at a time)
CFASR_SPEEDUP = LEMMA_MS / CFASR_MS  # x2.60 over LEMMA
MIN_SPEEDUP = 2.0
DECISION_SETTINGS = ('cpu1_b1', 'gpu_b64')  # the plan's pass rule
BRIDGE_SETTING = 'gpu_b1'  # where CFASR's speed-up over LEMMA was measured
LABELS = {'gpu_b1': 'GPU b1', 'gpu_b64': 'GPU b64', 'cpu1_b1': 'CPU b1'}
TSRN_BLOCKS = ['block2', 'block3', 'block4', 'block5', 'block6']

SGENET = 'SGENet'
READER = 'SGENet: reader only'
GUIDANCE = 'SGENet: reader + alignment'
NO_GRUS = 'SGENet without GRUs'
NO_GUIDANCE = 'SGENet without guidance'
REMOVALS = {'GRUs': NO_GRUS, 'guidance branch': NO_GUIDANCE}
OUTPUT_SHAPES = {READER: (2, sgenet_svtr.TEXT_LENGTH, sgenet_svtr.NUM_CLASSES), GUIDANCE: (2, 64, 16, 64)}
SR_SHAPE = (2, 4, 32, 128)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sgenet_dir', required=True, help='clone of github.com/SijieLiu518/SGENet')
    parser.add_argument('--paddleocr_dir', required=True, help='clone of github.com/frotms/PaddleOCR2Pytorch')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--gpu_repeats', type=int, default=100)
    parser.add_argument('--cpu_repeats', type=int, default=30)
    return parser.parse_args()


def lr_batch(batch_size, device):
    return torch.rand(batch_size, 4, *tsrn_pruning.LR_SIZE, device=device)


def build_models():
    exp.set_seed(0)
    sgenet = sgenet_net.SGENetSR()
    return {
        'LEMMA': lemma_teacher.LemmaSR(),
        'TSRN': exp.build_tsrn(),
        'T (TSRN, 2 blocks)': tsrn_depth.remove_parts(exp.build_tsrn(), TSRN_BLOCKS[2:]),
        SGENET: sgenet,
        READER: sgenet_net.ReaderOnly(sgenet),
        GUIDANCE: sgenet_net.GuidanceOnly(sgenet),
        NO_GRUS: sgenet_net.without_grus(sgenet),
        NO_GUIDANCE: sgenet_net.without_guidance(sgenet),
    }


# ---------------------------------------------------------------- checks

@torch.no_grad()
def check_outputs(models, device):
    """Every model runs and gives the expected, finite output."""
    x = lr_batch(2, device)
    for name, model in models.items():
        y = model.to(device).eval()(x)
        expected = OUTPUT_SHAPES.get(name, SR_SHAPE)
        if tuple(y.shape) != expected or not torch.isfinite(y).all():
            raise RuntimeError(f'{name}: output {tuple(y.shape)} (finite: {bool(torch.isfinite(y).all())}), '
                               f'expected {expected}')
    reader = models[READER](x)
    if (reader.sum(-1) - 1).abs().max() > 1e-4:
        raise RuntimeError('the reader does not give probabilities: it should be in eval mode, as in SGENet')
    print('   every model gives the expected output shape')


@torch.no_grad()
def check_pieces(models, device):
    """The reader-only and reader + alignment models compute exactly what the whole SGENet computes up to
    those points, so the split of its time is a split of the same computation."""
    net, captured = models[SGENET].net, {}
    hooks = [net.position_prior.register_forward_hook(lambda m, i, o: captured.update(reader=o[1])),
             net.guidanceGen.register_forward_hook(lambda m, i, o: captured.update(guidance=o[0]))]
    x = lr_batch(2, device)
    try:
        models[SGENET](x)
    finally:
        for hook in hooks:
            hook.remove()
    differences = {'reader': (models[READER](x) - captured['reader']).abs().max().item(),
                   'guidance': (models[GUIDANCE](x) - captured['guidance']).abs().max().item()}
    if max(differences.values()) > 1e-4:
        raise RuntimeError(f'the pieces differ from the whole SGENet: {differences}')
    if any(isinstance(m, nn.GRU) for m in models[NO_GRUS].modules()):
        raise RuntimeError(f'{NO_GRUS} still has GRUs')
    if any(isinstance(m, sgenet_svtr.SvtrTinyPrior) for m in models[NO_GUIDANCE].modules()):
        raise RuntimeError(f'{NO_GUIDANCE} still has the reader')
    print(f"   the pieces match the whole SGENet (max difference: reader {differences['reader']:.1e}, "
          f"guidance map {differences['guidance']:.1e})")
    return differences


# ---------------------------------------------------------------- size

@torch.no_grad()
def used_parameters(model, device):
    """Parameters of the layers that a forward pass actually calls, so training-only parts (an STN) are left
    out. The same counter for every model."""
    called = set()
    hooks = [module.register_forward_hook(lambda m, i, o: called.add(m)) for module in model.modules()]
    try:
        model.eval()(lr_batch(1, device))
    finally:
        for hook in hooks:
            hook.remove()
    seen = {id(p): p.numel() for module in called for p in module.parameters(recurse=False)}
    return sum(seen.values())


@torch.no_grad()
def gru_steps(model, device):
    """GRU time steps for one image, both directions counted (on a CPU they run one after another)."""
    steps = [0]

    def count(module, inputs, output):
        length = inputs[0].shape[1] if module.batch_first else inputs[0].shape[0]
        steps[0] += length * module.num_layers * (2 if module.bidirectional else 1)

    hooks = [m.register_forward_hook(count) for m in model.modules() if isinstance(m, nn.GRU)]
    try:
        model.eval()(lr_batch(1, device))
    finally:
        for hook in hooks:
            hook.remove()
    return steps[0]


def torch_macs(model):
    """MACs for one LR image by PyTorch's FLOP counter (FLOPs / 2). None if it cannot count this model."""
    from torch.utils.flop_counter import FlopCounterMode
    try:
        cpu_model = copy.deepcopy(model).cpu().eval()
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            cpu_model(lr_batch(1, 'cpu'))
        return counter.get_total_flops() // 2
    except Exception as error:  # an operation it does not know
        print(f'   note: PyTorch FLOP count failed ({error})')
        return None


def measure_size(models, device):
    size = {}
    for name, model in models.items():
        size[name] = {'params_used': used_parameters(model, device), 'gru_steps': gru_steps(model, device),
                      'macs_aten': evaluate_lemma.aten_macs(model), 'macs_torch': torch_macs(model)}
    # Cross-checks with the counters of route 1 (they should agree).
    size['LEMMA']['params_route1_counter'] = lemma_teacher.parameter_counts(models['LEMMA'])['inference']
    for name in ('TSRN', 'T (TSRN, 2 blocks)'):
        size[name]['params_route1_counter'] = tsrn_pruning.inference_parameters(models[name])
        size[name]['gru_steps_route1_counter'] = tsrn_depth.gru_steps(models[name])
        size[name]['macs_route1_counter'] = tsrn_pruning.inference_macs(models[name])  # module hooks, GRUs included
    return size


def gmacs(value):
    return '     -' if value is None else f'{value / 1e9:6.2f}'


# ---------------------------------------------------------------- time and rule

def split_time(latency):
    """SGENet's time per part (ms), from the pieces and the GRU-free copy, for every setting."""
    parts = {}
    for key in latency[SGENET]:
        whole, reader, guidance = latency[SGENET][key], latency[READER][key], latency[GUIDANCE][key]
        grus = whole - latency[NO_GRUS][key]
        parts[key] = {'reader (SVTR-Tiny)': reader, 'alignment (+ first conv)': guidance - reader,
                      'GRUs (2 SR blocks)': grus, 'rest of the SR branch': whole - guidance - grus}
    return parts


def apply_rule(latency):
    verdict = {}
    for part, name in REMOVALS.items():
        over_sgenet = {key: latency[SGENET][key] / latency[name][key] for key in DECISION_SETTINGS
                       if key in latency[name]}
        over_lemma = (latency['LEMMA'][BRIDGE_SETTING] / latency[name][BRIDGE_SETTING]
                      if BRIDGE_SETTING in latency[name] else None)
        complete = len(over_sgenet) == len(DECISION_SETTINGS) and over_lemma is not None
        verdict[part] = {'model': name, 'speedup_over_sgenet': over_sgenet, 'speedup_over_lemma_gpu_b1': over_lemma,
                         'passes': complete and min(over_sgenet.values()) >= MIN_SPEEDUP
                         and over_lemma > CFASR_SPEEDUP, 'complete': complete}
    return verdict


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('0. SGENet from its clone (import lines changed only) and SVTR-Tiny from PaddleOCR2Pytorch...', flush=True)
    commits = sgenet_net.prepare(args.sgenet_dir, args.paddleocr_dir, tempfile.mkdtemp(prefix='sgenet_'))
    models = build_models()
    print('1. checks (random weights):', flush=True)
    check_outputs(models, device)
    differences = check_pieces(models, device)

    print('2. size, every model counted the same way...', flush=True)
    size = measure_size(models, device)
    print(f'3. timing on {exp.gpu_name()} and 1 CPU thread, {args.rounds} interleaved rounds...', flush=True)
    latency = evaluate_lemma.time_models(models, args)
    keys = list(latency[SGENET])
    over_lemma = {name: {key: latency['LEMMA'][key] / ms[key] for key in ms} for name, ms in latency.items()}

    print()
    print(f"   {'model':28s} {'params':>11s} {'GMACs aten':>10s} {'torch':>6s} {'GRU steps':>9s}  "
          + '  '.join(f'{LABELS[key]:>8s} ms (vs LEMMA)' for key in keys))
    for name in models:
        s = size[name]
        print(f"   {name:28s} {s['params_used']:>11,} {gmacs(s['macs_aten']):>10s} {gmacs(s['macs_torch'])} "
              f"{s['gru_steps']:>9d}  "
              + '  '.join(f"{latency[name][key]:8.2f} ms (x{over_lemma[name][key]:5.2f})" for key in keys))
    for name in ('LEMMA', 'TSRN', 'T (TSRN, 2 blocks)'):
        s = size[name]
        print(f"   check, route 1 counters for {name}: {s['params_route1_counter']:,} parameters"
              + (f", {s['gru_steps_route1_counter']} GRU steps, {gmacs(s['macs_route1_counter']).strip()} GMACs"
                 if 'gru_steps_route1_counter' in s else ''))
    print(f'   CFASR is x{CFASR_SPEEDUP:.2f} faster than LEMMA at GPU b1 (Sci. Rep. 2026, Table 3).')

    parts = split_time(latency)
    print()
    print("   SGENet's time by part (ms, share of the whole):")
    for part in parts[keys[0]]:
        print(f'   {part:28s} ' + '  '.join(
            f"{LABELS[key]:>7s} {parts[key][part]:7.2f} ({parts[key][part] / latency[SGENET][key]:4.0%})"
            for key in keys))

    verdict = apply_rule(latency)
    print()
    print(f'rule: a part whose removal, at zero cost, gives x{MIN_SPEEDUP:g} over SGENet on CPU b1 and GPU b64 '
          f'and more than x{CFASR_SPEEDUP:.2f} over LEMMA at GPU b1')
    for part, v in verdict.items():
        print(f"   remove the {part:15s} "
              + '  '.join(f'{LABELS[key]} x{value:.2f}' for key, value in v['speedup_over_sgenet'].items())
              + (f"  over LEMMA x{v['speedup_over_lemma_gpu_b1']:.2f}" if v['speedup_over_lemma_gpu_b1'] else '')
              + ('  PASS' if v['passes'] else '  fail'))
    passing = [part for part, v in verdict.items() if v['passes']]
    if not all(v['complete'] for v in verdict.values()):
        decision = 'incomplete: the rule needs GPU timings, run this on a GPU'
    elif not passing:
        decision = 'STOP: no part of SGENet is slow enough to give the speed-up, route 2 stops (back to route 1)'
    elif 'GRUs' in passing:
        decision = 'CONTINUE: replace the GRUs (next: read CFASR, then reproduce SGENet)'
    else:
        decision = ('CONTINUE only through the guidance branch: it holds SGENet\'s reading, so it needs a cheaper '
                    'reader, not a removed one (our LEMMA sections 21-25 failed exactly there)')
    print(f'decision: {decision}')

    path = os.path.join(args.out_dir, 'sgenet_latency.json')
    exp.write_json(path, {
        'args': vars(args), 'environment': exp.environment_info(), 'gpu': exp.gpu_name(), 'commits': commits,
        'stand_ins': {'reader': 'SVTR-Tiny built from PaddleOCR2Pytorch with SGENet\'s config, random weights',
                      'attn_map': 'uniform (N, 25, 256) map at no cost; the real one was never released'},
        'piece_differences': differences, 'size': size, 'latency_ms': latency, 'speedup_over_lemma': over_lemma,
        'sgenet_parts_ms': parts, 'cfasr_speedup_over_lemma': CFASR_SPEEDUP, 'rule': verdict,
        'decision': decision})
    print(f'saved {path}')


if __name__ == '__main__':
    main()
