"""Kill test (notebook section 25): a cut-down LEMMA, fine-tuned from LEMMA, must read like LEMMA at x2 speed.

Section 24 picked B3_L0_w0.5 by speed alone (random weights): 3 of LEMMA's 5 SR blocks, no transformer
layer, ResNet45 at half width; x2.27 faster at GPU batch 64 and x2.37 on CPU. This script builds it from
LEMMA's released weights (lemma_cut.py) and fine-tunes all of it to copy LEMMA, which stays frozen:

    loss = feature_weight * backbone-output error + map_weight * guidance-map error
           + out_weight * MSE to LEMMA's SR image

(the two errors are MSE as a fraction of the target's variance). No reader and no HR image is used, so
the three test readers are all unseen. The backbone gets its own, higher learning rate (it lost its
transformer); the rest starts from LEMMA's weights and gets a fine-tuning rate. 20 epochs, cosine,
the last epoch is kept.

Decision rule, fixed before the run (as in section 21): PASS if the cut model reads at most 2 points below
LEMMA on every reader (our LEMMA 67.35 / 65.04 / 56.48) and is at least x2 faster than LEMMA on CPU batch 1
and GPU batch 64, timed in this session. GPU batch 1 is reported.

    python finetune_lemma_cut.py --lemma <LEMMA-release.pth> --lemma_results <lemma_results.json> --out_dir <folder>

A run whose results.json exists is skipped; a run interrupted after training reuses its saved model.
"""
import argparse
import os
import statistics

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import evaluate_lemma
import lemma_cut
import lemma_teacher
import tsrn_experiment as exp
import tsrn_pruning
from distill_lemma_guidance import compare_with_lemma, decide, print_decision


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lemma', required=True, help="LEMMA's released checkpoint")
    parser.add_argument('--lemma_results', required=True, help="lemma_results.json (LEMMA's test predictions)")
    parser.add_argument('--keep_blocks', nargs='+', type=int, default=[4, 5, 6], help="LEMMA's SR blocks kept (2-6)")
    parser.add_argument('--width', type=float, default=0.5, help='ResNet45 width')
    parser.add_argument('--layers', type=int, default=0, help='transformer layers kept')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--config', default='config/super_resolution.yaml')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate of everything but the backbone')
    parser.add_argument('--backbone_lr', type=float, default=1e-3, help='learning rate of the cut backbone')
    parser.add_argument('--feature_weight', type=float, default=1.0)
    parser.add_argument('--map_weight', type=float, default=1.0)
    parser.add_argument('--out_weight', type=float, default=100.0)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--eval_batch_size', type=int, default=256, help='MORAN supports at most 256')
    parser.add_argument('--val_fraction', type=float, default=0.05)
    parser.add_argument('--split_seed', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--compare', nargs='*', default=[], help='TSRN checkpoints to time in the same session')
    parser.add_argument('--compare_names', nargs='*', default=None)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--gpu_repeats', type=int, default=100)
    parser.add_argument('--cpu_repeats', type=int, default=20)
    args = parser.parse_args()
    if args.compare_names is not None and len(args.compare_names) != len(args.compare):
        parser.error('give one --compare_names label per --compare checkpoint')
    return args


def distillation_terms(student, teacher, x):
    """Backbone-output error and guidance-map error (MSE as a fraction of the target's variance: 0 = exact
    copy, about 1 = no better than its mean), and MSE to LEMMA's SR image."""
    with torch.no_grad():
        t_features, t_map, t_sr = lemma_cut.forward_pieces(teacher.net, x)
    s_features, s_map, s_sr = lemma_cut.forward_pieces(student.net, x)
    return (F.mse_loss(s_features, t_features) / t_features.var(), F.mse_loss(s_map, t_map) / t_map.var(),
            F.mse_loss(s_sr, t_sr))


@torch.no_grad()
def validate(student, teacher, data, device, textbase, crnn):
    student.eval()
    terms = [distillation_terms(student, teacher, images_lr.to(device)) for _, images_lr, _ in data.val]
    names = ('feature_error', 'map_error', 'output_mse')
    result = {name: statistics.mean(t[i].item() for t in terms) for i, name in enumerate(names)}
    result['crnn'] = exp.evaluate(student, data.val, textbase, {'crnn': crnn}, device)['accuracy']['crnn']
    return result


def trained_parameters(student):
    """Backbone parameters and the others; LEMMA's STN (training only, unused here) is left out."""
    backbone, rest = [], []
    for name, p in student.named_parameters():
        if name.startswith(lemma_teacher.TRAINING_ONLY):
            p.requires_grad_(False)
        elif name.startswith(lemma_cut.BACKBONE):
            backbone.append(p)
        else:
            rest.append(p)
    return backbone, rest


def train(student, teacher, data, args, device, textbase, crnn):
    backbone, rest = trained_parameters(student)
    optimizer = optim.Adam([{'params': backbone, 'lr': args.backbone_lr}, {'params': rest, 'lr': args.lr}])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(data.train))
    history = []
    for epoch in range(1, args.epochs + 1):
        student.train()
        sums = {'feature_error': [], 'map_error': [], 'output_mse': []}
        for _, images_lr, _ in data.train:
            feature_error, map_error, output_mse = distillation_terms(student, teacher, images_lr.to(device))
            loss = args.feature_weight * feature_error + args.map_weight * map_error + args.out_weight * output_mse
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(backbone + rest, 1.0)
            optimizer.step()
            scheduler.step()
            for name, value in zip(sums, (feature_error, map_error, output_mse)):
                sums[name].append(value.item())
        val = validate(student, teacher, data, device, textbase, crnn)
        history.append({'epoch': epoch, **{f'train_{k}': statistics.mean(v) for k, v in sums.items()}, 'val': val})
        print(f"  epoch {epoch}: train feature error {history[-1]['train_feature_error']:.3f}, map error "
              f"{history[-1]['train_map_error']:.3f}, output MSE {history[-1]['train_output_mse']:.5f} | val "
              f"feature {val['feature_error']:.3f}, map {val['map_error']:.3f}, output {val['output_mse']:.5f}, "
              f"CRNN {val['crnn']:.2f}%", flush=True)
    student.eval()
    return history


def main():
    args = parse_args()
    results_path = os.path.join(args.out_dir, 'results.json')
    if os.path.exists(results_path):
        print(f'{results_path} exists: run already done')
        print_decision(exp.read_json(results_path)['decision'])
        return
    exp.set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = exp.load_config(args.config)
    textbase = exp.make_textbase(config, args.eval_batch_size)
    data = exp.load_data(config.TRAIN, args, os.path.join(args.out_dir, 'val_split.json'), with_test=True)
    print(f'1. split: {data.n_train} train / {data.n_val} validation images '
          '(LEMMA was trained on both; validation only reports progress)', flush=True)
    recognizers = {rec: textbase.load_recognizer(rec) for rec in exp.RECOGNIZERS}
    teacher = lemma_teacher.load_lemma(args.lemma, device)
    exp.set_seed(args.seed)
    config_now = {'keep_blocks': args.keep_blocks, 'width': args.width, 'layers': args.layers}

    model_path = os.path.join(args.out_dir, 'lemma_cut.pth')
    if os.path.exists(model_path):  # training finished before an interruption
        info = lemma_cut.saved_info(model_path)
        if {k: info[k] for k in config_now} != config_now or info['epochs'] != args.epochs:
            raise RuntimeError(f'{model_path} was trained with other settings: {info}')
        student = lemma_cut.load(model_path, device)
        history, before = info.get('history'), info.get('before_fine_tuning')
        print(f'2. {model_path} exists: training already done, model reused', flush=True)
    else:
        student = lemma_cut.cut_lemma(teacher, args.keep_blocks, args.width, args.layers).to(device)
        counts = lemma_teacher.parameter_counts(student)
        print(f"   cut model: SR blocks {args.keep_blocks} of LEMMA's 2-6, ResNet45 width {args.width:g}, "
              f"{args.layers} transformer layers; {counts['inference']:,} inference parameters "
              f"(LEMMA {lemma_teacher.parameter_counts(teacher)['inference']:,})")
        before = validate(student, teacher, data, device, textbase, recognizers['crnn'])
        print(f"   before fine-tuning: val CRNN {before['crnn']:.2f}%, feature error {before['feature_error']:.3f}, "
              f"map error {before['map_error']:.3f}", flush=True)
        print(f'2. fine-tuning the whole cut model for {args.epochs} epochs to copy LEMMA (last epoch kept):', flush=True)
        history = train(student, teacher, data, args, device, textbase, recognizers['crnn'])
        lemma_cut.save(student, model_path, **config_now, epochs=args.epochs, seed=args.seed, history=history,
                       before_fine_tuning=before)
        difference = tsrn_pruning.max_output_difference(student, lemma_cut.load(model_path, device), device)
        print(f'   saved {model_path}; reload difference {difference:.1e}')
        if difference > 1e-4:
            raise RuntimeError(f'{model_path} does not reload to the same model')

    print('3. test accuracy with ASTER, MORAN and CRNN, and McNemar vs LEMMA...', flush=True)
    test = exp.evaluate_test(student, data.test, textbase, recognizers, device, keep_predictions=True)
    lemma_test = exp.read_json(args.lemma_results)['test']
    versus_lemma = compare_with_lemma(test, lemma_test)
    accuracy = test['average']['accuracy']
    for rec in exp.RECOGNIZERS:
        v = versus_lemma[rec]
        print(f"   {rec.upper():6s} {accuracy[rec]:.2f} (LEMMA {lemma_test['average']['accuracy'][rec]:.2f}, "
              f"{v['delta']:+.2f}, -{v['lost']}/+{v['gained']}, p={v['p']:.3g})")

    print('4. size and speed (same session):', flush=True)
    size = {'cut': {**lemma_teacher.parameter_counts(student), 'macs_aten': evaluate_lemma.aten_macs(student)},
            'LEMMA': {**lemma_teacher.parameter_counts(teacher), 'macs_aten': evaluate_lemma.aten_macs(teacher)}}
    for name, value in size.items():
        print(f'   {name:8s} ' + ', '.join(f'{k} {v:,}' for k, v in value.items() if v is not None))
    names = args.compare_names or [os.path.splitext(os.path.basename(c))[0] for c in args.compare]
    models = {'cut': student, 'LEMMA': teacher,
              **{name: exp.load_tsrn(checkpoint, device) for name, checkpoint in zip(names, args.compare)}}
    latency = evaluate_lemma.time_models(models, args)
    for name, ms in latency.items():
        print(f'   {name:12s} ' + '  '.join(f"{key} {value:7.2f} ms (x{latency['LEMMA'][key] / value:.2f})"
                                          for key, value in ms.items()))
    print('   (xN = speed relative to LEMMA)')
    speedup = {key: latency['LEMMA'][key] / latency['cut'][key] for key in latency['cut']}
    decision = decide(accuracy, lemma_test['average']['accuracy'], speedup)
    exp.write_json(results_path, {'args': vars(args), 'environment': exp.environment_info(), 'gpu': exp.gpu_name(),
                                  'cut_config': config_now, 'before_fine_tuning': before, 'history': history,
                                  'test': test, 'lemma_accuracy': lemma_test['average']['accuracy'],
                                  'versus_lemma': versus_lemma, 'size': size, 'latency_ms': latency,
                                  'decision': decision})
    print()
    print_decision(decision)
    print(f'saved {results_path}')


if __name__ == '__main__':
    main()
