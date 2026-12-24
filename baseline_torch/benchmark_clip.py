"""CLIP ViT-B/32 动态文本长度实验。放在 CLIP_Jittor 项目根目录即可运行。
python benchmark_clip.py                 # 测 100 条提示词，核验前 10 张图
python benchmark_clip.py --full          # 共享图像特征，核验全部 10000 张图
python benchmark_clip.py --end-to-end 3  # 可选：三种方式各独立跑 3 次，默认每次 10 张图

沿用 baseline_torch/run_dynamic.py 的三个编码分支，不修改原模型或实验输出。
"""
import argparse
import csv
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == 'baseline_torch' else HERE
MODES = ('fixed', 'trim', 'grouped')


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--config', type=Path, help='默认优先使用 configs/vit_b32_local.json')
    p.add_argument('--data', type=Path, default=ROOT / 'data')
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--threads', type=int, help='CPU 线程数，默认不修改 PyTorch 设置')
    p.add_argument('--warmup', type=int, default=3, help='各模式预热次数')
    p.add_argument('--repeat', type=int, default=12, help='各模式文本计时次数')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--full', action='store_true')
    group.add_argument('--limit', type=int, default=10)
    p.add_argument('--end-to-end', type=int, default=0, metavar='N',
                   help='每种模式额外独立执行 N 次从提示词到全部所选图像得分的计时')
    p.add_argument('--output', type=Path, help='不存在的新目录，默认按时间命名')
    a = p.parse_args()
    if min(a.warmup, a.repeat, a.limit) < 1 or a.end_to_end < 0 or (
            a.threads is not None and a.threads < 1):
        p.error('预热、重复次数、样本数和线程数必须为正数，端到端次数不能为负数')
    return a


def measure(fn, sync, warmup, repeat, label):
    """轮换先后顺序。计时区间内不做输出检查，不打印，不写文件。"""
    for i in range(warmup):
        for m in MODES:
            fn(m)
            sync()
    rows = []
    for i in range(repeat):
        order = MODES[i % 3:] + MODES[:i % 3]
        for pos, m in enumerate(order, start=1):
            sync()
            start = perf_counter_ns()
            result = fn(m)
            sync()
            elapsed = (perf_counter_ns() - start) / 1_000_000
            del result
            rows.append({'stage': label, 'round': i + 1, 'order': pos, 'mode': m, 'ms': elapsed})
        print(f'{label} 轮次 {i + 1}/{repeat}', flush=True)
    return rows


def stats(rows):
    base = float(np.median([r['ms'] for r in rows if r['mode'] == 'fixed']))
    out = {}
    for m in MODES:
        ts = [r['ms'] for r in rows if r['mode'] == m]
        q1, med, q3 = map(float, np.percentile(ts, [25, 50, 75]))
        out[m] = dict(n=len(ts), median_ms=med, mean_ms=float(np.mean(ts)),
                      q1_ms=q1, q3_ms=q3, speedup_vs_fixed=base / med,
                      time_saved_pct=(1 - med / base) * 100)
    return out


def report_times(title, summary):
    print('\n' + title)
    print('模式       中位数(ms)   相对 fixed 倍率    耗时减少')
    for m, d in summary.items():
        print(f"{m:<9} {d['median_ms']:>10.3f}      {d['speedup_vs_fixed']:>7.3f}x      "
              f"{d['time_saved_pct']:>7.2f}%")


def ranks(scores):
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('得分形状错误或存在 NaN/Inf')
    # 同分时保留类别编号顺序，保证各模式比较口径一致。
    return np.argsort(-scores, axis=1, kind='stable')[:, :5]


def score_metrics(scores, labels, ref):
    """独立计算准确率，另统计相对参考方案的逐图变化，避免只看总准确率。"""
    a, b = ranks(scores), ranks(ref)
    labels = np.asarray(labels)
    if scores.shape != ref.shape or labels.shape != (len(a),):
        raise ValueError('得分、标签与参考结果未对齐')
    hit1 = int(np.sum(a[:, 0] == labels))
    hit5 = int(np.sum((a == labels[:, None]).any(axis=1)))
    diff1 = a[:, 0] != b[:, 0]
    diff5 = np.any(np.sort(a, axis=1) != np.sort(b, axis=1), axis=1)
    return dict(samples=len(a), correct1=hit1, correct5=hit5,
                top1_pct=100 * hit1 / len(a), top5_pct=100 * hit5 / len(a),
                top1_changed=int(diff1.sum()), top5_set_changed=int(diff5.sum()),
                first_changed_ids=np.flatnonzero(diff1 | diff5)[:20].tolist(),
                max_abs_logits_error=float(np.max(np.abs(scores - ref))))


def save(out, report, rows):
    with (out / 'timings.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['stage', 'round', 'order', 'mode', 'ms'])
        w.writeheader()
        w.writerows(rows)
    (out / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                allow_nan=False) + '\n', encoding='utf-8')


def main():
    args = get_args()
    sys.path.insert(0, str(ROOT))
    import torch
    import torchvision
    import open_clip
    from baseline_torch.run_dynamic import encode_prompts, fingerprint

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('当前环境没有可用的 CUDA，请使用 --device cpu')
    if args.threads:
        torch.set_num_threads(args.threads)
    device = args.device
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    if args.config is None:
        choices = [ROOT / 'configs/vit_b32_local.json', ROOT / 'runs/full_local/metrics.json',
                   ROOT / 'configs/vit_b32_cifar100.json']
        args.config = next((p for p in choices if p.is_file()), None)
        if args.config is None:
            raise FileNotFoundError('找不到实验配置。请通过 --config 指定上次运行时的 JSON 文件')
    print('使用配置', args.config)
    saved = json.loads(args.config.read_text(encoding='utf-8-sig'))
    cfg = saved.get('config', saved)
    if cfg['model'] != 'ViT-B-32-quickgelu':
        raise ValueError('只适用于当前项目的 ViT-B-32-quickgelu')
    weights = Path(cfg['pretrained'])
    if not weights.is_absolute():
        weights = ROOT / weights
    if not weights.is_file():
        raise FileNotFoundError(f'找不到本地权重 {weights}，请检查配置文件中的 pretrained 路径')
    output = args.output or ROOT / 'runs' / ('benchmark_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if output.exists():
        raise FileExistsError(f'{output} 已存在，请指定新目录')
    print('正在加载本地权重和 CIFAR-100 测试集……', flush=True)
    model, _, transform = open_clip.create_model_and_transforms(
        cfg['model'], pretrained=str(weights), precision='fp32', device=device, require_pretrained=True)
    model.eval()
    ds = torchvision.datasets.CIFAR100(str(args.data), train=False, transform=transform, download=False)
    n = len(ds) if args.full else args.limit
    if n > len(ds):
        raise ValueError(f'--limit 不能超过 {len(ds)}')
    prompts = [cfg['prompt'].format(class_name=c.replace('_', ' ')) for c in ds.classes]
    tokenizer = open_clip.get_tokenizer(cfg['model'])
    ids = tokenizer(prompts).cpu()
    ends = ids.eq(49407)
    if ids.shape != (100, 77) or not bool((ends.sum(dim=1) == 1).all()):
        raise ValueError('请核对分词器和 CIFAR-100 的 100 条提示词')
    valid = int((ends.long().argmax(1) + 1).sum().item())
    opts = {m: SimpleNamespace(device=device, text_mode=m, verify_text=False) for m in MODES}
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(n)),
                                         batch_size=cfg['batch_size'], num_workers=0, shuffle=False)
    # 与历史基线相同的参数指纹，计算一次，排除在计时区间外。
    digest = fingerprint({k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    report = dict(config=cfg, config_file=args.config.name, device=device, precision='fp32', torch_threads=torch.get_num_threads(),
                  cpu=platform.processor(), python=platform.python_version(), torch=str(torch.__version__),
                  open_clip=str(open_clip.__version__), torchvision=str(torchvision.__version__),
                  weights_sha256=digest, samples=n, prompts=len(prompts), valid_tokens=valid,
                  warmup=args.warmup, repeats=args.repeat, end_to_end_repeats=args.end_to_end,
                  text_scope='100 条已分词文本到归一化特征，含裁剪、分组、恢复顺序，不含分词、图像、验证',
                  text_atol=1e-5, text={})
    if device == 'cuda':
        report['gpu'] = torch.cuda.get_device_name()
    output.mkdir(parents=True, exist_ok=False)
    print('结果目录', output, flush=True)

    @torch.inference_mode()
    def experiment():
        def encode(mode):
            return encode_prompts(model, ids, opts[mode])

        # 正确性检查独立执行。verify_text 始终关闭，避免重复跑基线污染计时。
        text = {}
        for m in MODES:
            text[m], info = encode(m)
            err = float((text[m] - text['fixed']).abs().max().item())
            positions = sum(b * length for b, length in info['batches'])
            report['text'][m] = dict(batches=info['batches'], encoded_positions=positions,
                                     padding=positions-valid, max_abs_text_error=err)
            print(f'{m:<8} {info["batches"]}，填充位置 {positions-valid}，最大特征误差 {err:.4g}')
            torch.testing.assert_close(text[m], text['fixed'], atol=report['text_atol'], rtol=0)
        print('特征核验通过，开始预热和计时。', flush=True)
        rows = measure(encode, sync, args.warmup, args.repeat, 'text')
        report['text_timing'] = stats(rows)
        report_times('100 条类别文本编码耗时（不含图像推理）', report['text_timing'])
        save(output, report, rows)  # 长时间全量推理前先保留计时记录

        # 图像塔完全相同。每批图像只编码一次，各自计算三套 logits。
        scale = model.logit_scale.exp()
        scores = {m: [] for m in MODES}
        labels = []
        print(f'开始核验 {n} 张图片，三种文本方案共用图像特征。', flush=True)
        for i, (images, targets) in enumerate(loader, 1):
            visual = model.encode_image(images.to(device), normalize=True)
            for m in MODES:
                scores[m].append(((scale * visual) @ text[m].T).cpu().numpy())
            labels.append(targets.numpy())
            if i == 1 or i % 25 == 0 or i == len(loader):
                print(f'图像批次 {i}/{len(loader)}', flush=True)
        logits = {m: np.concatenate(v) for m, v in scores.items()}
        labels = np.concatenate(labels)
        report['accuracy_vs_current_fixed'] = {}
        for m in MODES:
            d = score_metrics(logits[m], labels, logits['fixed'])
            report['accuracy_vs_current_fixed'][m] = d
            print(f"{m:<8} Top-1 {d['top1_pct']:.2f}%  Top-5 {d['top5_pct']:.2f}%  "
                  f"首选变化 {d['top1_changed']} 张，前五集合变化 {d['top5_set_changed']} 张")
        save(output, report, rows)

        # 可选核对旧基线，先校验同一模型、同一组提示词、标签和样本顺序。
        archive = ROOT / 'runs/full_local/predictions.npz'
        if archive.is_file():
            with np.load(archive, allow_pickle=False) as old:
                aligned = (str(old['weights_sha256'].item()) == digest
                           and np.array_equal(old['prompts'], prompts)
                           and np.array_equal(old['sample_ids'][:n], np.arange(n))
                           and np.array_equal(old['labels'][:n], labels))
                if aligned:
                    ref = old['logits'][:n]
                    report['vs_saved_full_local'] = {m: score_metrics(logits[m], labels, ref) for m in MODES}
                    print('与历史 full_local 的首选变化数', {m:d['top1_changed'] for m,d in
                                                        report['vs_saved_full_local'].items()})
                else:
                    report['vs_saved_full_local'] = '权重、提示词、样本顺序或标签不一致，未做跨次比较'
                    print(report['vs_saved_full_local'])
        np.savez(output / 'comparison.npz', labels=labels, prompts=prompts, sample_ids=np.arange(n),
                 weights_sha256=digest, **{'logits_' + m: v for m,v in logits.items()})
        save(output, report, rows)

        if args.end_to_end:
            # 各方案独立编码全部所选图像。包括分词、数据读取、预处理、编码与分数回传。
            # 已完成图像和文本预热，不含权重加载、准确率统计及文件读写中的结果导出。
            def pipeline(m):
                t, _ = encode_prompts(model, tokenizer(prompts).cpu(), opts[m])
                parts = []
                for images, _ in loader:
                    v = model.encode_image(images.to(device), normalize=True)
                    parts.append(((scale * v) @ t.T).cpu().numpy())
                return np.concatenate(parts)
            print(f'额外独立运行 {3 * args.end_to_end} 次，每次 {n} 张。', flush=True)
            more = measure(pipeline, sync, 0, args.end_to_end, 'pipeline')
            report['pipeline_scope'] = '分词至全部所选图像得分，含数据读取和预处理，不含模型加载、指标及文件导出'
            report['pipeline_timing'] = stats(more)
            report_times(f'{n} 张图像的独立推理耗时', report['pipeline_timing'])
            save(output, report, rows + more)
        print('完成，结果保存在', output)

    experiment()


if __name__ == '__main__':
    main()
