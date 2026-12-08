"""Test (and evaluate) a mapper on OpenMMLab 2.x: one process without ``--launcher`` (one GPU, or the CPU with
``CUDA_VISIBLE_DEVICES=``), or one process per GPU with ``tools/dist_test.sh`` (``--launcher pytorch``; each rank
runs whole scenes in order, the streaming memory needs them)."""
import argparse
import importlib
import json
import os
import os.path as osp
import sys

sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '..')))

import torch  # noqa: E402
from mmengine.config import Config, DictAction  # noqa: E402
from mmengine.dist import get_dist_info, init_dist  # noqa: E402
from mmengine.model.wrappers import MMDistributedDataParallel  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402
from mmengine.runner import load_checkpoint, set_random_seed  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', type=str, help='checkpoint file')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument('--result-path',
        help='submission file in pickle format to be evaluated')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        action='store_true',
        help='whether to run evaluation.')
    parser.add_argument(
        '--scene-eval',
        action='store_true',
        help='whether to save scene-level global maps and eval.')
    parser.add_argument(
        '--no-inference',
        action='store_true',
        help='skip inference and use cache to evaluate')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='kept for compatibility: the results are collected through files')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def import_plugin(cfg, config_path):
    """``plugin = True`` in the config: import ``plugin_dir`` (or the config's directory) as a package; this
    registers the modules. Run from the repository root."""
    if not cfg.get('plugin', False):
        return
    sys.path.append(os.path.abspath('.'))
    plugin_dirs = cfg.get('plugin_dir', None) or osp.dirname(config_path) + '/'
    if not isinstance(plugin_dirs, list):
        plugin_dirs = [plugin_dirs]
    for plugin_dir in plugin_dirs:
        importlib.import_module(osp.dirname(plugin_dir).replace('/', '.'))


def main():
    args = parse_args()

    assert args.eval or args.format_only or args.result_path or args.scene_eval, \
        ('Please specify at least one operation (eval/format the results, evaluate a result file, scene evaluation) '
         'with the argument "--eval", "--format-only", "--result-path" or "--scene-eval"')

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    cfg = Config.fromfile(args.config)  # imports custom_imports
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    import_plugin(cfg, args.config)
    init_default_scope(cfg.get('default_scope', 'mmdet3d'))

    from plugin.core.apis.test import custom_multi_gpu_test
    from plugin.datasets.builder import build_dataloader
    from plugin.utils.registry import DATASETS, MODELS

    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop('samples_per_gpu', None)  # one sample per process: the streaming memory

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.get('dist_params', {}))

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    cfg.data.test.work_dir = cfg.work_dir
    print('work_dir: ',cfg.work_dir)
    dataset = DATASETS.build(cfg.data.test)
    if (args.eval or args.scene_eval) and not getattr(dataset, 'has_labels', True):
        raise ValueError(f'{dataset.ann_file}: label-free infos (a test split) cannot be evaluated: run with '
                         f'--format-only for the submission (submission_kitscenes.json in the work dir)')

    if args.result_path:
        print(dataset._evaluate(args.result_path))
        if not args.no_inference:
            return

    global_root_dir = cfg.global_map_config['root_dir']
    global_id2cat = cfg.global_map_config['id2cat']
    # where the predicted global maps are written and read back: global_map_config.maps_out_dir if the config sets it
    # (None: the work dir; the KITScenes configs, so that the folder with the GT maps stays read-only), else root_dir
    global_out_dir = cfg.global_map_config.get('maps_out_dir', global_root_dir) or cfg.work_dir
    # hard-code way to remove EvalHook args
    eval_kwargs = cfg.get('evaluation', {}).copy()
    for key in ['interval', 'tmpdir', 'start', 'gpu_collect', 'save_best', 'rule']:
        eval_kwargs.pop(key, None)
    out_filename = 'global_maps.json'
    if cfg.global_map_config != None and cfg.global_map_config.map_name != None:
        out_filename = f'{cfg.global_map_config.map_name}_maps.json'

    if not args.no_inference:
        data_loader = build_dataloader(
                dataset,
                samples_per_gpu=1,
                workers_per_gpu=cfg.data.workers_per_gpu,
                dist=distributed,
                shuffle=False,
                shuffler_sampler=cfg.data.shuffler_sampler,  # dict(type='DistributedGroupSampler'),
                nonshuffler_sampler=cfg.data.nonshuffler_sampler,  # dict(type='DistributedSampler'),
            )

        # build the model and load checkpoint
        cfg.model.train_cfg = None
        model = MODELS.build(cfg.model)
        checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
        if args.fuse_conv_bn:
            from mmcv.cnn import fuse_conv_bn
            model = fuse_conv_bn(model)
        inner_model = model
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # BaseMapper.to also points the data preprocessor at the device
        if not distributed:
            model = model.to(device)
        else:
            if device == 'cuda':
                local_rank = int(os.environ['LOCAL_RANK'])  # init_dist set the process' GPU to it
                model = MMDistributedDataParallel(
                    model.to(f'cuda:{local_rank}'), device_ids=[local_rank], broadcast_buffers=False)
            else:
                model = MMDistributedDataParallel(model, device_ids=None, broadcast_buffers=False)
        outputs = custom_multi_gpu_test(model, data_loader, args.tmpdir, args.gpu_collect)

        if args.scene_eval:
            # the global maps of this process' scenes (the test sampler hands out whole scenes)
            global_maps = {global_map_name: inner_model.map_builder.get_global_map(global_map_name) for global_map_name in inner_model.global_map_names}
            if distributed:
                # merge them on rank 0 instead of every rank writing (and rank 0 reading) the same file
                gathered = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(gathered, global_maps)
                global_maps = {}
                for part in gathered:
                    overlap = set(global_maps) & set(part)
                    assert not overlap, f'global maps built on more than one rank: {sorted(overlap)[:3]}'
                    global_maps.update(part)
            if get_dist_info()[0] == 0:
                os.makedirs(global_out_dir, exist_ok=True)
                with open(osp.join(global_out_dir, out_filename), 'w') as f:
                    json.dump(global_maps, f)
                print(f'global maps of {len(global_maps)} scenes written to {osp.join(global_out_dir, out_filename)}')

    rank, _ = get_dist_info()
    if rank == 0:
        if not args.no_inference:
            kwargs = {} if args.eval_options is None else args.eval_options
            if args.format_only:
                dataset.format_results(outputs, **dict(dict(prefix=cfg.work_dir), **kwargs))  # the work dir, not None
            if args.eval:
                print('start evaluation!')
                print(dataset.evaluate(outputs, **dict(eval_kwargs, **kwargs)))

        if args.scene_eval:
            with open(osp.join(global_out_dir, out_filename), 'r') as f:
                global_maps = json.load(f)
            print('start scene evaluation!')
            print(dataset.scene_evaluate(global_maps, global_root_dir, global_id2cat, **eval_kwargs))

if __name__ == '__main__':
    main()
