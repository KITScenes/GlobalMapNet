# KITScenes, 60 x 30 m, global_train: the AV2 newsplit config with the KITScenes data (docs/kitscenes.md).
# Differences: 6 ring cameras of 3504 x 2272 resized to 480 x 736 (about AV2's 608 x 608 pixels per camera, aspect
# kept), images read through the kitscenes API, resize before the photometric distortion, interval 1 (the infos hold
# every 4th frame already), 'location' in the metas (city GT of the scene evaluation), 6 epochs (the file name keeps
# the AV2 base's), schedule from the train infos.
_base_ = ['./av2_newsplit_608_60x30_30e_global_train.py']

custom_imports = dict(imports=['plugin.datasets.kitscenes_dataset'], allow_failed_imports=False)

data_root = '/data/kitscenes'  # KITScenes release root, extracted or zips
# kitscenes-map-converter output, one run (train and val without frames that have no GT element: the converter's
# default, the mapper asserts GT in every training sample; label-free test infos; the city GT); docs/kitscenes.md
# Labels: label_recipe selects the converter output of that recipe (kitscenes-map-converter --labels): OUT is
# labels_out for "default", labels_out + "_paper-v2.0.0" for "paper-v2.0.0" (docs/kitscenes.md, "Reproducing the
# paper"); the datasets refuse infos of another recipe. An explicit ann_root overrides the folder.
label_recipe = 'default'
labels_out = './cache/annotations/kitscenes'
KITSCENES_OUT = labels_out + ('' if label_recipe == 'default' else '_' + label_recipe) + '/'
ANN_ROOT = KITSCENES_OUT + 'streammapnet/'
train_infos = ANN_ROOT + 'kitscenes_stream_infos_train.pkl'
val_infos = ANN_ROOT + 'kitscenes_stream_infos_val.pkl'
# the scene evaluation reads <root_dir>/<City>_gt.json, the converter's city GT of the same run (no copy that could
# outlive a re-conversion); tools/test.py --scene-eval writes the predicted global maps to maps_out_dir (None: the
# work dir), not next to them
global_map_config = dict(root_dir=KITSCENES_OUT + 'globalmapnet', maps_out_dir=None)
# Camera JPEGs: 'dali' decodes on the training GPU with NVIDIA DALI (the dataloader workers only read the bytes and
# draw the augmentations, the mapper decodes and replays them); 'cpu' is the fallback and decodes in the dataloader
# workers (OpenCV; the code default). Same images up to decoder rounding, see docs/kitscenes.md.
img_decoder = 'dali'
read_retry_s = None  # seconds a failed image read is retried (network mounts); None: $KITSCENES_READ_RETRY_S, else 600

img_norm_cfg = dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
img_size = (480, 736)  # H, W
num_cams = 6

num_gpus = 1
batch_size = 4  # per GPU, as the AV2 config


def _num_samples(path):
    """metadata.num_samples of an info file; None if it does not exist (kitscenes_benchmark)."""
    import os
    import pickle
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        infos = pickle.load(f)
    return infos['metadata']['num_samples']


# Schedule: 6 epochs, a short default (the paper's schedule length; AV2 GlobalMapNet: 30): longer training usually
# scores higher. The first sixth single frames as on AV2; the iterations follow the train infos, read here (training refuses to start if data.train is another file or the
# infos are missing: kitscenes_benchmark.check_schedule)
num_train_samples = _num_samples(train_infos)
num_iters_per_epoch = (num_train_samples or 0) // (num_gpus * batch_size)
num_epochs = 6
total_iters = num_iters_per_epoch * num_epochs
num_iters_single_frame = total_iters // 6
eval_interval = total_iters // 6

cat2id = {'ped_crossing': 0, 'divider': 1, 'boundary': 2}
roi_size = (60, 30)
coords_dim = 2
num_points = 20
permute = True
bev_embed_dims = 256
num_feat_levels = 3
meta = dict(use_lidar=False, use_camera=True, use_radar=False, use_map=False, use_external=False,
            output_format='vector')
meta_keys = ('location', 'token', 'ego2img', 'sample_idx', 'ego2global_translation', 'ego2global_rotation',
             'img_shape', 'scene_name')

model = dict(
    # the streaming memory holds batch_size samples: set from this file's batch_size (the base config's value
    # is fixed when the base is read; samples_per_gpu and the memory must agree)
    streaming_cfg=dict(batch_size=batch_size),
    backbone_cfg=dict(
        transformer=dict(
            num_cams=num_cams,
            encoder=dict(
                transformerlayers=dict(
                    attn_cfgs=[
                        dict(type='TemporalSelfAttention', embed_dims=bev_embed_dims, num_levels=1),
                        dict(
                            type='SpatialCrossAttention',
                            deformable_attention=dict(type='MSDeformableAttention3D', embed_dims=bev_embed_dims,
                                                      num_points=8, num_levels=num_feat_levels),
                            embed_dims=bev_embed_dims,
                            num_cams=num_cams),
                    ])))),
)

train_pipeline = [
    dict(type='VectorizeMap', coords_dim=coords_dim, roi_size=roi_size, sample_num=num_points, normalize=True,
         permute=permute),
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='ResizeMultiViewImages', size=img_size, change_intrinsics=True),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='Normalize3D', **img_norm_cfg),
    dict(type='PadMultiViewImages', size_divisor=32),
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img', 'vectors'], meta_keys=meta_keys)
]

test_pipeline = [
    dict(type='LoadMultiViewImagesFromKITScenes', to_float32=True, img_decoder=img_decoder,
         read_retry_s=read_retry_s),
    dict(type='ResizeMultiViewImages', size=img_size, change_intrinsics=True),
    dict(type='Normalize3D', **img_norm_cfg),
    dict(type='PadMultiViewImages', size_divisor=32),
    dict(type='FormatBundleMap'),
    dict(type='Collect3D', keys=['img'], meta_keys=meta_keys)
]

kitscenes = dict(type='KITScenesDataset', label_recipe=label_recipe, data_root=data_root, meta=meta, roi_size=roi_size, cat2id=cat2id, interval=1)
eval_config = dict(
    kitscenes, ann_file=val_infos,
    pipeline=[
        dict(type='VectorizeMap', coords_dim=coords_dim, simplify=True, normalize=False, roi_size=roi_size),
        dict(type='FormatBundleMap'),
        dict(type='Collect3D', keys=['vectors'], meta_keys=['token'])
    ])

data = dict(
    samples_per_gpu=batch_size,
    train=dict(kitscenes, ann_file=train_infos, pipeline=train_pipeline),
    val=dict(kitscenes, ann_file=val_infos, pipeline=test_pipeline, eval_config=eval_config),
    test=dict(kitscenes, ann_file=val_infos, pipeline=test_pipeline, eval_config=eval_config),
    # streaming (sequences of frames) from num_iters_single_frame on, not only after the next shuffled pass
    shuffler_sampler=dict(num_iters_to_seq=num_iters_single_frame, seq_at_num_iters=True),
)

evaluation = dict(interval=eval_interval)
checkpoint_config = dict(interval=total_iters // 6)
runner = dict(type='IterBasedRunner', max_iters=total_iters)
custom_hooks = [
    dict(type='GlobalMapHook', interval=num_iters_per_epoch, eval_interval=eval_interval,
         start_keep_global_map_iter=num_iters_single_frame)
]
