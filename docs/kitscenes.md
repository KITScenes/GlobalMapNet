# GlobalMapNet on KITScenes

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [kitscenes-map-perception](https://github.com/KITScenes/kitscenes-map-perception) (every map-perception project, one setup) · [all KITScenes repositories](https://github.com/KITScenes)

## KITScenes at a glance

| | |
| --- | --- |
| Configs | `plugin/configs/kitscenes_480x736_60x30_30e_{stream,global_train,global_eval}.py` (OpenMMLab 1.x; the 2.x version is on branch `kitscenes-mmengine`) |
| Cameras | the 6 ring cameras (3504 × 2272, JPEG), read through the [kitscenes API](https://github.com/KIT-MRT/kitscenes) by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d), from any copy of the release (zipped, extracted, half-size images) |
| Input | 480 × 736 per camera (aspect kept), as the AV2 60 × 30 m configs |
| Decoding | on the GPU with NVIDIA DALI (`img_decoder = 'dali'` in the configs); `'cpu'` decodes in the dataloader workers |
| ROI | 60 × 30 m around the ego vehicle |
| Classes | 3: `ped_crossing`, `divider`, `boundary` (the converter's MapTR grouping) |
| Labels | [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter) `--profile benchmark`: StreamMapNet-style infos, every 4th frame index per scene (2.5 Hz), road frame (z = 0 on the road) |
| Label recipes | `default` (IMU-refined ego motion, exact cut at the ROI) or `paper-v2.0.0` (the paper's labels); `label_recipe` in the config, the converter's `--labels` |
| Splits | train / val of the default geo split `v2.0.0_default_geosplit`; test without labels (the test GT is not published: submissions go to the benchmark) |
| Schedule | 6 epochs, batch 4 per GPU |
| Global maps | the city GT from the converter (`globalmapnet/<City>_gt.json`, 2D) for the scene evaluation |
| Evaluation | the project's own evaluation on val, plus a [kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) submission (Chamfer AP, 2D: `--dims 2`) on the scored frames |

## Where the code is

The port: `plugin/datasets/kitscenes_dataset.py` (`KITScenesDataset`), three configs
`plugin/configs/kitscenes_480x736_60x30_30e_{stream,global_train,global_eval}.py` (each inherits the AV2 newsplit
60 x 30 m config of the same name and changes only the data), deferred image decoding in the image transforms, the
format bundle and the mapper, `docker/kitscenes/Dockerfile` and this page. Info files, per-frame GT and the city GT
come from [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter), the images are read
through the kitscenes API by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d),
installed as a pinned release (below).

## Environment

`docker/kitscenes/Dockerfile`: Python 3.9, PyTorch 1.11 (CUDA 11.3), mmcv-full 1.7.0, mmdet 2.28.2,
mmsegmentation 0.30.0, mmdet3d 1.0.0rc6 (upstream), NVIDIA DALI 1.50 (`nvidia-dali-cuda110`), numpy 1.23.5,
shapely 1.8.5, numba 0.56.4, networkx 2.5.1, setuptools 59.5.0, GlobalMapNet's rasterizer (`native_rasterizer`,
from `plugin/models/heads/diff_ras`, built with `--no-build-isolation`) the KITScenes API (`kitscenes[map]` 0.2.0) and kitscenes-mmdet3d 0.2.0. Upstream uses
Python 3.8 / torch 1.9; the API needs Python >= 3.9. The image installs the pinned releases below (build args `KITSCENES_API_GIT`,
`KITSCENES_GIT`, `KITSCENES_API_REF`, `KITSCENES_MMDET3D_REF`; a wheel in `docker/kitscenes/`: `KITSCENES_API_REQ` /
`KITSCENES_MMDET3D_REQ`):

```bash
docker build -t kitscenes-port/globalmapnet:<commit> docker/kitscenes
```

The image holds the environment only; mount the repository and run from its root (`tools/dist_*.sh` put it on
`PYTHONPATH`). Without docker: GlobalMapNet's environment (README, including the rasterizer) with Python 3.9 and the
versions above, plus the
packages of the install section below and, for `img_decoder='dali'`,
`pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda110` (`-cuda120` for CUDA 12).

### Install (pinned releases)

The KITScenes packages come from their release tags: the API from github.com/KIT-MRT/kitscenes, the other packages from
github.com/KITScenes (`KITSCENES_GIT`). The training environment needs the API and kitscenes-mmdet3d:

```bash
KITSCENES_GIT=https://github.com/KITScenes
pip install "kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0" \
    "kitscenes-mmdet3d @ git+$KITSCENES_GIT/kitscenes-mmdet3d.git@v0.2.0"
# converting and checking submissions (any Python >= 3.9 environment, not necessarily the training one):
pip install "kitscenes-map-converter @ git+$KITSCENES_GIT/kitscenes-map-converter.git@v0.2.0" \
    "kitscenes-map-eval @ git+$KITSCENES_GIT/kitscenes-map-eval.git@v0.2.0"
```

The port imports kitscenes-mmdet3d in one place, `plugin/kitscenes_loading.py` (`import kitscenes_mmdet3d as ksm`, the mmcv-1.x
loader from `kitscenes_mmdet3d.mmcv1`, the torch parts on first use; `source()` prints the version and path). Check the GPU decoders of an environment on real images (< 1 GB of GPU memory):

```bash
python -m kitscenes_mmdet3d.check --data-root $KITSCENES_ROOT --device cuda:0 --decoders dali   # or kitscenes-mmdet3d-check
```

## Convert

With the kitscenes API's map extra (lanelet2) and the city maps `<City>.osm` (the converter's default
`$KITSCENES_ROOT/lanelet2_hd_maps`; else `--city-maps DIR`):

```bash
pip install "kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0" \
    "kitscenes-map-converter @ git+$KITSCENES_GIT/kitscenes-map-converter.git@v0.2.0"
kitscenes-map-converter $KITSCENES_ROOT ./cache/annotations/kitscenes --workers 16   # [--city-maps DIR]
# -> cache/annotations/kitscenes/streammapnet/kitscenes_stream_infos_{train,val}.pkl (every 4th frame: 2.5 Hz),
#    kitscenes_stream_infos_test.pkl (label-free), globalmapnet/<City>_gt.json (city GT), eval/
```

The same layout in the MapTracker, StreamMapNet and GlobalMapNet ports: one converter run, train, val and test
infos side by side (`ANN_ROOT`); here also the city GT of the same run (`KITSCENES_OUT/globalmapnet`, read in
place: no copy that could outlive a re-conversion).

- **No empty frames in train and val.** Frames without any GT element are left out (the converter's default,
  `--keep-empty` keeps them), in train and val alike; the converter's eval GT follows the same frames. The mapper
  asserts GT in every sample of a training batch; `KITScenesDataset` refuses training infos with such samples at
  start-up.
- **Test infos without labels.** For the splits without maps (`test`, `map_change_test`) the converter writes the
  same info files with empty GT and `metadata.has_labels = False` (all frames, no eval GT). They only build
  test-mode datasets: inference and the submission (below), no training, no evaluation.
- **Provenance.** Every info file carries `metadata.labels_id` (a content hash of the split's labels and frames, shared
  with the split's eval GT; it changes with any change of them), `label_recipe`, `num_samples`, `drop_empty`, `has_labels`. The port keys its
  evaluation GT on `labels_id` and sizes its schedule with `num_samples`.
- `streammapnet/kitscenes_stream_infos_<split>.pkl`: every 4th frame index per scene (2.5 Hz), keep `interval=1`.
- `globalmapnet/<City>_gt.json`: the global GT per city in the frame of the infos' `e2g_*`, read by the scene
  evaluation from `global_map_config.root_dir`. The scene evaluation refuses a city GT that states another
  `labels_id` than the infos, or does not cover the eval scenes of its city (`meta_info.scenes`).

## Images: data_root and img_decoder

`data_root` is the KITScenes release root, extracted or zips. The loader `LoadMultiViewImagesFromKITScenes` decodes
the JPEGs according to `img_decoder`. **The code defaults to `cpu`; the KITScenes configs set `dali`** (one variable
at the top of each config, used by its train, val and test pipelines):

| `img_decoder` | dataloader workers | mapper (`BaseMapper.forward`) |
| --- | --- | --- |
| `'dali'` (configs) | read the bytes, compute shapes and camera matrices, draw the photometric distortion | decode with NVIDIA DALI on the model's GPU, replay resize, photometric distortion, normalize, pad |
| `'cpu'` (fallback, code default) | read and decode with OpenCV, then the transforms | - |
| `'gpu'` | as `'dali'` | decode with nvJPEG through `kitscenes.decode` (torchvision; leaks GPU memory with CUDA < 11.6: not on this stack) |

- The images are the same up to decoder rounding: on a small subset the deferred pipeline replayed with OpenCV's
  decoder differs from `'cpu'` by at most 0.02 grey levels, DALI's decoder by a few grey levels at single pixels
  (`python -m kitscenes_mmdet3d.check`). Camera matrices, `img_shape` and the random draws are identical in
  all modes (`PhotoMetricDistortionMultiViewImage` has the channel swap commented out; the deferred path draws none
  either, `draw_photometric(..., swap=False)`).
- The decoding happens in `BaseMapper.forward`, before `forward_train` / `forward_test`, for every model of the
  repository (StreamMapNet baseline and GlobalMapNet, training, evaluation hook, `tools/test.py` incl.
  `--scene-eval`); the global map is built from the decoded frames as before.
- Each image transform needs a deferred implementation (`supports_deferred_images`): `ResizeMultiViewImages`,
  `PhotoMetricDistortionMultiViewImage`, `Normalize3D`, `PadMultiViewImages`, `VectorizeMap` (no image),
  `FormatBundleMap` (passes the JPEGs as `DataContainer(DeferredJpegs, cpu_only=True)`) and `Collect3D`. The dataset
  refuses another transform in a deferred pipeline at start-up; use `'cpu'` for it (and for the visualisation tools).
- Switch to the fallback in the config (`img_decoder = 'cpu'`) or on the command line:
  `--cfg-options data.train.pipeline.1.img_decoder=cpu data.val.pipeline.0.img_decoder=cpu data.test.pipeline.0.img_decoder=cpu`.
  With `'cpu'` budget 4-8 dataloader workers per GPU.
- Check a training environment on its GPU:
  `python -m kitscenes_mmdet3d.check --data-root $KITSCENES_ROOT --device cuda:0 --decoders dali`.

### Read retries (network mounts)

A failed image read (expired Kerberos ticket, stale file handle, short `PermissionError` of a network file system)
is retried with growing pauses before it ends the training: `read_retry_s` (top of each config, default `None`: the
environment variable `KITSCENES_READ_RETRY_S`, else 600 s; `0`: no retries), e.g. `KITSCENES_READ_RETRY_S=1200` or
`--cfg-options data.train.pipeline.1.read_retry_s=1200`. Retries and recoveries are logged as warnings in the
worker; a missing image still fails within seconds while the data root can be listed.

## Train and evaluate

Set `data_root` and `KITSCENES_OUT` in the configs, then as for AV2:

```bash
export NCCL_P2P_DISABLE=1   # only where NCCL peer-to-peer hangs multi-GPU jobs silently
bash tools/dist_train.sh plugin/configs/kitscenes_480x736_60x30_30e_global_train.py 1
bash tools/dist_test.sh plugin/configs/kitscenes_480x736_60x30_30e_global_eval.py ${CHECKPOINT} 1 --eval --scene-eval
# the StreamMapNet baseline: kitscenes_480x736_60x30_30e_stream.py
```

- Train with `tools/dist_train.sh` (also on one GPU; SyncBN needs the process group).
- **Schedule.** 6 epochs by default: a short default, the paper's schedule length (AV2 GlobalMapNet: 30); longer
  training usually scores higher; the file names keep the AV2
  bases' `30e`). The configs read `num_train_samples` from the train infos when they are parsed
  (`metadata.num_samples`): `num_iters_per_epoch = num_train_samples // (num_gpus *
  batch_size)`, single frames and no global map for the first sixth (`num_iters_single_frame`,
  `start_keep_global_map_iter`), an evaluation and a checkpoint every sixth. Training refuses to start when the
  training dataset has another size (`data.train.ann_file` changed with `--cfg-options` alone, or the infos were
  missing when the config was read: set `KITSCENES_OUT`) and logs the epochs the run makes; with other than
  `num_gpus` GPUs the iterations stay and the epochs change.
- `batch_size` (per GPU) sets `samples_per_gpu` and the size of the streaming memory (`streaming_cfg.batch_size`):
  change it in the config file, not with `--cfg-options data.samples_per_gpu=...` alone.
- Streaming: single frames for the first `num_iters_single_frame` iterations, then sequences. The configs set
  `seq_at_num_iters=True` on the sampler: upstream's sampler (`seq_at_num_iters=False`, kept for the AV2 and
  nuScenes configs) starts the sequences only when each scene has handed out all frames of its current shuffled
  pass, i.e. up to one epoch late.
- **Resume** (`--resume-from`): the sampler continues at the runner's iteration (upstream), and `GlobalMapHook` sets
  `keep_global_map = iter >= start_keep_global_map_iter` every iteration (upstream set it only at iteration 0 and
  at the start iteration, so a run resumed in between kept the global map from its first iteration; it also
  unwraps the non-distributed `MMDataParallel` now). mmcv 1.7 stores `iter_N.pth` with iteration N - 1, so a
  resumed run repeats one iteration (upstream behaviour).
- `--eval` is the per-frame vector AP (2D) on the val infos. `VectorEvaluate` recognises KITScenes by
  `KITScenesDataset.is_kitscenes` and keys its GT on the infos' `labels_id`. The GT is collected from the infos each time (seconds); with `gt_cache_file` set in
  `eval_config` it is cached there together with that key and collected again when the key differs (a
  re-conversion). No `tmp_gts_*.pkl` in the working directory. The predictions are paired with the GT by token: a
  GT frame without a prediction or a prediction of another frame is an error, and a submission made on infos of
  another `labels_id` is refused.
- `--scene-eval` is the global-map AP against the city GT of each scene's location. The predicted global maps
  (`<map_name>_maps.json`) go to `global_map_config.maps_out_dir`; the KITScenes configs set it to `None`, the work
  dir, so the folder with the city GT stays read-only (configs without the key: `root_dir`, as upstream). With
  several processes each rank builds the maps of its own scenes; rank 0 gathers them and writes one file (upstream:
  every rank wrote the same file).

### Label recipe and scored frames

`label_recipe = 'default'` at the top of each config (or `'paper-v2.0.0'`) selects the converter output of that
recipe: `labels_out` (`./cache/annotations/kitscenes`) for the default recipe, `labels_out + '_paper-v2.0.0'` for the paper recipe; set
`KITSCENES_OUT` explicitly to use another folder. The datasets refuse infos whose `metadata.label_recipe` differs. The
evaluation and the submission are about the infos' scored frames (`metadata.eval_tokens`, the converter's
`eval_frames` rule; `metadata.frames_id` identifies them): a scored frame without a prediction is an error,
predictions of other frames are ignored and counted, and a submission of other scored frames (`frames_id`) or
labels (`labels_id`) is refused. Training is unaffected.

### Reproducing the paper

GlobalMapNet was not in the paper; the switch still reproduces the paper's labels and evaluation frames: convert
with `kitscenes-map-converter $KITSCENES_ROOT ./cache/annotations/kitscenes_paper-v2.0.0 --labels paper-v2.0.0` (lanelet2
`1.2.3+kitscenes3` exactly; poses only, the converter's own cut) and set `label_recipe = 'paper-v2.0.0'`. The paper
scores every 4th sample of the val list (`eval_frames` `list_stride` 4); the model must have predictions for those
frames, so the stream infos of that conversion must contain them (the evaluation refuses scored frames that are not
samples of its infos). The schedule stays 6 epochs (the paper's).

### Test mode: the KITScenes submission

`format_results` (called by `--eval` and `--format-only`) writes, next to `submission_vector.json`, the
[kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) map submission `submission_kitscenes.json`
(`kitscenes-map-eval/map-pred`: the per-frame predictions with their scores; `meta` with `classes`, `roi` (60 x 30 m),
`ego_frame` (`road`, the infos' frame), `dims: 2` (x, y), `labels_id`, `label_recipe`, `split`). For the test
split, on the label-free test infos:

```bash
bash tools/dist_test.sh plugin/configs/kitscenes_480x736_60x30_30e_global_eval.py ${CHECKPOINT} 1 --format-only \
    --cfg-options data.test.ann_file=./cache/annotations/kitscenes/streammapnet/kitscenes_stream_infos_test.pkl \
    --work-dir work_dirs/kitscenes_test
kitscenes-map-eval --pred work_dirs/kitscenes_test/submission_kitscenes.json        # format check, no GT
# val, with the GT: kitscenes-map-eval --gt <converter out>/eval/kitscenes_map_gt_val.json --pred ... --dims 2
```

The predictions are 2D: score them with `--dims 2` (kitscenes-map-eval's default is 3D). The scored frames are
the infos' `metadata.eval_tokens` (the eval GT holds exactly these; by default the stream infos' frames, every 4th
frame index per scene): use the eval GT of the same conversion (the converter's defaults), with the same labels (kitscenes-map-eval refuses a
submission whose `meta.labels_id` / `label_recipe` differ from the GT's).

### CPU checks in docker

On a machine with GPUs, keep the checks off them: `docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --memory 16g
--cpus 8 ...` (`CUDA_VISIBLE_DEVICES=` alone does not hide the devices from the container), data mounted
read-only.

## Global maps need CUDA

The global-map inference and the scene evaluation use the CUDA rasterizer (`native_rasterizer`), so they run on a
GPU. The OpenMMLab 2.x version of this port (branch `kitscenes-mmengine`) also has a PyTorch CPU fallback.

## Notes on the configs

- `kitscenes_480x736_60x30_30e_stream.py` (the StreamMapNet baseline) trains as is; for `tools/test.py` set
  `update_interval_test`, which its AV2 stream base does not define.

## How KITScenes maps onto GlobalMapNet

- Per-frame GT (training, `--eval`): the infos' annotation, as for AV2 (3D, cut exactly to the box; the model uses
  x, y). The nuScenes path instead cuts the frame GT out of the city GT; the two agree on a small subset (in every 4th
  val frame, every boundary and divider of the infos lies within 0.5 m of a city GT line, median 0.00 m; crosswalks
  median 0.01 m), but the infos are the benchmark GT.
- Scene evaluation: the nuScenes path (one `<location>_gt.json` per city), with the cities read from the infos.
  `global_ids` stay empty, as for AV2 (nothing in the model reads them).
- City GT is 2D and does not cover `map_change` scenes (their maps differ on purpose); near the cut-out test regions
  it can be marginally incomplete.

## Changes to shared code

- `fp16_dattn.py`: a stray `from turtle import forward` removed (needs tkinter).
- `transform.py`, `formating.py`, `vectorize.py`: the deferred branches (`supports_deferred_images`); the CPU path is
  unchanged. `base_mapper.py`: `forward` decodes deferred images (train and test).
- `vector_eval.py`, `scene_eval.py`: KITScenes recognised by `is_kitscenes` (no file-name switch), the frame GT keyed
  on `labels_id` (`plugin/datasets/kitscenes_benchmark.py`, the same file in the three ports), predictions paired by
  token, the city GT checked against the infos; the AP pool workers single-threaded (forked after multi-threaded
  torch work, as in `tools/test.py --eval` after the inference, they deadlocked in `torch.cdist`; also on AV2).
- `global_map_hook.py`: `keep_global_map` set every iteration; the non-distributed wrapper unwrapped.
- `plugin/core/apis/mmdet_train.py`: the schedule check of the KITScenes configs (`check_schedule`).
- `scene_eval.py`: a `kitscenes` entry (per-location city GT, cities from the val infos).
- `tools/test.py`: `global_map_config.maps_out_dir`, the global maps of all ranks merged on rank 0.
- `group_sampler.py`: `seq_at_num_iters` (default off, upstream behaviour).

## What was tested

On a small subset of KITScenes (a few train, val and test scenes), with the image of `docker/kitscenes/Dockerfile`:

- CPU, `global_train` and `stream` configs: train and val pipelines: `'cpu'` vs the deferred pipeline replayed on
  the CPU (OpenCV and DALI CPU decoders) max 0.021 grey levels, none above 1; metas and GT identical; extracted
  root == zip root bit for bit. Start-up refusals (unsupported transform with `'dali'`, training infos with an empty
  sample, wrong `data_root`, cameras out of order, a missing class); sampler switch at iteration 7 vs 111
  (upstream).
- `python -m kitscenes_mmdet3d.check --decoders dali` on an RTX 6000 Ada: mean 0.15 / max 3.9 grey levels to
  OpenCV, 60 ms per batch of 12 images, no memory growth.
- GPU, `'dali'`, batch 1, `global_train`: 12 iterations, finite losses, 4.6 GB peak; the streaming memory continued
  the previous frame in 7 of 12 iterations, the scene's global map grew to 15 elements. `tools/test.py --eval
  --scene-eval` (`global_eval`) on 12 val frames with `'dali'` and `'cpu'`: the same predictions (scores within
  2e-4); both scene maps written to the work dir, the city GT folder untouched; frame and scene AP computed.
- Evaluation, for both label recipes: GT as predictions through `format_results` and `VectorEvaluate` gives AP 1
  for every class, and the same submission scores mAP 1 in kitscenes-map-eval (`--dims 2`); kitscenes-map-eval
  refuses it against the GT of another conversion. A GT cache is reused for the same `labels_id` and collected
  again for another. Refused: a scored frame without a prediction, a submission of other `frames_id` /
  `labels_id`, infos of another label recipe, evaluating or training on label-free infos, a wrong `num_samples`;
  predictions of unscored frames are ignored. With `label_recipe = 'paper-v2.0.0'` the `eval_tokens` equal the
  stream infos' samples.
- Schedule: the config reads the train samples from the infos; a training dataset of another size is refused.
- Resume (2 iterations, checkpoint, resume, 2 more; CPU): the sampler's counter follows the runner;
  `keep_global_map` stays False before `start_keep_global_map_iter` after the resume.
- Test mode: `tools/test.py --format-only` on the label-free test infos wrote `submission_kitscenes.json`;
  `kitscenes-map-eval --pred` accepts it.
- Not tested: a real training, multi-GPU (the rank merge of the global maps), `'gpu'`.
