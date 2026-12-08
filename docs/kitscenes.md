# GlobalMapNet on KITScenes (OpenMMLab 2.x)

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [kitscenes-map-perception](https://github.com/KITScenes/kitscenes-map-perception) (every map-perception project, one setup) · [all KITScenes repositories](https://github.com/KITScenes)

## KITScenes at a glance

| | |
| --- | --- |
| Configs | `plugin/configs/kitscenes_480x736_60x30_30e_{stream,global_train,global_eval}.py` (OpenMMLab 2.x: mmcv 2.1, mmdet3d 1.4; the 1.x version is on branch `kitscenes`) |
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

This version runs GlobalMapNet on OpenMMLab 2.x (mmengine, mmcv 2.x, mmdet 3.x, mmdet3d 1.x), as the OpenMMLab 2.x
version of the StreamMapNet port (same code base); the KITScenes port is the same as in the mmcv-1.x version:
`plugin/datasets/kitscenes_dataset.py` (`KITScenesDataset`), three configs
`plugin/configs/kitscenes_480x736_60x30_30e_{stream,global_train,global_eval}.py` (each inherits the AV2 newsplit
60 x 30 m config of the same name and changes only the data) and this page. Info files, per-frame GT and the city GT
come from [kitscenes-map-converter](https://github.com/KITScenes/kitscenes-map-converter), the images are read
through the kitscenes API by [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d)
(`LoadMultiViewImagesFromKITScenes`; installed, pinned by tag in `requirements.txt`). The configs decode
the camera JPEGs on the GPU with NVIDIA DALI, `img_decoder='cpu'` decodes in the dataloader workers (see
[Camera images](#camera-images-img_decoder-gpu-decoding-with-dali)).

## Environment

Python >= 3.9 (the kitscenes API needs it), then:

```bash
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install "numpy<2" mmengine==0.10.5 "setuptools<70" wheel
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html  # prebuilt
pip install mmdet==3.3.0 mmsegmentation==1.2.0 mmdet3d==1.4.0
pip install -r requirements.txt && pip install nuscenes-devkit==1.2.0 --no-deps   # incl. the KITScenes packages
pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda120   # img_decoder='dali' (CUDA 12; -cuda110 for 11)
cd plugin/models/heads/diff_ras && python setup.py develop && cd -   # the CUDA rasterizer (README step 5)
```

The rasterizer is a CUDA extension: build it with a CUDA toolkit of the major version of torch's (12.x for the
cu121 wheels). Without it, or for CPU tensors, `plugin/models/heads/diff_ras/polygon_torch.py` takes over (a warning
says so once): the same forward in PyTorch, for debugging and CPU checks, far too slow for training (all pixels x all
segments of every global-map element per frame). Checked with torch 2.1.2, mmcv 2.1.0, mmengine 0.10.5, mmdet 3.3.0, mmsegmentation 1.2.0, mmdet3d
1.4.0, numpy 1.26.4, Shapely 2.1.2, av2 0.2.1 and nuscenes-devkit 1.2.0 (`--no-deps`: 1.1.9 to 1.1.11 fail at import
with matplotlib >= 3.8).

- mmcv 2.1.0: without a prebuilt wheel for the torch / CUDA pair, pip builds the sdist; that needs
  `"setuptools<81"` and `--no-build-isolation` (otherwise `No module named 'pkg_resources'`).
- Multi-GPU on hosts whose GPUs cannot talk peer to peer, NCCL hangs silently: set
  `NCCL_P2P_DISABLE=1` for `tools/dist_train.sh` / `dist_test.sh`.
- CPU-only checks in Docker on a host whose default runtime is nvidia: `-e NVIDIA_VISIBLE_DEVICES=void` (otherwise
  every GPU is visible), `img_decoder='cpu'` and `data.workers_per_gpu=0`.

What changed for 2.x (the model code and the configs' contents stay):

- The configs are mmcv-1.x configs as before; `tools/train.py` converts them to mmengine's runner
  (`plugin/utils/legacy_config.py`): the streaming batch sampler, the optimizer with `paramwise_cfg`, gradient
  clipping and accumulation (`GradientCumulativeOptimizerHook`), the warm-up + cosine schedule, checkpoint / log /
  evaluation intervals, SyncBN, `find_unused_parameters`; `custom_hooks` (`GlobalMapHook`) as they are. mmdet's
  modules carry their scope in the configs (`mmdet.ResNet`, ...), `default_scope = 'mmdet3d'`.
- The data still comes in mmcv 1.x's `DataContainer`s; the model's data preprocessor (`MapDataPreprocessor`) unwraps
  them as mmcv 1.x's `MMDataParallel` did. The per-frame evaluation during training is the dataset's own
  (`LegacyValHook`); `latest.pth` links the newest checkpoint.
- Resuming (`--resume-from`, `--resume`): the train loop (`ResumableIterBasedTrainLoop`, `plugin/core/loops.py`) moves
  the streaming sampler to the resumed iteration (its iteration count included) without loading the trained batches
  (mmengine's own loop loads them all again) and continues the batch sequence of an uninterrupted run; the
  augmentation randomness is not restored.

## Camera images: `img_decoder` (GPU decoding with DALI)

The code defaults to `img_decoder='cpu'` everywhere (loader, transforms, data preprocessor, tools); the KITScenes
configs set `'dali'` through one top-level variable, `img_decoder = 'dali'`, that their pipelines' loader uses
(the three configs `kitscenes_480x736_60x30_30e_{stream,global_train,global_eval}.py`).

| `img_decoder` | dataloader workers | model's data preprocessor (GPU) |
| --- | --- | --- |
| `'cpu'` | read and decode the JPEGs (OpenCV), resize, photometric distortion, `Normalize3D`, pad | moves the tensors |
| `'dali'` (configs) | read the JPEG bytes, compute the shapes and camera matrices (`ego2img`), draw the photometric parameters | decodes with NVIDIA DALI (`fn.decoders.image`, device "mixed"), replays resize, photometric distortion, `Normalize3D`, pad |
| `'gpu'` | as `'dali'` | decodes with nvJPEG through `kitscenes.decode` (torchvision), then as `'dali'` |

- How: the loader (kitscenes-mmdet3d's `mmcv2.LoadMultiViewImagesFromKITScenes`) puts a `DeferredJpeg` per camera
  where the decoded image would be, with its shape; `ResizeMultiViewImages`, `PhotoMetricDistortionMultiViewImage`
  (the same random draws from the same stream in the same order; this family has no channel swap),
  `Normalize3D` and `PadMultiViewImages` record their steps on it; `FormatBundleMap` passes the views on as
  `DataContainer(DeferredJpegs, cpu_only=True)`; `MapDataPreprocessor` (`plugin/models/utils/data_preprocessor.py`) decodes after its scatter (the `cpu_only` chunk of `DeferredJpegs` -> `(B, num_cams, 3, H, W)`). The camera matrices, `img_shape` and everything else
  are computed in the workers exactly as with `'cpu'`.
- Every entry point goes through the data preprocessor (`train_step`, `val_step`, `custom_multi_gpu_test`, `tools/benchmark.py`); `tools/visualization/vis_video.py`, which runs the pipeline and the model itself, decodes through `model.data_preprocessor.decode_images` (not run).
- Start-up checks (dataset construction, main process): a pipeline with a transform that cannot be replayed after
  deferred decoding is refused (`check_dataset_images`), and so is `'dali'` without DALI installed
  (`check_decoders_installed`), instead of failing in a worker or at the first batch.
- Same images up to decoder rounding: DALI decodes part of a batch bit for bit as OpenCV and part with nvJPEG's
  GPU path (up to 4 grey levels at full size); the replay differs from OpenCV's float resize / HSV by ~1e-4 grey
  levels on average, single pixels more where OpenCV's float HSV conversion is discontinuous (V near 0).
- Use `'cpu'` without DALI or a GPU (CPU debugging), for transforms without a deferred implementation, or when the
  dataloader is not the bottleneck. Edit `img_decoder` at the top of the config: the pipelines are built from it
  when the file is read, so `--cfg-options img_decoder=cpu` does not reach them; a single pipeline can be switched
  with e.g. `data.train.pipeline.1.img_decoder=cpu`.
- Check an environment on its GPU (decoders vs OpenCV, the 2.x batch path, memory growth; < 1 GB):

  ```bash
  python -m kitscenes_mmdet3d.check --data-root $KITSCENES_ROOT --device cuda:0 --decoders dali --mmcv2
  ```

### Read retries

A failed image read (an expired Kerberos ticket on an NFS mount, a stale file handle, a short `PermissionError` of
a network file system) is retried with growing pauses and the dataset is opened again before each retry, 600 s in
total, before the error ends the training; every retry is logged in the worker. Budget: `read_retry_s` of
`LoadMultiViewImagesFromKITScenes` (and `LoadAerialFromKITScenes`) in the config; `None` (default): the environment
variable `KITSCENES_READ_RETRY_S`, else 600; `0`: no retries. A really missing image fails within seconds.

### kitscenes-mmdet3d (installed)

The KITScenes packages are pinned by git tag in `requirements.txt`: the kitscenes API `[map]` 0.2.0 and
kitscenes-mmdet3d 0.2.0 (`kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0`,
`kitscenes-mmdet3d @ git+https://github.com/KITScenes/kitscenes-mmdet3d.git@v0.2.0`). Local
checkouts work too: `pip install <path>/kitscenes[map] <path>/kitscenes-mmdet3d`. The project imports the package in one place,
`plugin/kitscenes_loading.py` (the loaders of `kitscenes_mmdet3d.mmcv2`; the torch parts on first use); which copy
is in use: `python -c "import plugin.kitscenes_loading as k; print(k.source())"`. The datasets register its loaders
(`register_loaders`) and run its start-up checks (`check_dataset`: images, image sizes, image corrections, decoders,
aerial crops, and `check_infos`: info format, classes, ROI, ring cameras, road frame) through
`plugin/kitscenes_infos.py`. Environment check: `python -m kitscenes_mmdet3d.check` (or `kitscenes-mmdet3d-check`).

### Tested

Environment: Python 3.10, torch 2.1.2+cu121, mmcv 2.1.0, mmengine 0.10.5, mmdet 3.3.0, mmdet3d 1.4.0,
nvidia-dali-cuda120 2.4.0; NVIDIA RTX 6000 Ada; a small subset of KITScenes (extracted and zips).

| check | result |
| --- | --- |
| CPU: `'cpu'` vs deferred replayed on the CPU (decoder `"cv2"`), `global_train`, 2 batches of 2 through the runner's dataloader and `MapDataPreprocessor` | 25 M values: mean abs diff 1.4e-4, max 0.017 grey levels; metas (incl. `location`), GT, camera matrices identical; extracted and zips alike |
| CPU: test path, 3 val frames | mean 1.6e-4, max 0.03 grey levels |
| CPU: extracted vs zips | bit-identical (train and test) |
| GPU check (`python -m kitscenes_mmdet3d.check ... --mmcv2`) | passed |
| one GPU, `tools/train.py`, `global_train`, batch 1 (`model.streaming_cfg.batch_size=1`), 2 workers, 8 iterations, DALI | losses finite (180.3 -> 181.7), 4.3 GB, data_time 0.04 s, 0.75 s per iteration |
| same, global map from iteration 0 (`custom_hooks.0.start_keep_global_map_iter=0`), 6 iterations | losses finite; global map fused (PyTorch rasterizer fallback, no CUDA rasterizer built here) |
| one GPU, `tools/test.py --eval --scene-eval`, `global_eval`, 12 val frames, DALI | frame and scene evaluation finish (mAP 0 after 8 iterations) |

CPU checks with kitscenes API 0.2.0, kitscenes-mmdet3d 0.2.0 (`source()` names the installed package) and infos of
kitscenes-map-converter 0.2.0 (train and val stream samples without empty frames, label-free test infos);
`img_decoder='cpu'`, workers 0:

| check | result |
| --- | --- |
| configs load and convert; schedule from the train infos | all three configs: 6 epochs; `GlobalMapHook` intervals from the same count |
| training datasets: a sample without GT, label-free test infos | refused at start-up (`--keep-empty`, `has_labels`) |
| val GT as prediction through the evaluation | AP 1.0 per class, no `tmp_gts_*` file |
| the same infos with a new `labels_id`; a missing or extra token | the old submission refused |
| `kitscenes-map-eval` on the submission vs the converter's val GT at the scored frames (`--dims 2`) | mAP 1.0; paper recipe 0.998 (crosswalks clipped to the ROI) |
| infos of another label recipe; a submission of other scored frames (`frames_id`) | refused |
| `tools/train.py`, 2 iterations, then resume from `iter_1.pth` | same learning rate after the resume; `keep_global_map` False until the switch also after a resume in the single-frame phase (hook check) |
| `tools/test.py --format-only` on the test infos | `submission_kitscenes.json` valid for `kitscenes-map-eval --pred`; `--eval` refused. `--scene-eval` writes the maps to the work dir (read-only city GT folder), 2 CPU ranks: the maps of both scenes merged on rank 0 |

## Convert

With the kitscenes API's map extra (lanelet2) and the city maps `<City>.osm` (default `$KITSCENES_ROOT/lanelet2_hd_maps`; else `--city-maps DIR`):

```bash
pip install "kitscenes[map] @ git+<the kitscenes API>" "git+https://github.com/KITScenes/kitscenes-map-converter"
kitscenes-map-converter $KITSCENES_ROOT ./cache/annotations/kitscenes --workers 16   # [--city-maps DIR]
kitscenes-map-converter $KITSCENES_ROOT ./cache/annotations/kitscenes --workers 16 --splits test   # label-free
mkdir -p cache/global_maps && cp cache/annotations/kitscenes/globalmapnet/*_gt.json cache/global_maps/
```

- One label folder for train and val, converted with the converter's default: frames without any GT element are left
  out of train **and** val (the eval GT follows the same frames), as for StreamMapNet and MapTracker / HRDX. The
  mapper asserts GT in every training sample: the dataset refuses training infos with an empty sample at start-up
  (`--keep-empty` infos; the message says so).
- Test splits (`test`, `map_change_test`) ship no maps: the converter writes the same info files with empty GT and
  `metadata.has_labels = False`, for inference and a submission only (below).

- `streammapnet/kitscenes_stream_infos_{train,val}.pkl`: every 4th frame (2.5 Hz), keep `interval=1`.
- `globalmapnet/<City>_gt.json`: the global GT per city in the frame of the infos' `e2g_*`, read by the scene
  evaluation from `global_map_config.root_dir` (`./cache/global_maps`, where the model also writes its global maps).

## Train and evaluate

Set `data_root` (the KITScenes release root, extracted or zips) and `ANN_ROOT` in the configs, then, from the repo
root:

```bash
bash tools/dist_train.sh plugin/configs/kitscenes_480x736_60x30_30e_global_train.py 1   # torch.distributed.run
python tools/train.py plugin/configs/kitscenes_480x736_60x30_30e_global_train.py        # or one process, no launcher
python tools/test.py plugin/configs/kitscenes_480x736_60x30_30e_global_eval.py ${CHECKPOINT} --eval --scene-eval
python tools/test.py plugin/configs/kitscenes_480x736_60x30_30e_global_eval.py none --no-inference --scene-eval
# the StreamMapNet baseline: kitscenes_480x736_60x30_30e_stream.py
```

The configs are for one GPU with batch 4 and 8 accumulation steps, as upstream. Schedule: **6 epochs**, a short default
matching the paper's schedule length (MapTRv2's AV2 default; GlobalMapNet's AV2 configs have 30; longer
training usually scores higher), single frames (no global map, `GlobalMapHook`) for the first sixth,
evaluation and checkpoints every sixth. The iterations follow from the train infos, read when the config is read
(`num_train_samples`: `metadata.num_samples`), `num_gpus` and `batch_size`; nothing is
hard-coded. `tools/train.py` refuses a schedule computed without the train infos, or for another file than
`data.train.ann_file` (change `ANN_ROOT` in the config: `--cfg-options` does not reach the schedule). The batch size
per GPU is `batch_size` at the top of the config: `data.samples_per_gpu` and the streaming memory
(`model.streaming_cfg.batch_size`; the stream config's head too) follow it (through `--cfg-options`, change all of
them); the train set needs at least (GPUs x batch size) scenes. The sampler switches to sequences at
`num_iters_to_seq` (`seq_at_num_iters=True`). `GlobalMapHook` sets `keep_global_map` from the iteration before every
iteration, so a run resumed in the single-frame phase does not fuse the global map early. Resuming at an iteration
that is not a multiple of the 8 accumulation steps loses the gradients of that partial step (mmengine warns).

The scene evaluation (`--scene-eval`) evaluates the global maps the model built during the run. Under a launcher each
rank builds the maps of its own scenes; they are gathered and written once by rank 0. The predicted maps go to
`global_map_config.maps_out_dir` (the configs: `None`, the work dir), not next to the city GT in `root_dir`;
`--no-inference --scene-eval` evaluates the file of an earlier run there (`<work dir>/<map_name>_maps.json`).

`--eval` is the per-frame vector AP on the val infos; `--scene-eval` the global-map AP against the city GT of each
scene's location. No GT cache for KITScenes: the frame GT is collected from the info file each time (seconds), keyed
on the infos' labels (`metadata.labels_id` of the conversion). A submission made on
the infos of another conversion is refused, and so is one whose tokens (`<scene>_<frame index:04d>`) differ from the
GT's (a missing or an extra sample). `GLOBALMAPNET_EVAL_WORKERS` sets the evaluations' worker count (default 16).

Next to `submission_vector.json`, `format_results` (`--eval`, `--format-only`) writes a kitscenes-map-eval submission,
`submission_kitscenes.json` (`kitscenes-map-eval/map-pred`: tokens, class names, `roi`, `meta.ego_frame` (road),
`meta.labels_id`, `meta.label_recipe`; 2D points: score it with `kitscenes-map-eval --dims 2`).

Test split (label-free infos; `test_infos = ANN_ROOT + 'kitscenes_stream_infos_test.pkl'` in the eval config):

```bash
python tools/test.py plugin/configs/kitscenes_480x736_60x30_30e_global_eval.py ${CHECKPOINT} --format-only --work-dir work_dirs/test
kitscenes-map-eval --pred work_dirs/test/submission_kitscenes.json   # format check without GT
```

`--eval` / `--scene-eval` on label-free infos are refused (no GT); training on them too.

Smoke run on a small set (CPU: `img_decoder='cpu'` in the config, `CUDA_VISIBLE_DEVICES=`):

```bash
python tools/train.py plugin/configs/kitscenes_480x736_60x30_30e_global_train.py --no-validate --cfg-options \
  runner.max_iters=2 checkpoint_config.interval=1 log_config.interval=1 data.workers_per_gpu=0 \
  data.samples_per_gpu=1 model.streaming_cfg.batch_size=1
```

**Scored frames.** The evaluation and the submissions use the infos' scored frames, `metadata.eval_tokens` (the
converter's `eval_frames` rule; the same frames for every model on the benchmark: by default per scene every 4th
frame index, the stream infos' frames; the paper recipe every 4th sample of the val list), named by
`metadata.frames_id`. Every scored frame needs a prediction; predictions of other frames stay in the
submission and are ignored (and counted) by the evaluation and by kitscenes-map-eval.
The submissions carry `meta.frames_id` (and `meta.eval_frames`); one made for other scored
frames is refused.

## Reproducing the paper

Convert with the paper's label recipe into the folder next to the default one
(`kitscenes-map-converter $KITSCENES_ROOT ./cache/annotations/kitscenes_paper-v2.0.0 --labels paper-v2.0.0`; it needs lanelet2
`1.2.3+kitscenes3`, the converter prints the install command otherwise, and implies the poses without the IMU
refinement), set `label_recipe = 'paper-v2.0.0'` at the top of the configs (the folder
follows from `LABELS_OUT`; the dataset refuses infos of another recipe), train as above and evaluate: the infos' scored
frames are then the paper's (every 4th sample of the val list). The schedule is the same 6 epochs.

## How KITScenes maps onto GlobalMapNet

- Per-frame GT (training, `--eval`): the infos' annotation, as for AV2 (3D, cut exactly to the box; the model uses
  x, y). The nuScenes path instead cuts the frame GT out of the city GT; the two agree on a small subset (in every 4th val frame, every
  boundary and divider of the infos lies within 0.5 m of a city GT line, median 0.00 m; crosswalks median 0.01 m), but
  the infos are the benchmark GT.
- Scene evaluation: the nuScenes path (one `<location>_gt.json` per city), with the cities read from the infos.
  `global_ids` stay empty, as for AV2 (nothing in the model reads them).
- City GT is 2D and does not cover `map_change` scenes (their maps differ on purpose); near the cut-out test regions
  it can be marginally incomplete.

## Changes to shared code

- `fp16_dattn.py`: a stray `from turtle import forward` removed (needs tkinter).
- `vector_eval.py`: no GT cache for KITScenes (labels key, token pairing); AV2 / nuScenes unchanged.
- `tools/test.py --scene-eval`: `maps_out_dir`, global maps of all ranks merged on rank 0.
- `GlobalMapHook`: `keep_global_map` from `runner.iter` in every iteration (resume).
- `InfiniteGroupEachSampleInBatchSampler`: optional `seq_at_num_iters` (default off, as upstream).
- `scene_eval.py`: a `kitscenes` entry (per-location city GT, cities from the val infos).
- On this branch also: shapely-2 fixes (`GlobalMapNetHead.get_map_elements_by_category`, nuScenes crosswalk
  merging), single-threaded worker pools in the evaluations, `num_epochs_single_frame` defined in the nuScenes
  baseline global configs (they did not load).

## Checked

On a small subset of KITScenes, CPU only, with the environment above and a CPU stand-in for the CUDA rasterizer (the
PyTorch fallback's forward; scripts and logs outside the repository):

- all 19 configs load and build; the stream and global_train pipelines give `(6, 3, 480, 736)` images, the GT in the
  ROI and `location` in the metas; the GT projected with the pipeline's `ego2img` lands on the markings in the front
  camera; the runner's train dataloader gives each batch slot one scene, frame by frame;
- global_train training steps of batch 2 (gradient accumulation 8): finite losses and gradients over consecutive
  frames with the global map kept, updated and fused into the BEV features, through `BaseMapper.train_step` and
  `MMDistributedDataParallel.train_step`; `tools/train.py` without a launcher with `GlobalMapHook`, the evaluation
  hook and checkpoints; `tools/test.py --eval --scene-eval` on 6 val frames;
- the city GT in `MapBuilder` matches the frame GT (boundaries and dividers within 0.5 m, median 0.00 m); the val GT
  as prediction gives AP = 1 in the frame evaluation, the city GT cut to the val scenes AP = 1 in the scene
  evaluation (also through `tools/test.py --no-inference --scene-eval`);
- the PyTorch fallback of the rasterizer against a per-pixel transcription of the CUDA kernels (random polygons and
  lanes, three modes): equal to 1e-16 in float64, 1e-6 in float32, inside / outside identical. The CUDA extension
  itself was not available for a comparison.
