#!/usr/bin/env bash
# Train a baseline with the settings of the papers. Run from the project root.
#
#   MODEL=resnet56 DATA=cifar10 ./scripts/baselines.sh                # 1 GPU
#   MODEL=resnet110 DATA=cifar100 GPU=3 ./scripts/baselines.sh        # 1 GPU, the 4th one
#   MODEL=resnet50 DATA=imagenet ./scripts/baselines.sh               # 8 GPUs
#   MODEL=plain56 DATA=cifar10 ./scripts/baselines.sh                 # plain net, no shortcuts
#   MODEL=transformer_base DATA=wmt14_en_de ./scripts/baselines.sh    # 8 GPUs
#
# MODEL: resnet20|32|44|56|110 (CIFAR), resnet18|34|50|101|152 (ImageNet),
#        plain<depth> for the plain net of a ResNet depth (same layers, no shortcuts),
#        transformer_base|transformer_big (WMT14)
# DATA:  cifar10 | cifar100 | imagenet | wmt14_en_de
# Optional: SEED (default 0), GPUS (default 1 for CIFAR, 8 otherwise),
#           GPU (which GPU a single-GPU run uses, default 0),
#           NORM (replaces the model's norm layers: dyt|dyt_channel|dysoftsign|dyscale|identity|none|batchnorm|layernorm|layernorm2d,
#                 see config/norm/; default: the model's own),
#           FIRST_LAYER_LR_MULT (ResNets: multiplier of the learning rate for layer 1,
#                     rising linearly with depth to 1 at the last layer; e.g. 0.1.
#                     Default: one rate for all layers),
#           DROPOUT (NORM=dyt|dyt_channel|dysoftsign|dyscale: dropout on the norm's output, e.g. 0.1),
#           DROPOUT_CHANNELS (as DROPOUT, but zeroing whole channels: Dropout2d; ResNets),
#           HADAMARD (set to 1, NORM=dyt|dyt_channel|dysoftsign|dyscale: a fixed randomized
#                     Hadamard rotation of the channels before gamma and beta),
#           FIXED_ALPHA (set to 1, NORM=dyt|dyt_channel|dysoftsign: alpha stays at its initial
#                     value; NORM=dyscale: no alpha, gamma starts at 1/sqrt(fan-in) instead),
#           GAMMA_INIT (NORM=dyt|dyt_channel|dysoftsign|dyscale: a number, e.g. 1.5, starts gamma
#                     there; one_plus_inv_sqrt_d starts gamma at
#                     1 + 1/sqrt(d), d the fan-in of the conv before the norm (ResNets) or d_model;
#                     unit_rms sets gamma from the probe batch before training so every output
#                     channel has RMS 1 (Dynamic Scale puts the layer-wide part in alpha);
#                     default: gamma from 1),
#           SHORTCUT_NORM (ResNets with projection shortcuts, i.e. ImageNet: the norm of the 1x1
#                     projection shortcuts alone, from config/norm/, e.g. identity for gamma * x + beta
#                     with gamma from 1; GAMMA_INIT and the other norm options leave it alone.
#                     Default: the same norm as the rest),
#           STEM_NORM (ResNets: the norm after the first conv alone, from config/norm/, e.g. identity;
#                     GAMMA_INIT and the other norm options leave it alone. Default: the same norm as the rest),
#           OUT (run directory, default outputs/baselines/<data>_<model>[_<norm>][_lrmult<m>][_drop<p>|_drop2d<p>][_hadamard][_fixedalpha][_gamma_<init>][_stem_<norm>][_shortcut_<norm>]_seed<seed>).
#
#   MODEL=resnet56 DATA=cifar10 NORM=dyt ./scripts/baselines.sh
#
# Extra arguments go to Hydra, e.g. trainer.precision=bf16, wandb.mode=offline,
# model.norm_layer.alpha_init=1.0 or resume_from=<checkpoint>.
# Runs of every seed share the wandb group <data>_<model>[_<norm>].
set -euo pipefail

: "${MODEL:?set MODEL, e.g. MODEL=resnet56}"
: "${DATA:?set DATA, e.g. DATA=cifar10}"
SEED=${SEED:-0}

overrides=()
# A plain net trains with the settings of the ResNet of the same depth.
if [[ "$MODEL" == plain* ]]; then
  overrides+=("model.residual=false")
fi
case "$DATA:$MODEL" in
  cifar10:resnet* | cifar100:resnet* | cifar10:plain* | cifar100:plain*)
    experiment=${DATA}_resnet
    depth=${MODEL#resnet}
    depth=${depth#plain}
    overrides+=("model.depth=$depth")
    # He et al.: ResNet-110 starts at lr 0.01 for about 400 iterations (plain-110 too).
    [[ "$depth" == 110 ]] && overrides+=("trainer.scheduler.warmup_steps=400")
    default_gpus=1
    ;;
  imagenet:resnet* | imagenet:plain*)
    experiment=imagenet_resnet
    depth=${MODEL#resnet}
    overrides+=("model.depth=${depth#plain}")
    default_gpus=8
    ;;
  wmt14_en_de:transformer_base | wmt14_en_de:transformer_big)
    experiment=wmt14_${MODEL}
    default_gpus=8
    ;;
  *)
    echo "unsupported MODEL=$MODEL with DATA=$DATA" >&2
    exit 1
    ;;
esac

GPUS=${GPUS:-$default_gpus}
setting=${DATA}_${MODEL}${NORM:+_$NORM}${FIRST_LAYER_LR_MULT:+_lrmult$FIRST_LAYER_LR_MULT}${DROPOUT:+_drop$DROPOUT}${DROPOUT_CHANNELS:+_drop2d$DROPOUT_CHANNELS}${HADAMARD:+_hadamard}${FIXED_ALPHA:+_fixedalpha}${GAMMA_INIT:+_gamma_$GAMMA_INIT}${STEM_NORM:+_stem_$STEM_NORM}${SHORTCUT_NORM:+_shortcut_$SHORTCUT_NORM}
[[ -n "${NORM:-}" ]] && overrides+=("norm=$NORM")
[[ -n "${DROPOUT:-}" ]] && overrides+=("model.norm_layer.dropout=$DROPOUT")
if [[ -n "${DROPOUT_CHANNELS:-}" ]]; then
  [[ -n "${DROPOUT:-}" ]] && { echo "set DROPOUT or DROPOUT_CHANNELS, not both" >&2; exit 1; }
  overrides+=("model.norm_layer.dropout=$DROPOUT_CHANNELS" "model.norm_layer.dropout_channels=true")
fi
[[ -n "${HADAMARD:-}" ]] && overrides+=("model.norm_layer.hadamard=true")
[[ -n "${FIXED_ALPHA:-}" ]] && overrides+=("model.norm_layer.learn_alpha=false")
[[ -n "${GAMMA_INIT:-}" ]] && overrides+=("model.norm_layer.gamma_init=$GAMMA_INIT")
# The config group norm, placed at model.shortcut_norm_layer instead of model.norm_layer.
[[ -n "${SHORTCUT_NORM:-}" ]] && overrides+=("+norm@model.shortcut_norm_layer=$SHORTCUT_NORM")
[[ -n "${STEM_NORM:-}" ]] && overrides+=("+norm@model.stem_norm_layer=$STEM_NORM")
[[ -n "${FIRST_LAYER_LR_MULT:-}" ]] &&
  overrides+=("trainer.first_layer_lr_multiplier=$FIRST_LAYER_LR_MULT")
OUT=${OUT:-outputs/baselines/${setting}_seed${SEED}}
args=("+experiment=$experiment" ${overrides[@]+"${overrides[@]}"} "seed=$SEED" "hydra.run.dir=$OUT"
      "wandb.group=$setting" "$@")

echo "training $MODEL on $DATA with $GPUS GPU(s), output in $OUT"
if [[ "$GPUS" == 1 ]]; then
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-${GPU:-0}} python nstudy/main.py "${args[@]}"
else
  torchrun --standalone --nproc_per_node="$GPUS" nstudy/main.py "${args[@]}"
fi
