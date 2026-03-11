#!/bin/bash
# Example training and evaluation scripts for DDDC-CL
# Adjust DATA_ROOT, GPU, and checkpoint paths before running.

DATA_ROOT=/path/to/Dresden
DATASET=dresden
EPOCH=50
BATCH=16
LOSS=wce_loss
KD_LOSS=KD_loss
KD_WEIGHT=1.0
CL_WEIGHT=1.0
LR=0.01
THRESH=0.7

# ============================================================
# 1. Offline baseline (all classes, no incremental learning)
# ============================================================
# python main.py --data_root ${DATA_ROOT} --model deeplabv3_resnet101 --gpu_id 0 --lr ${LR} \
#     --batch_size ${BATCH} --train_epoch ${EPOCH} --loss_type ${LOSS} \
#     --dataset ${DATASET} --task offline --lr_policy poly \
#     --name offline-baseline

# ============================================================
# 2. Incremental training (e.g., 7-4 setting with DDPM + CL)
# ============================================================
# python main.py --data_root ${DATA_ROOT} --model deeplabv3_resnet101 --gpu_id 0 --lr ${LR} \
#     --batch_size ${BATCH} --train_epoch ${EPOCH} --loss_type ${LOSS} \
#     --dataset ${DATASET} --task 7-4 --overlap --lr_policy poly \
#     --name exp-KDDGCL-ddpm \
#     --use_KD_layer_weight --pseudo --pseudo_thresh ${THRESH} --KD_loss_type ${KD_LOSS} \
#     --weight_KD ${KD_WEIGHT} --weight_cl ${CL_WEIGHT} \
#     --generate --contrastive_learning --ddpm_root './generated-512' \
#     --load_step 1 --load 'checkpoints/your_base_model_weight.pth'

# ============================================================
# 3. Evaluation
# ============================================================
# python eval.py --data_root ${DATA_ROOT} --model deeplabv3_resnet101 --gpu_id 0 --lr ${LR} \
#     --batch_size 64 --train_epoch ${EPOCH} --loss_type bce_loss \
#     --dataset ${DATASET} --task 7-4 --overlap --lr_policy poly \
#     --w_transfer --amp --freeze --bn_freeze --name eval-test \
#     --use_KD_layer_weight --pseudo --pseudo_thresh ${THRESH} --KD_loss_type ${KD_LOSS} \
#     --test_only --ckpt 'checkpoints/your_checkpoint.pth'

# ============================================================
# 4. ViT/MedSAM variant (uses config file)
# ============================================================
# CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 \
#     main-vit.py --config ./dresden.yaml --log ./logs/vit_experiment
