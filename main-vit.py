import os
import utils
import random
import logging
import argparse

import datetime
import time
import math

import numpy as np
from omegaconf import OmegaConf

from metrics import StreamSegMetrics

import torch
from torch.utils import data
import torch.nn.functional as F

from utils import ext_transforms as et
from utils.tasks import get_tasks
from utils.contrastive_learning import image_contrastive_learning

from datasets import VOCSegmentation
from datasets import ADESegmentation

from network import Segmenter
from PIL import Image

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from torch.utils.tensorboard import SummaryWriter
from utils.utils import AverageMeter

# argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--config",
                    default='./configs/voc.yaml',
                    type=str,
                    help="config")
parser.add_argument("--local_rank", default=-1, type=int, help="local_rank")
parser.add_argument('--log', default='test.log')
parser.add_argument('--backend', default='nccl')


# calculate eta
def cal_eta(time0, cur_iter, total_iter):
    time_now = datetime.datetime.now()
    time_now = time_now.replace(microsecond=0)

    scale = (total_iter - cur_iter) / float(cur_iter)
    delta = (time_now - time0)
    eta = (delta * scale)
    time_fin = time_now + eta
    eta = time_fin.replace(microsecond=0) - time_now
    return str(delta), str(eta)


# logger function
def setup_logger(filename='test.log'):
    logFormatter = logging.Formatter('%(asctime)s: %(message)s')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    fHandler = logging.FileHandler(filename, mode='w')
    fHandler.setFormatter(logFormatter)
    logger.addHandler(fHandler)

    cHandler = logging.StreamHandler()
    cHandler.setFormatter(logFormatter)
    logger.addHandler(cHandler)


# train/val/test data prepare
def get_dataset(opts):
    """ Dataset And Augmentation
    """
    train_transform = et.ExtCompose([
        et.ExtResize(size=opts.dataset.crop_size),
        et.ExtRandomScale((0.5, 2.0)),
        et.ExtRandomCrop(size=(opts.dataset.crop_size, opts.dataset.crop_size)),
        et.ExtRandomHorizontalFlip(),
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
    ])
    if opts.train.crop_val:
        val_transform = et.ExtCompose([
            et.ExtResize(opts.dataset.crop_size),
            et.ExtCenterCrop(opts.dataset.crop_size),
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])])
    else:
        val_transform = et.ExtCompose([
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])])

    if opts.dataset.name == 'dresden':
        dataset = VOCSegmentation
    elif opts.dataset.name == 'ade':
        dataset = ADESegmentation
    else:
        print(opts.dataset.name)
        raise NotImplementedError

    dataset_dict = {}
    dataset_dict['train'] = dataset(opts=opts, image_set='train', transform=train_transform, cil_step=opts.curr_step)
    dataset_dict['val'] = dataset(opts=opts, image_set='val', transform=val_transform, cil_step=opts.curr_step)
    dataset_dict['test'] = dataset(opts=opts, image_set='test', transform=val_transform, cil_step=opts.curr_step)

    return dataset_dict


color_map = {
    0: (0, 0, 0),  # BG
    1: (255, 0, 0),  # red: abdominal wall
    2: (0, 255, 0),  # colon
    3: (0, 0, 255),  # liver
    4: (255, 255, 0),  # pancreas
    5: (255, 0, 255),  # small intestine
    6: (0, 255, 255),  # spleen
    7: (128, 128, 0),  # stomach
    8: (0, 128, 128),  # ureter
    9: (128, 0, 128),  # vesicular glands
    10: (96, 96, 96),  # inferior mesenteric artery
    11: (192, 156, 156),  # intestinal veins
    12: (192, 0, 0),  # 255
    13: (256, 0, 0),  # 255
    255: (0, 0, 0)  # 255
}


def validate(opts, model, loader, device, metrics, comment=None):
    metrics.reset()
    ret_samples = []
    # show outputs and labels in jpg
    show_image_all = []
    class_showed = []
    with torch.no_grad():
        for i, (images, labels, _, name) in enumerate(loader):
            images = images.to(device, dtype=torch.float32, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)
            outputs, _ = model(images)
            if i % 100 == 0:
                if len(show_image_all) > min(10, len(opts.target_cls) - 1) and 'train' in comment:
                    break
                outputs_pred = outputs.detach()
                outputs_pred = torch.argmax(outputs_pred, dim=1)
                outputs_pred = outputs_pred.cpu().numpy()
                labels_imgs = labels.cpu().numpy()
                t = 5 if 'train' in comment else 1

                for j in range(outputs_pred.shape[0] // t):
                    if len(show_image_all) > min(10, len(opts.target_cls) - 1):
                        break
                    output = outputs_pred[j]
                    labels_img = labels_imgs[j]

                    labels_img[labels_img == 255] = 0
                    unique_labels, counts = np.unique(labels_img, return_counts=True)
                    if unique_labels[-1] in class_showed:
                        continue
                    class_showed.append(unique_labels[-1])
                    unique_output, counts_output = np.unique(output, return_counts=True)

                    color_image = np.zeros(output.shape + (3,))
                    color_target = np.zeros(labels_img.shape + (3,))
                    for key, color in color_map.items():
                        color_image[output == key] = color
                        color_target[labels_img == key] = color

                    image = images[j].cpu().numpy().transpose(1, 2, 0)
                    image = (image - image.min()) / (image.max() - image.min()) * 255

                    show_image = np.concatenate([image, color_image, color_target], axis=1)
                    show_image_all.append(show_image)

            if opts.train.loss_type == 'bce_loss':
                outputs = torch.sigmoid(outputs)
            elif opts.train.loss_type == 'focal_loss':
                outputs = torch.sigmoid(outputs)
            else:
                outputs = torch.softmax(outputs, dim=1)
            preds = outputs.detach().max(dim=1)[1].cpu().numpy()
            targets = labels.cpu().numpy()
            for j in range(preds.shape[0]):
                cls = name[1][j].item()
                preds[j] = np.where(preds[j] == cls, cls, 0)
                targets[j] = np.where(targets[j] == cls, cls, 0)
            metrics.update(targets, preds)

        if len(show_image_all) >= 1:
            show_image_all = np.concatenate(show_image_all, axis=0)
            show_image_all = show_image_all.astype(np.uint8)
            show_image_all = Image.fromarray(show_image_all)
            file_path = f"runs/{opts.dataset}/{opts.task}_{opts.curr_step}"
            if not os.path.exists(file_path):
                os.makedirs(file_path)
            show_image_all.save(f"runs/{opts.dataset}/{opts.task}_{opts.curr_step}/{comment}_{i}.jpg")
            print(f"save image runs/{opts.dataset}/{opts.task}_{opts.curr_step}/{comment}_{i}.jpg")
        score = metrics.get_results()
    return score


# train function
def train(opts):
    writer = SummaryWriter('runs/' + str(args.log))
    num_workers = 4 * len(opts.gpu_ids)

    time0 = datetime.datetime.now()
    time0 = time0.replace(microsecond=0)

    # Get the target classes for the current task and step
    target_cls = get_tasks(opts.dataset.name, opts.task, opts.curr_step)
    opts.target_cls = target_cls

    # Calculate the number of classes for each step
    opts.num_classes = [len(get_tasks(opts.dataset.name, opts.task, step)) for step in range(opts.curr_step + 1)]
    opts.num_classes = [1, opts.num_classes[0] - 1] + opts.num_classes[1:]

    curr_idx = [
        sum(len(get_tasks(opts.dataset.name, opts.task, step)) for step in range(opts.curr_step)),
        sum(len(get_tasks(opts.dataset.name, opts.task, step)) for step in range(opts.curr_step + 1))
    ]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bg_label = 0

    if args.local_rank == 0:
        print("==============================================")
        print(f"  task : {opts.task}")
        print(f"  step : {opts.curr_step}")
        print("  Device: %s" % device)
        print("  opts : ")
        print(opts)
        print("==============================================")

    # Initialize the model with the specified backbone and number of classes
    model = Segmenter(backbone=opts.train.backbone, num_classes=opts.num_classes,
                      pretrained=True)

    if opts.curr_step > 0:
        """ load previous model """
        model_prev = Segmenter(backbone=opts.train.backbone, num_classes=list(opts.num_classes)[:-1],
                               pretrained=True)
    else:
        model_prev = None

    get_param = model.get_param_groups()

    if opts.curr_step > 0:
        param_group = [{"params": get_param[0], "lr": opts.optimizer.learning_rate * opts.optimizer.inc_lr},  # Encoder
                       {"params": get_param[1], "lr": opts.optimizer.learning_rate * opts.optimizer.inc_lr},  # Norm
                       {"params": get_param[2], "lr": opts.optimizer.learning_rate * opts.optimizer.inc_lr}]  # Decoder
    else:
        param_group = [{"params": get_param[0], "lr": opts.optimizer.learning_rate},  # Encoder
                       {"params": get_param[1], "lr": opts.optimizer.learning_rate},  # Norm
                       {"params": get_param[2], "lr": opts.optimizer.learning_rate}]  # Decoder

    # Initialize the optimizer with the parameter groups
    optimizer = torch.optim.SGD(params=param_group,
                                lr=opts.optimizer.learning_rate,
                                weight_decay=opts.optimizer.weight_decay,
                                momentum=0.9,
                                nesterov=True)

    def save_ckpt(path):
        torch.save({
            "model_state": model.module.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_score": best_score,
        }, path)

        if args.local_rank == 0:
            print("Model saved as %s" % path)

    utils.mkdir('checkpoints')
    # Restore
    best_score = -1
    cur_epochs = 0

    if opts.overlap:
        ckpt_str = "checkpoints/%s_%s_%s_step_%d_overlap.pth"
    else:
        ckpt_str = "checkpoints/%s_%s_%s_step_%d_disjoint.pth"

    # model load from checkpoint if opts_curr_step == 0
    if opts.curr_step == 0 and (opts.ckpt is not None and os.path.isfile(opts.ckpt)):
        checkpoint = torch.load(opts.ckpt, map_location=torch.device('cpu'))["model_state"]
        model.load_state_dict(checkpoint, strict=True)

        if args.local_rank == 0:
            print("Curr_step is zero. Model restored from %s" % opts.ckpt)
        del checkpoint  # free memory

    # model load from checkpoint if opts_curr_step > 0
    if opts.curr_step > 0:
        opts.ckpt = ckpt_str % (opts.train.backbone, opts.dataset.name, opts.task, opts.curr_step - 1)

        if opts.ckpt is not None and os.path.isfile(opts.ckpt):
            checkpoint = torch.load(opts.ckpt, map_location=torch.device('cpu'))["model_state"]
            model_prev.load_state_dict(checkpoint, strict=True)

            # Transfer the background class token if weight transfer is enabled
            if opts.train.weight_transfer:
                curr_head_num = len(model.decoder.cls_emb) - 1
                class_token_param = model.state_dict()[f"decoder.cls_emb.{curr_head_num}"]
                for i in range(opts.num_classes[-1]):
                    class_token_param[:, i] = checkpoint["decoder.cls_emb.0"]

                checkpoint[f"decoder.cls_emb.{curr_head_num}"] = class_token_param

            model.load_state_dict(checkpoint, strict=False)

            if args.local_rank == 0:
                print("Model restored from %s" % opts.ckpt)
            del checkpoint  # free memory
        else:
            if args.local_rank == 0:
                print("[!] Retrain")

    if opts.curr_step > 0:
        model_prev.to(device)
        model_prev.eval()

        for param in model_prev.parameters():
            param.requires_grad = False

    if args.local_rank == 0 and opts.curr_step > 0:
        print("----------- trainable parameters --------------")
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(name, param.shape)
        print("-----------------------------------------------")

    model = model.to(device)
    model = DistributedDataParallel(model, device_ids=[opts.gpu_ids[args.local_rank]], find_unused_parameters=True)
    model.train()

    dataset_dict = get_dataset(opts)
    train_sampler = DistributedSampler(dataset_dict['train'], shuffle=True)

    train_loader = data.DataLoader(
        dataset_dict['train'],
        batch_size=opts.dataset.batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=4)
    val_loader = data.DataLoader(
        dataset_dict['val'], batch_size=opts.dataset.val_batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True)
    test_loader = data.DataLoader(
        dataset_dict['test'], batch_size=opts.dataset.val_batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True)

    total_itrs = opts.train.train_epochs * len(train_loader)
    warmup_iters = int(total_itrs * 0.1)
    scheduler = utils.WarmupPolyLR(optimizer, total_itrs, warmup_iters=warmup_iters, power=0.9)

    if args.local_rank == 0:
        print("Dataset: %s, Train set: %d, Val set: %d, Test set: %d" %
              (opts.dataset.name, len(dataset_dict['train']), len(dataset_dict['val']), len(dataset_dict['test'])))

    max_iters = opts.train.train_epochs * len(train_loader)
    val_interval = max(100, max_iters // 10)
    metrics = StreamSegMetrics(sum(opts.num_classes), dataset=opts.dataset.name)

    train_sampler.set_epoch(0)

    if args.local_rank == 0:
        print(f"... train epoch : {opts.train.train_epochs} , iterations : {max_iters} , val_interval : {val_interval}")
    # Create a GradScaler for automatic mixed precision (AMP) training
    scaler = torch.cuda.amp.GradScaler(enabled=opts.amp)
    # Set up the loss function based on the configuration
    if opts.train.loss_type == 'bce_loss':
        criterion = utils.BCEWithLogitsLossWithIgnoreIndex(ignore_index=opts.dataset.ignore_index,
                                                           reduction='mean')
    elif opts.train.loss_type == 'ce_loss':
        class_weights = [0.2, 1, 2.1, 1.2, 9.2, 1.6, 7.8, 5.0, 20, 8.6, 8.9, 19]
        class_weights = [class_weights[i] for i in range(target_cls[-1] + 1)]
        print("class_weight", class_weights)
        class_weights = torch.tensor(class_weights).to(device)
        criterion = torch.nn.CrossEntropyLoss(ignore_index=opts.dataset.ignore_index, reduction='mean',
                                              weight=class_weights)

    criterion_KD = utils.loss.KnowledgeDistillationLoss(alpha=2.0)

    criterion = criterion.to(device)
    cur_epochs = 0
    avg_loss = AverageMeter()
    train_loader_iter = iter(train_loader)

    for n_iter in range(max_iters):
        try:
            inputs, labels, _, file_name = next(train_loader_iter)
        except StopIteration:
            train_sampler.set_epoch(n_iter)
            train_loader_iter = iter(train_loader)
            inputs, labels, _, file_name = next(train_loader_iter)
            cur_epochs += 1

        inputs = inputs.to(device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)
        origin_labels = labels.clone()

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=opts.amp):
            outputs, ret_features = model(inputs)
            lkd = torch.zeros(1).to(device)
            lcl = torch.zeros(1).to(device)

            if opts.curr_step > 0:
                with torch.no_grad():
                    outputs_prev, ret_features_prev = model_prev(inputs)
                    if opts.train.loss_type == 'bce_loss':
                        pred_prob = torch.sigmoid(outputs_prev).detach()
                    else:
                        pred_prob = torch.softmax(outputs_prev, 1).detach()

                pred_scores, pred_labels = torch.max(pred_prob, dim=1)
                # labels = torch.where((pred_scores >= opts.train.pseudo_thresh), pred_labels, labels)
                labels = torch.where(
                    (labels <= bg_label) & (pred_labels > bg_label) & (pred_scores >= opts.train.pseudo_thresh),
                    pred_labels,
                    labels)

                if opts.contrastive_learning:
                    CL_loss = image_contrastive_learning(file_name, ret_features['feature_out'],
                                                         ret_features_prev['feature_out'])
                    lcl += CL_loss * 1.0  # opts.weight_cl

                if opts.use_KD_layer_weight:
                    lamb = math.pow(opts.lamb, (cur_epochs / opts.train.train_epochs))
                    KD_loss_ret_l1 = lamb * criterion_KD(ret_features['feature'], ret_features_prev['feature'])
                    KD_loss_ret_out = criterion_KD(ret_features['feature_out'], ret_features_prev['feature_out'])
                    lkd = KD_loss_ret_out + KD_loss_ret_l1

            seg_loss = criterion(outputs, labels.type(torch.long))

            loss_total = seg_loss + lkd + lcl

        scaler.scale(loss_total).backward()
        scaler.step(optimizer)
        scheduler.step()
        avg_loss.update(loss_total.item())
        scaler.update()

        if (n_iter + 1) % opts.train.log_iters == 0 and args.local_rank == 0:
            delta, eta = cal_eta(time0, n_iter + 1, max_iters)
            lr = optimizer.param_groups[0]['lr']
            logging.info("[Epochs: %d Iter: %d] Elasped: %s; ETA: %s; LR: %.3e; loss: %f; KD_loss: %f; CL_loss: %f" % (
                cur_epochs, n_iter + 1, delta, eta, lr, avg_loss.avg, lkd.item(), lcl.item()))
            writer.add_scalar(f'loss/train_{opts.curr_step}', loss_total.item(), n_iter + 1)
            writer.add_scalar(f'lr/train_{opts.curr_step}', lr, n_iter + 1)

        if (n_iter) % val_interval == 0:
            if args.local_rank == 0:
                logging.info('Validating...')
            model.eval()
            val_score = validate(opts=opts, model=model, loader=val_loader,
                                 device=device, metrics=metrics, comment=f"val_{n_iter + 1}")

            if args.local_rank == 0:
                logging.info(metrics.to_str(val_score))
            model.train()

            writer.add_scalars(f'val/train_{opts.curr_step}', {"Overall Dice": val_score["Overall Dice"],
                                                               "Mean IoU": val_score["Mean IoU"]}, n_iter + 1)
            class_iou = list(val_score['Class IoU'].values())
            curr_score = np.mean(class_iou[curr_idx[0]:curr_idx[1]])
            if args.local_rank == 0:
                print("curr_val_score : %.4f" % (curr_score))

            if curr_score > best_score and args.local_rank == 0:  # save best model
                print("... save best ckpt : ", curr_score)
                best_score = curr_score
                save_ckpt(ckpt_str % (opts.train.backbone, opts.dataset.name, opts.task, opts.curr_step))

    if args.local_rank == 0:
        print("... Training Done")
    time.sleep(2)

    if opts.curr_step >= 0:
        if args.local_rank == 0:
            logging.info("... Testing Best Model")
        best_ckpt = ckpt_str % (opts.train.backbone, opts.dataset.name, opts.task, opts.curr_step)

        checkpoint = torch.load(best_ckpt, map_location=torch.device('cpu'))["model_state"]
        model.module.load_state_dict(checkpoint, strict=True)
        model.eval()
        test_score = validate(opts=opts, model=model, loader=test_loader,
                              device=device, metrics=metrics, comment=f"test")
        if args.local_rank == 0:
            logging.info(metrics.to_str(test_score))

        class_iou = list(test_score['Class IoU'].values())
        class_dice = list(test_score['Class Dice'].values())
        first_cls = len(get_tasks(opts.dataset.name, opts.task, 0))

        if args.local_rank == 0:
            logging.info(
                f"...from 1 to {first_cls - 1} : best/test_before_mIoU : %.6f" % np.mean(class_iou[1:first_cls]))
            logging.info(f"...from {first_cls} to {len(class_iou) - 1} best/test_after_mIoU : %.6f" % np.mean(
                class_iou[first_cls:]))
            logging.info(
                f"...from 1 to {first_cls - 1} : best/test_before_dice : %.6f" % np.mean(class_dice[1:first_cls]))
            logging.info(f"...from {first_cls} to {len(class_iou) - 1} best/test_after_dice : %.6f" % np.mean(
                class_dice[first_cls:]))


if __name__ == "__main__":

    args = parser.parse_args()
    opts = OmegaConf.load(args.config)
    random.seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    torch.manual_seed(opts.random_seed)
    torch.cuda.manual_seed_all(opts.random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    opts.dataset.batch_size = opts.dataset.batch_size // len(opts.gpu_ids)

    if args.local_rank == 0:
        setup_logger(filename=str(args.log) + '.log')
        logging.info('\nconfigs: %s' % opts)

    start_step = opts.curr_step
    total_step = len(get_tasks(opts.dataset.name, opts.task))

    torch.cuda.set_device(opts.gpu_ids[args.local_rank])
    dist.init_process_group(backend=args.backend, )
    for step in range(start_step, total_step):
        opts.curr_step = step
        train(opts=opts)
