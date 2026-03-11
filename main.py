"""
 * @Author: YBIO
"""
from tqdm import tqdm
import network
import utils
import os
import time
import random
import argparse
import numpy as np
import math
from torch.utils import data
from datasets import VOCSegmentation, ISPRSSegmentation
from utils import ext_transforms as et
from metrics import StreamSegMetrics
import torch
import torch.nn as nn
from utils.utils import AverageMeter
from utils.tasks import get_tasks
from utils.contrastive_learning import image_contrastive_learning
from PIL import Image
from tensorboardX import SummaryWriter
import datetime

torch.backends.cudnn.benchmark = True


def get_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default='/path/to/data')
    parser.add_argument("--dataset", type=str, default='ISPRS')
    parser.add_argument("--num_classes", type=int, default=None)
    parser.add_argument("--model", type=str, default='deeplabv3_resnet101')
    parser.add_argument("--separable_conv", action='store_true', default=False)
    parser.add_argument("--output_stride", type=int, default=16)
    parser.add_argument("--cutout", action="store_true", default=False)
    parser.add_argument("--cutmix", action="store_true", default=False)
    parser.add_argument("--mixup", action="store_true", default=False)
    parser.add_argument("--amp", action='store_true', default=False)
    parser.add_argument("--test_only", action='store_true', default=False)
    parser.add_argument("--train_epoch", type=int, default=50)
    parser.add_argument("--curr_itrs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lr_policy", type=str, default='warm_poly')
    parser.add_argument("--step_size", type=int, default=10000)
    parser.add_argument("--crop_val", action='store_true', default=False)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=4)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--ckpt", default=None, type=str)
    parser.add_argument("--loss_type", type=str, default='bce_loss')
    parser.add_argument("--KD_loss_type", type=str, default='KLDiv_loss')
    parser.add_argument("--use_KD_layer_weight", action='store_true', default=False)
    parser.add_argument("--KD_outlogits", action='store_true', default=False)
    parser.add_argument("--use_KD_class_weight", action='store_true', default=False)
    parser.add_argument('--lamb', type=float, default=1.0)
    parser.add_argument("--gpu_id", type=str, default='0')
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--random_seed", type=int, default=1)
    parser.add_argument("--print_interval", type=int, default=200)
    parser.add_argument("--val_interval", type=int, default=200)
    parser.add_argument("--pseudo", action='store_true', default=False)
    parser.add_argument("--pseudo_thresh", type=float, default=0.7)
    parser.add_argument("--task", type=str, default='15-1')
    parser.add_argument("--curr_step", type=int)
    parser.add_argument("--overlap", action='store_true')
    parser.add_argument("--freeze", action='store_true')
    parser.add_argument("--bn_freeze", action='store_true')
    parser.add_argument("--w_transfer", action='store_true')
    parser.add_argument("--unknown", action='store_true')
    parser.add_argument("--contrastive_learning", action='store_true', default=False)
    parser.add_argument("--name", type=str, default='None', help="name of the run")
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument("--load_step", type=int, default=0)
    parser.add_argument("--generate", action='store_true', default=False)
    parser.add_argument("--ddpm_root", type=str, default=None)
    parser.add_argument("--weight_cl", type=float, default=1.0)
    parser.add_argument("--weight_KD", type=float, default=1.0)

    return parser


def get_dataset(opts):
    train_transform = et.ExtCompose([
        et.ExtRandomCrop(size=(opts.crop_size, opts.crop_size)),
        et.ExtRandomHorizontalFlip(),
        et.ExtToTensor(),
        et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])])
    if opts.crop_val:
        val_transform = et.ExtCompose([
            et.ExtResize(opts.crop_size),
            et.ExtCenterCrop(opts.crop_size),
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])])
    else:
        val_transform = et.ExtCompose([
            et.ExtToTensor(),
            et.ExtNormalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])])
    if opts.dataset == 'ISPRS':
        dataset = ISPRSSegmentation
    elif opts.dataset == 'dresden':
        dataset = VOCSegmentation
    else:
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
        for i, (images, labels, _, name) in enumerate(tqdm(loader)):
            images = images.to(device, dtype=torch.float32, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)
            ret_features, outputs = model(images)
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

            if opts.loss_type == 'bce_loss':
                outputs = torch.sigmoid(outputs)
            elif opts.loss_type == 'focal_loss':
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
            file_path = f"runs/{opts.dataset}/{opts.task}_{opts.name}_{opts.curr_time}"
            if not os.path.exists(file_path):
                os.makedirs(file_path)
            show_image_all.save(f"runs/{opts.dataset}/{opts.task}_{opts.name}_{opts.curr_time}/{comment}_{i}.jpg")
            print(f"save image runs/{opts.dataset}/{opts.task}_{opts.name}_{opts.curr_time}/{comment}_{i}.jpg")
        score = metrics.get_results()
    return score


def main(opts):
    print('Start training...')
    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    bn_freeze = opts.bn_freeze if opts.curr_step > 0 else False
    opts.target_cls = get_tasks(opts.dataset, opts.task, opts.curr_step)
    opts.num_classes = [len(get_tasks(opts.dataset, opts.task, step)) for step in range(opts.curr_step + 1)]
    if opts.unknown:
        opts.num_classes = [1, 1, opts.num_classes[0] - 1] + opts.num_classes[1:]
    fg_idx = 1 if opts.unknown else 0
    curr_idx = [
        sum(len(get_tasks(opts.dataset, opts.task, step)) for step in range(opts.curr_step)),
        sum(len(get_tasks(opts.dataset, opts.task, step)) for step in range(opts.curr_step + 1))
    ]
    print('Current index: ', curr_idx)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    random.seed(opts.random_seed)
    model_map = {
        'deeplabv3_resnet101': network.deeplabv3_resnet101,
        'deeplabv3_resnet50': network.deeplabv3_resnet50,
    }
    model = model_map[opts.model](num_classes=opts.num_classes, output_stride=opts.output_stride, bn_freeze=bn_freeze)
    if opts.separable_conv and 'plus' in opts.model:
        network.convert_to_separable_conv(model.classifier)
    utils.set_bn_momentum(model.backbone, momentum=0.01)
    if opts.curr_step > 0:
        model_prev = model_map[opts.model](num_classes=opts.num_classes[:-1], output_stride=opts.output_stride,
                                           bn_freeze=bn_freeze)
        if opts.separable_conv and 'plus' in opts.model:
            network.convert_to_separable_conv(model_prev.classifier)
        utils.set_bn_momentum(model_prev.backbone, momentum=0.01)
    else:
        model_prev = None
    metrics = StreamSegMetrics(sum(opts.num_classes) - 1 if opts.unknown else sum(opts.num_classes),
                               dataset=opts.dataset)
    if opts.freeze and opts.curr_step > 0:
        for param in model_prev.parameters():
            param.requires_grad = False
        for param in model.parameters():
            param.requires_grad = False
        for param in model.classifier.head[-1].parameters():
            param.requires_grad = True
        training_params = [{'params': model.classifier.head[-1].parameters(), 'lr': opts.lr}]
        if opts.unknown:
            for param in model.classifier.head[0].parameters():
                param.requires_grad = True
            training_params.append({'params': model.classifier.head[0].parameters(), 'lr': opts.lr})
            for param in model.classifier.head[1].parameters():
                param.requires_grad = True
            training_params.append({'params': model.classifier.head[1].parameters(), 'lr': opts.lr * 1e-4})
    else:
        training_params = [{'params': model.backbone.parameters(), 'lr': 0.001},
                           {'params': model.classifier.parameters(), 'lr': 0.01}]
    optimizer = torch.optim.SGD(params=training_params,
                                lr=opts.lr,
                                momentum=0.9,
                                weight_decay=opts.weight_decay,
                                nesterov=True)
    print('Optimizer: ', optimizer)

    def save_ckpt(path):
        torch.save({
            "model_state": model.module.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_score": best_score,
        }, path)

    utils.mkdir('checkpoints')
    best_score = -1
    cur_itrs = 0
    cur_epochs = 0
    ckpt_str = "checkpoints/%s_%s_%s_step_%d_%s_weight.pth"
    if opts.load is not None and opts.curr_step == opts.load_step:
        opts.ckpt = opts.load
    else:
        if opts.curr_step > 0:
            opts.ckpt = ckpt_str % (opts.model, opts.dataset, opts.task, opts.curr_step - 1, opts.name)
    if opts.ckpt is not None and os.path.isfile(opts.ckpt):
        checkpoint = torch.load(opts.ckpt, map_location=torch.device('cpu'))["model_state"]
        model_prev.load_state_dict(checkpoint, strict=True)
        if opts.w_transfer:
            curr_head_num = len(model.classifier.head) - 1
            checkpoint[f"classifier.head.{curr_head_num}.0.weight"] = checkpoint["classifier.head.0.0.weight"]
            checkpoint[f"classifier.head.{curr_head_num}.1.weight"] = checkpoint["classifier.head.0.1.weight"]
            checkpoint[f"classifier.head.{curr_head_num}.1.bias"] = checkpoint["classifier.head.0.1.bias"]
            checkpoint[f"classifier.head.{curr_head_num}.1.running_mean"] = checkpoint[
                "classifier.head.0.1.running_mean"]
            checkpoint[f"classifier.head.{curr_head_num}.1.running_var"] = checkpoint["classifier.head.0.1.running_var"]
            last_conv_weight = model.state_dict()[f"classifier.head.{curr_head_num}.3.weight"]
            last_conv_bias = model.state_dict()[f"classifier.head.{curr_head_num}.3.bias"]
            for i in range(opts.num_classes[-1]):
                last_conv_weight[i] = checkpoint["classifier.head.0.3.weight"]
                last_conv_bias[i] = checkpoint["classifier.head.0.3.bias"]
            checkpoint[f"classifier.head.{curr_head_num}.3.weight"] = last_conv_weight
            checkpoint[f"classifier.head.{curr_head_num}.3.bias"] = last_conv_bias
        model.load_state_dict(checkpoint, strict=False)
        print('Load checkpoint from %s' % opts.ckpt)
        del checkpoint
    model = nn.DataParallel(model)
    model = model.to(device)
    model.train()
    if opts.curr_step > 0:
        model_prev = nn.DataParallel(model_prev)
        model_prev = model_prev.to(device)
        model_prev.eval()
    if not opts.crop_val:
        opts.val_batch_size = 1

    dataset_dict = get_dataset(opts)
    print('Load dataset...')
    train_loader = data.DataLoader(
        dataset_dict['train'], batch_size=opts.batch_size, shuffle=True, num_workers=max(1, opts.batch_size // 2),
        pin_memory=True, drop_last=True)
    print('Length of train_loader: ', len(train_loader))
    val_loader = data.DataLoader(
        dataset_dict['val'], batch_size=opts.val_batch_size, shuffle=False, num_workers=4, pin_memory=True)
    print('Length of val_loader: ', len(val_loader))
    test_loader = data.DataLoader(
        dataset_dict['test'], batch_size=opts.val_batch_size, shuffle=False, num_workers=4, pin_memory=True)
    print('Length of test_loader: ', len(test_loader))
    total_itrs = opts.train_epoch * len(train_loader)
    val_interval = max(200, total_itrs // 10)
    class_weights = [0.2, 1, 2.1, 1.2, 9.2, 1.6, 7.8, 5.0, 20, 8.6, 8.9, 19]
    class_weights = [class_weights[i] for i in range(opts.target_cls[-1] + 1)]
    print("class_weight", class_weights)
    class_weights = torch.tensor(class_weights).to(device)
    if opts.test_only:
        model.eval()
        test_score = validate(opts=opts, model=model, loader=test_loader,
                              device=device, metrics=metrics)
        print(metrics.to_str(test_score))
        class_iou = list(test_score['Class IoU'].values())
        first_cls = len(get_tasks(opts.dataset, opts.task, 0))
        print(f"0-{first_cls - 1}: mIoU : %.6f" % np.mean(class_iou[:first_cls]))
        print(f"0-{first_cls} {len(class_iou) - 1}: mIoU: %.6f" % np.mean(class_iou[first_cls:]))
        return
    if opts.lr_policy == 'poly':
        scheduler = utils.PolyLR(optimizer, total_itrs, power=0.9)
    elif opts.lr_policy == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=opts.step_size, gamma=0.1)
    elif opts.lr_policy == 'warm_poly':
        warmup_iters = int(total_itrs * 0.1)
        scheduler = utils.WarmupPolyLR(optimizer, total_itrs, warmup_iters=warmup_iters, power=0.9)
    if opts.loss_type == 'focal_loss':
        criterion = utils.FocalLoss(ignore_index=255, size_average=True, alpha=class_weights, gamma=2.0)
    elif opts.loss_type == 'w_dice_loss':
        criterion = utils.WeightedDiceLoss(weights=class_weights)
    elif opts.loss_type == 'dice_loss':
        criterion = utils.WeightedDiceLoss()
    elif opts.loss_type == 'wce_loss':
        criterion = nn.CrossEntropyLoss(ignore_index=255, reduction='mean', weight=class_weights)
    elif opts.loss_type == 'bce_loss':
        criterion = utils.BCEWithLogitsLossWithIgnoreIndex(ignore_index=255, reduction='mean')
    elif opts.loss_type == 'lovasz_loss':
        criterion = utils.lovasz_losses.lovasz_softmax
    else:
        raise NotImplementedError
    if opts.KD_loss_type == 'KLDiv_loss':
        criterion_KD = torch.nn.KLDivLoss(size_average=True, reduce=True)
    elif opts.KD_loss_type == 'KD_loss':
        criterion_KD = utils.loss.KnowledgeDistillationLoss(alpha=2.0)
    else:
        raise NotImplementedError
    if opts.use_KD_layer_weight:
        KD_layer_weight = {'l1': 0.5, 'l2': 1.0, 'l3': 2.0, 'out': 1.0}
    scaler = torch.cuda.amp.GradScaler(enabled=opts.amp)
    avg_loss = AverageMeter()
    avg_time = AverageMeter()
    avg_KD_loss_ret = AverageMeter()
    avg_CL_loss = AverageMeter()
    KD_loss_ret = torch.tensor(0.)
    KD_loss_ret_l1 = torch.tensor(0.)
    KD_loss_ret_l2 = torch.tensor(0.)
    KD_loss_ret_l3 = torch.tensor(0.)
    KD_loss_ret_out = torch.tensor(0.)
    KD_loss_outlogits = torch.tensor(0.)
    CL_loss = torch.tensor(0.)
    model.train()
    save_ckpt(ckpt_str % (opts.model, opts.dataset, opts.task, opts.curr_step, opts.name))
    opts.curr_time = datetime.datetime.now().strftime("%H%M")
    tb = SummaryWriter(f"runs/{opts.dataset}/{opts.task}_{opts.name}_{opts.curr_time}",
                       comment=f"curr_step: {opts.curr_step}")
    while cur_itrs < total_itrs:
        cur_itrs += 1
        optimizer.zero_grad()
        end_time = time.time()
        try:
            images, labels, _, file_name = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, labels, _, file_name = next(train_iter)
            cur_epochs += 1
            avg_loss.reset()
            avg_time.reset()
            avg_KD_loss_ret.reset()
            avg_CL_loss.reset()
        images = images.to(device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)
        if opts.cutout and random.random() > 0.5:
            cutout_func = et.Cutout(1, 16)
            for i in range(opts.batch_size):
                images[i] = cutout_func(images[i])
                labels[i] = cutout_func(labels[i])
        with torch.cuda.amp.autocast(enabled=opts.amp):
            ret_features, outputs = model(images)
            if model_prev is not None and opts.curr_step > 0:
                with torch.no_grad():
                    ret_features_prev, outputs_prev = model_prev(images)
                if opts.contrastive_learning:
                    CL_loss = image_contrastive_learning(file_name, ret_features['feature_out'],
                                                         ret_features_prev['feature_out'])
                lamb = math.pow(opts.lamb, (cur_epochs / opts.train_epoch))
                if opts.use_KD_layer_weight:
                    KD_loss_ret_l1 = KD_layer_weight['l1'] * lamb * criterion_KD(ret_features['feature_l1'],
                                                                                 ret_features_prev['feature_l1'])
                    KD_loss_ret_l2 = KD_layer_weight['l2'] * lamb * criterion_KD(ret_features['feature_l2'],
                                                                                 ret_features_prev['feature_l2'])
                    KD_loss_ret_l3 = KD_layer_weight['l3'] * lamb * criterion_KD(ret_features['feature_l3'],
                                                                                 ret_features_prev['feature_l3'])
                    KD_loss_ret_out = KD_layer_weight['out'] * criterion_KD(ret_features['feature_out'],
                                                                            ret_features_prev['feature_out'])
                    KD_loss_ret = KD_loss_ret_l1 + KD_loss_ret_l2 + KD_loss_ret_l3 + KD_loss_ret_out
            if opts.pseudo and opts.curr_step > 0:
                with torch.no_grad():
                    ret_features_prev, outputs_prev = model_prev(images)
                if opts.loss_type == 'bce_loss':
                    pred_prob = torch.sigmoid(outputs_prev).detach()
                else:
                    pred_prob = torch.softmax(outputs_prev, 1).detach()
                pred_scores, pred_labels = torch.max(pred_prob, dim=1)
                pseudo_labels = torch.where(
                    (labels <= fg_idx) & (pred_labels > fg_idx) & (pred_scores >= opts.pseudo_thresh), pred_labels,
                    labels)
                if cur_itrs % val_interval == 0:
                    outputs_pred = torch.argmax(outputs[0].detach(), dim=0).cpu().numpy()
                    image = images[0].cpu().numpy().transpose(1, 2, 0)
                    image = (image - image.min()) / (image.max() - image.min()) * 255
                    pseudo_labels_np = pseudo_labels[0].cpu().numpy()
                    color_pseudo = np.zeros(pseudo_labels_np.shape + (3,))
                    color_pred = np.zeros(outputs_pred.shape + (3,))
                    for key, color in color_map.items():
                        color_pseudo[pseudo_labels_np == key] = color
                        color_pred[outputs_pred == key] = color
                    show_image = np.concatenate([image, color_pred, color_pseudo], axis=1)
                    show_image = Image.fromarray(show_image.astype(np.uint8))
                    show_image.save(
                        f"runs/{opts.dataset}/{opts.task}_{opts.name}_{opts.curr_time}/pseudo_{cur_itrs}.png")
                    print(
                        f"save image runs/{opts.dataset}/{opts.task}_{opts.name}_{opts.curr_time}/pseudo_{cur_itrs}.png")
                loss = criterion(outputs, pseudo_labels)
            else:
                loss = criterion(outputs, labels)
        if opts.contrastive_learning:
            loss += CL_loss * opts.weight_cl
        if model_prev is not None and opts.curr_step > 0 and opts.use_KD_layer_weight:
            loss += KD_loss_ret * opts.weight_KD
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        avg_loss.update(loss.item())
        avg_time.update(time.time() - end_time)
        end_time = time.time()

        if (cur_itrs) % 10 == 0:
            print("[%s / step %d] Epoch %d, Itrs %d/%d, Loss=%6f, Time=%.2f , LR=%.8f" %
                  (opts.task, opts.curr_step, cur_epochs, cur_itrs, total_itrs,
                   avg_loss.avg, avg_time.avg * 1000, optimizer.param_groups[0]['lr']))
            tb.add_scalar('Loss', avg_loss.avg, cur_itrs)

        if val_interval > 0 and cur_itrs % val_interval == 0:
            # validation in every train_interval
            print("result in training set...")
            model.eval()
            train_val_score = validate(opts=opts, model=model, loader=train_loader,
                                       device=device, metrics=metrics, comment=f"train_{cur_itrs}")
            print(metrics.to_str(train_val_score))
            class_iou = list(train_val_score['Class IoU'].values())
            train_val_score = np.mean(class_iou[curr_idx[0]:curr_idx[1]] + [class_iou[0]])
            for i in range(len(class_iou)):
                tb.add_scalar(f'train_iou/{i}', class_iou[i], cur_itrs)
            tb.add_scalar('train_res_mean', train_val_score, cur_itrs)

            # validation in every val_interval
            print("validation...")
            model.eval()
            val_score = validate(opts=opts, model=model, loader=val_loader,
                                 device=device, metrics=metrics, comment=f"val_{cur_itrs}")
            print(metrics.to_str(val_score))
            model.train()
            class_iou = list(val_score['Class IoU'].values())
            val_score = np.mean(class_iou[curr_idx[0]:curr_idx[1]] + [class_iou[0]])
            curr_score = np.mean(class_iou[curr_idx[0]:curr_idx[1]])
            tb.add_scalar('val_res_mean', val_score, cur_itrs)
            for i in range(len(class_iou)):
                tb.add_scalar(f'val_iou/{i}', class_iou[i], cur_itrs)

            if curr_score > best_score:
                best_score = curr_score
                save_ckpt(ckpt_str % (opts.model, opts.dataset, opts.task, opts.curr_step, opts.name))

    print("... Training Done")

    if opts.curr_step >= 0:
        print("... Testing Best Model")
        best_ckpt = ckpt_str % (opts.model, opts.dataset, opts.task, opts.curr_step, opts.name)
        print("... load best ckpt : ", best_ckpt)
        checkpoint = torch.load(best_ckpt, map_location=torch.device('cpu'))
        model.module.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        test_score = validate(opts=opts, model=model, loader=test_loader,
                              device=device, metrics=metrics, comment='test')
        print(metrics.to_str(test_score))
        class_iou = list(test_score['Class IoU'].values())
        class_dice = list(test_score['Class Dice'].values())
        first_cls = len(get_tasks(opts.dataset, opts.task, 0))
        print(f" 1 - {first_cls - 1} : mIoU : %.6f, mDice : %.6f" % (
            np.mean(class_iou[1:first_cls]), np.mean(class_dice[1:first_cls])))
        print(f" {first_cls} - {len(class_iou) - 1}: mIoU : %.6f, mDice : %.6f" % (
            np.mean(class_iou[first_cls:]), np.mean(class_dice[first_cls:])))
        print(f" all_miou : %.6f" % np.mean(class_iou[1:]))
        print(f" all_mdice : %.6f" % np.mean(class_dice[1:]))


if __name__ == '__main__':
    opts = get_argparser().parse_args()
    if opts.load_step == 0:
        start_step = 0
    else:
        start_step = opts.load_step
    total_step = len(get_tasks(opts.dataset, opts.task))
    for step in range(start_step, total_step):
        opts.curr_step = step
        main(opts)
