import torch
import torch.nn as nn
import torch.nn.functional as F
import random


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    def forward(self, feat_q, feat_k, feat_neg):
        batch_size = feat_q.shape[0]
        dim = feat_q.shape[1]

        # Reshape and normalize features
        feat_q = feat_q.view(batch_size, dim, -1).permute(0, 2, 1)
        feat_k = feat_k.view(batch_size, dim, -1).permute(0, 2, 1)
        feat_neg = feat_neg.view(-1, dim).repeat(batch_size, 1, 1)

        feat_q = F.normalize(feat_q, dim=-1, p=2)
        feat_k = F.normalize(feat_k, dim=-1, p=2)
        feat_neg = F.normalize(feat_neg, dim=-1, p=2)
        feat_k = feat_k.detach()
        feat_neg = feat_neg.detach()

        # pos logit
        l_pos = torch.bmm(feat_q, feat_k.transpose(1, 2)).view(-1, 1)

        # neg logit
        l_neg = torch.bmm(feat_q, feat_neg.transpose(1, 2)).view(batch_size, -1)

        out = torch.cat((l_pos, l_neg), dim=1) / self.temperature

        loss = self.cross_entropy_loss(out, torch.zeros(out.size(0), dtype=torch.long, device=feat_q.device))

        return loss


# image_contrastive_learning_triplet
def image_contrastive_learning(file_name, feature: torch.tensor, feature_prev: torch.tensor):
    '''
    Args:
        file_name: filename       : [b, curr_numclass, h, w] ?
        feature: embedding in t-step           : [b, 2048, 33, 33]
        feature_prev: embedding in t-1 step    : [b, 2048, 33, 33]

    return:
        contrastive loss
    '''
    criterion = nn.TripletMarginLoss(margin=1.0, p=2.0, eps=1e-06, swap=False, size_average=None, reduce=None,
                                     reduction='mean')

    imgsize = 2

    feature = F.interpolate(feature, size=imgsize, mode='bilinear', align_corners=False)
    feature_prev = F.interpolate(feature_prev, size=imgsize, mode='bilinear', align_corners=False)
    feature = feature[:, :256, :, :]
    feature_prev = feature_prev[:, :256, :, :]

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    num = feature.size(0)

    real_image_list = []
    generated_image_list = []
    for i in range(num):
        if 255 == file_name[1][i]:
            generated_image_list.append(i)
        else:
            real_image_list.append(i)
    contrastive_loss = torch.tensor(0.).to(device)
    if len(real_image_list) == 0 or len(generated_image_list) == 0:
        return contrastive_loss

    losses = []
    for i in real_image_list:
        class_embedding_anchor = feature[i]
        class_embedding_anchor = class_embedding_anchor.to(device)

        class_embedding_positive = feature_prev[i]
        class_embedding_positive = class_embedding_positive.to(device)

        # choose a random generated image
        j = random.choice(generated_image_list)
        class_embedding_negative = feature[j]
        class_embedding_negative = class_embedding_negative.to(device)

        loss = criterion(class_embedding_anchor.unsqueeze(0), class_embedding_positive.unsqueeze(0),
                         class_embedding_negative.unsqueeze(0))
        losses.append(loss)

    contrastive_loss = torch.mean(torch.stack(losses))

    return contrastive_loss


# image_contrastive_learning_ce
def image_contrastive_learning_ce(file_name, feature: torch.tensor, feature_prev: torch.tensor):
    '''
    Args:
        file_name: filename or labels: [b] (assuming it's a list or tensor of length b)
        feature: embedding in t-step           : [b, 2048, 33, 33]
        feature_prev: embedding in t-1 step    : [b, 2048, 33, 33]

    Return:
        contrastive loss
    '''
    criterion = ContrastiveLoss(temperature=0.5)

    imgsize = 1

    feature = F.interpolate(feature, size=imgsize, mode='bilinear', align_corners=False)
    feature_prev = F.interpolate(feature_prev, size=imgsize, mode='bilinear', align_corners=False)
    feature = feature[:, :256, :, :]
    feature_prev = feature_prev[:, :256, :, :]

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    feature = feature.to(device)
    feature_prev = feature_prev.to(device)

    num = feature.size(0)

    real_image_list = []
    generated_image_list = []
    for i in range(num):
        if 255 == file_name[1][i]:
            generated_image_list.append(i)
        else:
            real_image_list.append(i)

    if len(real_image_list) == 0 or len(generated_image_list) == 0:
        return torch.tensor(0., device=device)

    losses = []
    for i in real_image_list:
        class_embedding_anchor = feature[i].unsqueeze(0)
        class_embedding_positive = feature_prev[i].unsqueeze(0)

        # use all generated images as negative samples
        negative_samples = feature[generated_image_list]

        # Ensure pairs of positive samples and negative samples
        loss = criterion(class_embedding_anchor, class_embedding_positive, negative_samples)
        losses.append(loss)

    contrastive_loss = torch.mean(torch.stack(losses))
    return contrastive_loss
