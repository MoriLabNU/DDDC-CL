'''
 * @Author: YBIO
 * @Date: 2022-05-07 19:07:31 
 * @Last Modified by:   YBIO 
 * @Last Modified time: 2022-05-07 19:07:31 
 '''
import torch.nn as nn
import torch.nn.functional as F
import torch

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, size_average=True, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.alpha = alpha if alpha is not None else torch.tensor(1.0)  # Can be a tensor
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.size_average = size_average

    def forward(self, inputs, targets):
        # Compute the cross entropy loss element-wise
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=self.ignore_index)

        # Convert alpha to a tensor if it isn't already, matching device and dtype of inputs
        if isinstance(self.alpha, torch.Tensor):
            alpha = self.alpha.to(inputs.device).to(inputs.dtype)
        else:
            alpha = torch.tensor(self.alpha, device=inputs.device, dtype=inputs.dtype)

        # Create a tensor of alphas by selecting the alpha for each pixel according to its class label in targets
        alpha = alpha[targets]

        # Generate a mask to zero out the ignored elements in the loss
        mask = (targets != self.ignore_index).float()

        # Apply the mask to the computed cross-entropy loss
        ce_loss_masked = ce_loss * mask

        # Compute the probability of correct classification
        pt = torch.exp(-ce_loss_masked)

        # Calculate the focal component
        focal_component = (1 - pt) ** self.gamma

        # Calculate the final focal loss
        focal_loss = alpha * focal_component * ce_loss_masked

        # Sum or average the loss based on the size_average parameter
        if self.size_average:
            # Avoid division by zero by summing over the focal loss and dividing by the number of non-ignored elements
            return focal_loss.sum() / mask.sum() if mask.sum() > 0 else focal_loss.sum()
        else:
            return focal_loss.sum()
        
        
class BCEWithLogitsLossWithIgnoreIndex(nn.Module):
    def __init__(self, reduction='mean', ignore_index=255):
        super().__init__()
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, inputs, targets, weight=None):
        # inputs of size B x C x H x W
        n_cl = torch.tensor(inputs.shape[1]).to(inputs.device)
        labels_new = torch.where(targets != self.ignore_index, targets, n_cl)
        # replace ignore with numclasses + 1 (to enable one hot and then remove it)
        targets = F.one_hot(labels_new, inputs.shape[1] + 1).float().permute(0, 3, 1, 2)
        targets = targets[:, :inputs.shape[1], :, :]  # remove 255 from 1hot
        # targets is B x C x H x W so shape[1] is C

        loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # loss has shape B x C x H x W
        loss = loss.sum(dim=1)  # sum the contributions of the classes
        
        if weight is not None:
            loss = loss * weight
        
        if self.reduction == 'mean':
            return torch.masked_select(loss, targets.sum(dim=1) != 0).mean()
        elif self.reduction == 'sum':
            return torch.masked_select(loss, targets.sum(dim=1) != 0).sum()
        else:
            return loss * targets.sum(dim=1)


class WeightedDiceLoss(nn.Module):
    def __init__(self, weights=None, smooth=1e-6):
        super(WeightedDiceLoss, self).__init__()
        self.weights = weights  # Tensor of weights for each class
        self.smooth = smooth  # Small value to avoid division by zero

    def forward(self, inputs, targets):
        # Ensure the inputs are in the range [0, 1] (i.e., softmax or sigmoid output)
        inputs = torch.sigmoid(inputs)

        # Convert targets to one-hot encoding
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).permute(0, 3, 1, 2).float()

        # Apply weights to each class
        if self.weights is not None:
            self.weights = self.weights.to(inputs.device).view(1, -1, 1, 1)  # Reshape for broadcasting
            inputs = inputs * self.weights
            targets_one_hot = targets_one_hot * self.weights

        # Calculate per-channel Dice coefficient
        intersection = torch.sum(inputs * targets_one_hot, dim=(2, 3))
        cardinality = torch.sum(inputs + targets_one_hot, dim=(2, 3))

        # Calculate Dice loss
        dice_loss = (1 - (2. * intersection + self.smooth) / (cardinality + self.smooth)).mean()

        return dice_loss


class KnowledgeDistillationLoss(nn.Module):

    def __init__(self, reduction='mean', alpha=1., kd_cil_weights=False):
        super().__init__()
        self.reduction = reduction
        self.alpha = alpha
        self.kd_cil_weights = kd_cil_weights

    def forward(self, inputs, targets, mask=None):
        inputs = inputs.narrow(1, 0, targets.shape[1])

        outputs = torch.log_softmax(inputs, dim=1)
        labels = torch.softmax(targets * self.alpha, dim=1)

        loss = (outputs * labels).mean(dim=1)
        if self.kd_cil_weights:
            w = -(torch.softmax(targets, dim=1) * torch.log_softmax(targets, dim=1)).sum(dim=1) + 1.0
            loss = loss * w[:, None]

        if mask is not None:
            loss = loss * mask.float()

        if self.reduction == 'mean':
            outputs = -torch.mean(loss)
        elif self.reduction == 'sum':
            outputs = -torch.sum(loss)
        else:
            outputs = -loss

        return outputs


## use example:
# criterion = CircleLoss(m=0.25, gamma=256)
# circle_loss = criterion(convert_label_to_similarity(pred, label))
class CircleLoss(nn.Module):
    def __init__(self, m: float, gamma: float) -> None:
        super(CircleLoss, self).__init__()
        self.m = m
        self.gamma = gamma
        self.soft_plus = nn.Softplus()

    def forward(self, sp: torch.tensor, sn: torch.tensor) -> torch.tensor:
        ap = torch.clamp_min(- sp.detach() + 1 + self.m, min=0.)
        an = torch.clamp_min(sn.detach() + self.m, min=0.)

        delta_p = 1 - self.m
        delta_n = self.m

        logit_p = - ap * (sp - delta_p) * self.gamma
        logit_n = an * (sn - delta_n) * self.gamma

        loss = self.soft_plus(torch.logsumexp(logit_n, dim=0) + torch.logsumexp(logit_p, dim=0))

        return loss


def convert_label_to_similarity(normed_feature: torch.tensor, label: torch.tensor):
    similarity_matrix = normed_feature @ normed_feature.transpose(1, 0)
    label_matrix = label.unsqueeze(1) == label.unsqueeze(0)

    positive_matrix = label_matrix.triu(diagonal=1)
    negative_matrix = label_matrix.logical_not().triu(diagonal=1)

    similarity_matrix = similarity_matrix.view(-1)
    positive_matrix = positive_matrix.view(-1)
    negative_matrix = negative_matrix.view(-1)
    return similarity_matrix[positive_matrix], similarity_matrix[negative_matrix]



class ContrastiveLoss(nn.Module):
    def __init__(self, batch_size, device='cuda', temperature=0.5):
        super().__init__()
        self.batch_size = batch_size
        self.register_buffer("temperature", torch.tensor(temperature).to(device))	
        self.register_buffer("negatives_mask", (~torch.eye(batch_size * 2, batch_size * 2, dtype=bool).to(device)).float())	
        
    def forward(self, emb_i, emb_j):		
        z_i = F.normalize(emb_i, dim=1)     # (bs, dim)  --->  (bs, dim)
        z_j = F.normalize(emb_j, dim=1)     # (bs, dim)  --->  (bs, dim)

        representations = torch.cat([z_i, z_j], dim=0)         
        similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)    
        
        sim_ij = torch.diag(similarity_matrix, self.batch_size)         # bs
        sim_ji = torch.diag(similarity_matrix, -self.batch_size)        # bs
        positives = torch.cat([sim_ij, sim_ji], dim=0)                  # 2*bs
        
        nominator = torch.exp(positives / self.temperature)             # 2*bs
        denominator = self.negatives_mask * torch.exp(similarity_matrix / self.temperature)             # 2*bs, 2*bs
    
        loss_partial = -torch.log(nominator / torch.sum(denominator, dim=1))        # 2*bs
        loss = torch.sum(loss_partial) / (2 * self.batch_size)
        return loss




