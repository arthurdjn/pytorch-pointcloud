"""Functional API of the losses: the tensor function of every themed module, re-exported here in the spirit of
`torch.nn.functional`. Tensors in, tensors out, no state, no reduction unless the docstring says so."""

from .assignment import assignment_negative_log_likelihood
from .centerpoint import center_regression_loss, iou_prediction_loss
from .chamfer import chamfer_distance
from .circle import weighted_circle_loss
from .corner import corner_loss
from .focal import gaussian_focal_loss, one_hot_foreground, poly1_focal_loss, sigmoid_focal_loss
from .iou import box_iou_loss
from .kpconv import kpconv_deform_regularizer
from .lovasz import lovasz_softmax
from .mask import (
    dice_loss,
    mask_matching_cost,
    mask_score_loss,
    pairwise_binary_cross_entropy_with_logits,
    pairwise_dice_loss,
)
from .matching import hungarian_match, hungarian_match_batched
from .roi_head import roi_box_loss, roi_head_loss
from .tnet import tnet_orthogonality_regularizer

__all__ = [
    "assignment_negative_log_likelihood",
    "box_iou_loss",
    "center_regression_loss",
    "chamfer_distance",
    "corner_loss",
    "dice_loss",
    "gaussian_focal_loss",
    "hungarian_match",
    "hungarian_match_batched",
    "iou_prediction_loss",
    "kpconv_deform_regularizer",
    "lovasz_softmax",
    "mask_matching_cost",
    "mask_score_loss",
    "one_hot_foreground",
    "pairwise_binary_cross_entropy_with_logits",
    "pairwise_dice_loss",
    "poly1_focal_loss",
    "roi_box_loss",
    "roi_head_loss",
    "sigmoid_focal_loss",
    "tnet_orthogonality_regularizer",
    "weighted_circle_loss",
]
