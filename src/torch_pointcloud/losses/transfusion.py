r"""Loss of the query-based `TransFusionHead`: Hungarian-matched query targets and a dense center heatmap."""

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from torch_pointcloud.layers.transfusion_head import TransFusionHeadOutput
from torch_pointcloud.losses._utils import unbatch_boxes
from torch_pointcloud.losses.focal import gaussian_focal_loss, sigmoid_focal_loss
from torch_pointcloud.losses.matching import hungarian_match_batched
from torch_pointcloud.ops.box3d import boxes_iou3d
from torch_pointcloud.ops.heatmap import decode_query_codes, draw_heatmap_targets

_LOG_EPS = 1e-12


class TransFusionHeadLoss(nn.Module):
    r"""Loss of the `TransFusionHead` (dense heatmap, matched classification, box, IoU rescore).

    Reference: :arxiv: [TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection with Transformers](https://arxiv.org/abs/2203.11496) (Bai et al., 2022).

    The head predicts a dense per-class BEV heatmap plus a fixed set of object queries, each carrying a
    class logit vector and a box code. Three terms are summed, four when the head has the `iou` branch:

    - **Heatmap:** the ground-truth box centers are splatted onto a per-class BEV Gaussian map and the
      dense heatmap is supervised by the penalty-reduced center focal loss.
    - **Classification:** every scene's queries are decoded to boxes and matched to the ground truth by a
      per-scene Hungarian assignment (cost: focal classification + normalized center $L_1$ + 3D IoU). The
      per-query class logits are then trained by sigmoid focal loss over one-hot targets (background for
      unmatched queries), normalized by the positive count.
    - **Box regression:** code-weighted $L_1$ over the $10$-dim box code
      $(x, y, h, \log d_x, \log d_y, \log d_z, \sin\theta, \cos\theta, v_x, v_y)$ at the matched queries, with
      $h = z$ or the box top $h = z + d_z / 2$ (`height_code`).
    - **IoU rescore:** an $L_1$ term regressing the per-query `iou` branch, when the head has one, toward
      $2 \cdot \text{IoU}_{3D} - 1$ between each matched query's decoded box and its ground-truth box.

    The loss holds no reference to the model: the grid geometry is rebuilt from the constructor params.

    Args:
        num_classes: Number of foreground classes (heatmap channels and query logits).
        voxel_size: Voxel size $(v_x, v_y, v_z)$.
        point_cloud_range: Range $(x_\min, y_\min, z_\min, x_\max, y_\max, z_\max)$.
        feature_map_stride: Stride from the voxel grid to the BEV feature map.
        height_code: Box point the head's `height` code regresses: the gravity center, or the top face
            ($z + d_z / 2$). Omitting it is deprecated since 0.0.19 (it warns and uses the top face) and will be an
            error in a future release.
        num_proposals: Unused, the query count comes from the head output; deprecated since 0.0.19 and will be
            removed in a future release.
        gaussian_overlap: Min-overlap passed to the Gaussian-radius solver.
        min_radius: Lower clamp on the integer splat radius.
        matcher_cls_cost: Weight of the focal classification term in the matching cost.
        matcher_reg_cost: Weight of the normalized center-$L_1$ term in the matching cost.
        matcher_iou_cost: Weight of the 3D-IoU term in the matching cost.
        code_weights: Per-code regression weight, length $10$; the last two (velocity) default to $0$.
        cls_weight: Multiplier on the classification term.
        loc_weight: Multiplier on the box-regression term.
        heatmap_weight: Multiplier on the heatmap term.
        iou_weight: Multiplier on the IoU-rescore term of a head with the `iou` branch.
        focal_alpha: Focal positive/negative balance (classification loss and matching cost).
        focal_gamma: Focal focusing exponent (classification loss and matching cost).
    """

    code_weights: Tensor

    def __init__(
        self,
        num_classes: int,
        *,
        voxel_size: Sequence[float],
        point_cloud_range: Sequence[float],
        feature_map_stride: int,
        height_code: Optional[Literal["center", "top"]] = None,
        num_proposals: Optional[int] = None,
        gaussian_overlap: float = 0.1,
        min_radius: int = 2,
        matcher_cls_cost: float = 0.15,
        matcher_reg_cost: float = 0.25,
        matcher_iou_cost: float = 0.25,
        code_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
        cls_weight: float = 1.0,
        loc_weight: float = 0.25,
        heatmap_weight: float = 1.0,
        iou_weight: float = 0.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        if len(code_weights) != 10:
            raise ValueError(f"`code_weights` must have length 10, got {len(code_weights)}.")
        if height_code not in (None, "center", "top"):
            raise ValueError(f"`height_code` must be 'center' or 'top', got {height_code!r}.")

        if height_code is None:
            warnings.warn(
                "Omitting `height_code` from `TransFusionHeadLoss` is deprecated since 0.0.19 and will be an error in "
                'a future release; until then the box-top code is used, so pass `height_code="top"` to keep that '
                "behaviour.",
                FutureWarning,
                stacklevel=2,
            )
            height_code = "top"
        if num_proposals is not None:
            warnings.warn(
                "`num_proposals` of `TransFusionHeadLoss` is unused (the query count comes from the head output) and "
                "will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )

        self.num_classes = num_classes
        self.voxel_size = tuple(float(v) for v in voxel_size)
        self.point_cloud_range = tuple(float(p) for p in point_cloud_range)
        self.feature_map_stride = feature_map_stride
        self.height_code = height_code
        self.gaussian_overlap = gaussian_overlap
        self.min_radius = min_radius
        self.matcher_cls_cost = matcher_cls_cost
        self.matcher_reg_cost = matcher_reg_cost
        self.matcher_iou_cost = matcher_iou_cost
        self.cls_weight = cls_weight
        self.loc_weight = loc_weight
        self.heatmap_weight = heatmap_weight
        self.iou_weight = iou_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        pcr, vs = self.point_cloud_range, self.voxel_size
        grid = [int(round((pcr[i + 3] - pcr[i]) / vs[i])) for i in range(3)]
        self.feature_map_size = (grid[0] // feature_map_stride, grid[1] // feature_map_stride)

        self.register_buffer("code_weights", torch.tensor(list(code_weights), dtype=torch.float32))

    def forward(self, output: TransFusionHeadOutput, data: Dict[str, Any]) -> Dict[str, Tensor]:
        r"""Compute the TransFusion loss and its terms.

        Args:
            output: The head's raw output: per-query `center` $(B, 2, Q)$, `height` $(B, 1, Q)$,
                `dim` $(B, 3, Q)$, `rot` $(B, 2, Q)$, `vel` $(B, 2, Q)$, an optional `iou` $(B, 1, Q)$ and
                `heatmap` $(B, C, Q)$ class logits, plus the dense `dense_heatmap` $(B, C, H, W)$.
            data: Packed ground truth (`DataKeys.BOX` $(K, 7)$ full-extent, or $(K, 9)$ with the velocity in
                the last two columns, `DataKeys.LABEL` $(K,)$ $0$-based, `DataKeys.BATCH_BOX` $(K,)$ per-box
                scene index). A NaN or missing velocity adds nothing to the loss.

        Returns:
            A dict with the scalar `loss` and detached `heatmap_loss`, `cls_loss`, `box_loss`, plus `iou_loss`
            when `output` carries the `iou` branch.
        """
        center = output["center"]
        batch_size, _, num_queries = center.shape

        boxes_per_scene, labels_per_scene = self._densify_gt(data, batch_size, center.device)

        hm_target = self._heatmap_targets(boxes_per_scene, labels_per_scene)
        heatmap_loss = gaussian_focal_loss(output["dense_heatmap"].sigmoid(), hm_target) * self.heatmap_weight

        decoded = self._decode_queries(output)
        assignment, ious = self._match(decoded, output["heatmap"], boxes_per_scene, labels_per_scene)
        counts = [boxes.shape[0] for boxes in boxes_per_scene]
        num_pos = sum(min(num_queries, count) for count in counts)

        # Targets of the matched queries, gathered from the ground truth of the whole batch at once.
        labels = center.new_full((batch_size, num_queries), self.num_classes, dtype=torch.long)
        bbox_targets = center.new_zeros((batch_size, num_queries, 10))
        bbox_weights = center.new_zeros((batch_size, num_queries, 10))
        iou_sum = center.new_zeros(())
        if num_pos > 0:
            matched = assignment >= 0
            starts = center.new_tensor([sum(counts[:b]) for b in range(batch_size)], dtype=torch.long)
            # An unmatched query of a trailing scene without boxes points one past the last box; `matched` masks it.
            gt_index = (assignment.clamp(min=0) + starts.unsqueeze(1)).clamp(max=sum(counts) - 1)
            all_boxes = torch.cat(boxes_per_scene)
            all_labels = torch.cat(labels_per_scene)

            labels = torch.where(matched, all_labels[gt_index], labels)
            encoded = self._encode(all_boxes[gt_index.view(-1)]).view(batch_size, num_queries, 10)
            bbox_targets = torch.where(matched.unsqueeze(-1), encoded, bbox_targets)
            bbox_weights = matched.to(center.dtype).unsqueeze(-1).expand(batch_size, num_queries, 10)

            # IoU-rescore target: the 3D IoU of each matched query's decoded box with its ground-truth box.
            for b in range(batch_size):
                if counts[b] == 0 or "iou" not in output:
                    continue

                iou = ious[b].gather(1, assignment[b].clamp(min=0).unsqueeze(1)).squeeze(1)
                iou_sum = iou_sum + ((output["iou"][b, 0] - (iou * 2 - 1)).abs() * matched[b]).sum()

        cls_loss = self._cls_loss(output["heatmap"], labels, num_pos) * self.cls_weight
        box_loss = self._box_loss(output, bbox_targets, bbox_weights, num_pos) * self.loc_weight
        losses = {
            "loss": heatmap_loss + cls_loss + box_loss,
            "heatmap_loss": heatmap_loss.detach(),
            "cls_loss": cls_loss.detach(),
            "box_loss": box_loss.detach(),
        }
        if "iou" in output:
            iou_loss = iou_sum / max(num_pos, 1) * self.iou_weight
            losses["loss"] = losses["loss"] + iou_loss
            losses["iou_loss"] = iou_loss.detach()

        return losses

    def _heatmap_targets(self, boxes_per_scene: List[Tensor], labels_per_scene: List[Tensor]) -> Tensor:
        r"""Per-class Gaussian center heatmaps of every scene, stacked to $(B, C, H, W)$."""
        heatmaps = []
        for boxes, labels in zip(boxes_per_scene, labels_per_scene):
            heatmap, _, _, _ = draw_heatmap_targets(
                boxes,
                labels,
                self.num_classes,
                self.feature_map_size,
                self.voxel_size,
                self.point_cloud_range,
                self.feature_map_stride,
                gaussian_overlap=self.gaussian_overlap,
                min_radius=self.min_radius,
            )
            heatmaps.append(heatmap)

        return torch.stack(heatmaps)

    def _densify_gt(
        self, data: Dict[str, Any], batch_size: int, device: torch.device
    ) -> Tuple[List[Tensor], List[Tensor]]:
        r"""Split the ground truth into per-scene box / label lists, dropping empty boxes and centers out of the range."""
        boxes_per_scene, labels_per_scene = unbatch_boxes(data, batch_size, device, self.num_classes)
        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range
        kept_boxes: List[Tensor] = []
        kept_labels: List[Tensor] = []
        for boxes, labels in zip(boxes_per_scene, labels_per_scene):
            x, y = boxes[:, 0], boxes[:, 1]
            keep = (boxes[:, 3] > 0) & (boxes[:, 4] > 0)
            keep = keep & (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
            kept_boxes.append(boxes[keep])
            kept_labels.append(labels[keep])
        return kept_boxes, kept_labels

    def _decode_queries(self, output: TransFusionHeadOutput) -> Tensor:
        r"""Decode the per-query predictions of every scene to oriented boxes $(B, Q, 7)$ in metric coordinates."""
        return decode_query_codes(
            output["center"].transpose(1, 2),
            output["height"].transpose(1, 2),
            output["dim"].transpose(1, 2),
            output["rot"].transpose(1, 2),
            voxel_size=self.voxel_size,
            point_cloud_range=self.point_cloud_range,
            feature_map_stride=self.feature_map_stride,
            height_code=self.height_code,
        )

    @torch.no_grad()
    def _match(
        self,
        decoded: Tensor,
        cls_logits: Tensor,
        boxes_per_scene: List[Tensor],
        labels_per_scene: List[Tensor],
    ) -> Tuple[Tensor, List[Tensor]]:
        r"""Hungarian match of every scene's queries to its ground truth (focal cls + center $L_1$ + 3D-IoU cost).

        The costs of all scenes are solved after a single device transfer. Returns the matched box index of
        every query, $(B, Q)$ long with $-1$ when unmatched, and the per-scene query-to-box 3D IoU matrices
        $(Q, K_b)$ the IoU-rescore term reuses.
        """
        batch_size, num_queries = decoded.shape[:2]
        counts = [boxes.shape[0] for boxes in boxes_per_scene]

        # The matching cost runs in single precision: `_LOG_EPS` is below the half-precision resolution.
        decoded = decoded.float()
        prob = cls_logits.float().sigmoid().permute(0, 2, 1)  # (B, Q, C)
        neg = -(1 - prob + _LOG_EPS).log() * (1 - self.focal_alpha) * prob.pow(self.focal_gamma)
        pos = -(prob + _LOG_EPS).log() * self.focal_alpha * (1 - prob).pow(self.focal_gamma)
        pc_start = decoded.new_tensor(self.point_cloud_range[0:2])
        pc_range = decoded.new_tensor(self.point_cloud_range[3:5]) - pc_start

        cost = decoded.new_zeros(batch_size, num_queries, max(counts, default=0))
        ious: List[Tensor] = []
        for b, (gt_boxes, gt_labels) in enumerate(zip(boxes_per_scene, labels_per_scene)):
            if counts[b] == 0:
                ious.append(decoded.new_zeros(num_queries, 0))
                continue

            cls_cost = (pos[b][:, gt_labels] - neg[b][:, gt_labels]) * self.matcher_cls_cost
            reg_cost = torch.cdist(
                (decoded[b, :, :2] - pc_start) / pc_range, (gt_boxes[:, :2] - pc_start) / pc_range, p=1
            )
            iou = boxes_iou3d(decoded[b], gt_boxes[:, :7])
            ious.append(iou)
            cost[b, :, : counts[b]] = cls_cost + reg_cost * self.matcher_reg_cost - iou * self.matcher_iou_cost

        return hungarian_match_batched(cost, counts), ious

    def _encode(self, boxes: Tensor) -> Tensor:
        r"""Encode matched ground-truth boxes into the $10$-dim query box code (grid center, height, log size, sincos)."""
        vs, pcr, stride = self.voxel_size, self.point_cloud_range, self.feature_map_stride
        targets = boxes.new_zeros((boxes.shape[0], 10))
        targets[:, 0] = (boxes[:, 0] - pcr[0]) / (stride * vs[0])
        targets[:, 1] = (boxes[:, 1] - pcr[1]) / (stride * vs[1])
        targets[:, 2] = boxes[:, 2] + 0.5 * boxes[:, 5] if self.height_code == "top" else boxes[:, 2]
        targets[:, 3:6] = boxes[:, 3:6].clamp_min(1e-5).log()
        targets[:, 6] = torch.sin(boxes[:, 6])
        targets[:, 7] = torch.cos(boxes[:, 6])
        targets[:, 8:10] = boxes[:, 7:9] if boxes.shape[1] >= 9 else torch.nan
        return targets

    def _cls_loss(self, cls_logits: Tensor, labels: Tensor, num_pos: int) -> Tensor:
        r"""Sigmoid focal classification over one-hot query targets (background maps to an all-zero row)."""
        batch_size, num_queries = labels.shape
        cls_score = cls_logits.permute(0, 2, 1)
        one_hot = cls_score.new_zeros((batch_size, num_queries, self.num_classes + 1))
        one_hot.scatter_(-1, labels.unsqueeze(-1), 1.0)
        one_hot = one_hot[..., : self.num_classes]
        loss = sigmoid_focal_loss(cls_score, one_hot, alpha=self.focal_alpha, gamma=self.focal_gamma)
        return loss.sum() / max(num_pos, 1)

    def _box_loss(
        self,
        output: TransFusionHeadOutput,
        bbox_targets: Tensor,
        bbox_weights: Tensor,
        num_pos: int,
    ) -> Tensor:
        r"""Code-weighted $L_1$ box regression over the matched queries."""
        preds = torch.cat(
            [output["center"], output["height"], output["dim"], output["rot"], output["vel"]], dim=1
        ).permute(0, 2, 1)
        reg_weights = bbox_weights * self.code_weights
        # A non-finite target (an unknown velocity) adds nothing, whatever its weight.
        error = torch.where(torch.isfinite(bbox_targets), preds - torch.nan_to_num(bbox_targets), 0.0).abs()
        loss = error * reg_weights
        return loss.sum() / max(num_pos, 1)
