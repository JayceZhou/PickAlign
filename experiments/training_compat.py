"""Put FSDv2 boxes and labels on the same device before target assignment."""

from projects.mmdet3d_plugin.models.detectors.mv2dfusion import MV2DFusion


_original_convert = MV2DFusion.convert_to_fsd_anno


def _convert_same_device(self, boxes, labels):
    return _original_convert(self, boxes.to(labels.device), labels)


MV2DFusion.convert_to_fsd_anno = _convert_same_device
