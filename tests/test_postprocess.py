import numpy as np

from edgedet import infer


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [200, 200, 240, 240]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    assert infer.nms(boxes, scores, 0.5) == [0, 2]


def test_iou_of_identical_boxes_is_one():
    b = np.array([0, 0, 10, 10], np.float32)
    assert abs(infer.iou_one_to_many(b, b[None])[0] - 1) < 1e-6


def test_postprocess_decodes_centre_format():
    out = np.zeros((1, 4 + 6, 8400), np.float32)
    out[0, :4, 0] = [100, 200, 20, 40]        # centre x, centre y, width, height
    out[0, 4 + 2, 0] = 0.9                    # class 2
    det = infer.postprocess(out)
    assert det.shape == (1, 6)
    assert np.allclose(det[0], [90, 180, 110, 220, 0.9, 2], atol=1e-4)


def test_preprocess_shape_and_range():
    x = infer.preprocess(np.full((640, 640), 255, np.uint8))
    assert x.shape == (1, 3, 640, 640) and x.max() == 1.0 and x.dtype == np.float32
