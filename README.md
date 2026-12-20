# A PCB defect detector, from training to a small model run from C++

I trained a YOLO11 detector on the public DeepPCB set and exported it to ONNX. Then I quantised it to
8 bits and measured it on two processors. At the end it runs from a C++ program that does its own pre-
and post-processing.

![Detections on test images](docs/figures/detections.gif)

The coloured boxes are predictions of the 3 MB model. The thin white boxes are the labels.

## What came out

1. Quantising the whole network to 8 bits destroys it. Accuracy falls from 0.67 to 0.00. If I keep
   the 23 nodes that decode boxes in floating point, it comes back, at 3.2 MB instead of 10.6 MB.
2. Whether 8-bit is faster depends on the processor. On an Intel Xeon with VNNI it is twice as fast
   as full precision. On an Apple M4 Pro it is one and a half times slower.
3. The bigger model was not better here. yolo11s is 3.6 times the size and twice as slow, and on this
   data it has the same accuracy as yolo11n.

## Numbers

I tested on 500 images, 640 x 640, with six defect types. Accuracy is COCO-style mAP from pycocotools.
Time is the median of 100 runs of the network on one core with ONNX Runtime 1.32.

| Model | Version | Size | mAP50 | mAP50-95 | Apple M4 Pro | Intel Xeon Silver 4216 |
|---|---|---|---|---|---|---|
| yolo11n | full precision | 10.6 MB | 0.960 | 0.674 | 20 ms | 152 ms |
| | 8-bit, everything | 3.2 MB | 0.000 | 0.000 | 30 ms | 79 ms |
| | 8-bit, decode in float | 3.2 MB | 0.959 | 0.693 | 30 ms | 78 ms |
| yolo11s | full precision | 37.9 MB | 0.962 | 0.646 | 42 ms | 450 ms |
| | 8-bit, everything | 10.1 MB | 0.000 | 0.000 | 74 ms | 173 ms |
| | 8-bit, decode in float | 10.2 MB | 0.954 | 0.670 | 75 ms | 172 ms |

![Time, accuracy and size per version](docs/figures/tradeoff.png)

Things to keep in mind when reading the table:

- The Xeon was busy with other jobs during the measurement, so its absolute times are too high.
  Only the ratio between versions should be read as a result. The milliseconds should not.
- Neither processor is edge hardware. No Jetson, no NPU and no TensorRT were available, so nothing
  here says how the model behaves on those.
- The 8-bit version scores 0.02 higher on mAP50-95 than full precision for both models. I have no
  explanation for that. mAP50 is equal or slightly lower, so I would not read it as an improvement.
- yolo11s stopped after 40 epochs with batch size 8, yolo11n after 57 epochs with batch size 16
  (early stopping, patience 20). So the comparison between the two sizes is not exact.
- The DeepPCB authors report 98.6% mAP with their own evaluation script, which counts a detection as
  correct at a lower overlap than COCO does. The numbers are not comparable.

## Why full 8-bit fails

The end of the network turns feature maps into boxes. It converts a distribution over distances
into pixel offsets, adds anchor positions and multiplies by the stride. Then it joins the result with
the class scores. Box coordinates run from 0 to 640 and scores from 0 to 1, and they pass through
the same concat. One 8-bit scale has 256 steps. If it covers 0 to 640, every score below 2.5
rounds to the same step, so all scores become zero and no box passes the threshold.

You can see this in the raw output of the fully quantised yolo11n. All class scores are exactly 0.000
(one distinct value), and the box coordinates take only 194 distinct values. With the decode nodes left in
float, the top score on the same image is 0.962 against 0.958 in full precision.

`scripts/03_export.py` finds these nodes by name (everything in the last module that is not a
convolution) and tells the quantiser to skip them. The convolutions stay 8-bit. They hold nearly all
weights and do nearly all the computation.

## Why the speed differs

On the Xeon, ONNX Runtime uses the VNNI instructions, which multiply and add 8-bit numbers in one step,
so 8-bit convolutions are about twice as fast as 32-bit float ones. On the Apple chip the float
convolutions are already fast. The 8-bit graph has to convert between integer and float at every
skipped node and at activations that have no integer kernel, and that costs time. With four cores the two versions
are about equal on the Mac (12.5 ms against 14.5 ms for yolo11n).

This is how I read the measurements. I did not profile it operator by operator.

## The C++ program

`cpp/detect.cpp` has 158 lines. It uses the ONNX Runtime C++ API and one header for image decoding
(stb_image). The program loads a model, reads an image, builds the input tensor and runs the network.
Then it decodes the 8,400 candidates, applies per-class non-maximum suppression and prints one JSON
line per image:

```
$ ./cpp/detect models/yolo11n_int8_body.onnx board.jpg --bench 100
{"image": "board.jpg", "ms": 29.36, "detections": [[393.6, 374.4, 436.2, 404.8, 0.8929, 5], ...]}
```

A test runs the program on 20 images. It checks that the program returns the same boxes and classes
as the Python code, with scores within 0.005. The timing is the same as in Python (19.6 ms and 29.4 ms
for the two yolo11n versions on the Mac). I expected that, because both spend their time inside the
same library.

## Training choices

I started from the pretrained yolo11n and yolo11s from Ultralytics and trained at 640 x 640 in full
32-bit precision on an RTX 6000. The split is 857 training, 143 validation and 500 test images, and the
test split is the official one.

For augmentation I used flips in both directions, because a circuit board has no natural "up". I turned
off mosaic and colour jitter. The defects are a few pixels wide and the images are binarised line
scans, so both augmentations mostly produce pictures that cannot occur on the machine.

The network only sees the tested image. DeepPCB also provides a defect-free template for every image.
Feeding the difference to the network is the obvious next experiment.

## Where it falls short

- The model makes low-confidence duplicates. Where an `open` and a `short` look alike, it sometimes
  puts both labels on one defect (you can see this in the animation).
- I used one dataset from one line-scan camera. Nothing here tests a different board type or lighting.
- Quantisation uses 200 training images for calibration and plain min/max ranges. I did not try other
  calibration methods.
- There is no 16-bit float version. The converter produced a graph that ONNX Runtime refused to load
  at the Resize nodes, so I left it out.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . pytest imageio
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB data/DeepPCB
python scripts/01_prepare_data.py
python scripts/02_train.py --model yolo11n --device 0        # or --device mps / cpu
python scripts/03_export.py --model yolo11n
python scripts/04_evaluate.py
python scripts/05_latency.py --label "my processor"
python scripts/06_figures.py
# C++: unpack an ONNX Runtime release into third_party/, put stb_image.h next to it, then
./cpp/build.sh && pytest
```

## Licences and sources

- DeepPCB: Tang et al., "Online PCB Defect Detector On A New PCB Defect Dataset", 2019. MIT licence.
- Ultralytics YOLO11 is AGPL-3.0. Models trained with it fall under that licence.
- ONNX Runtime (MIT) and stb_image (public domain).
