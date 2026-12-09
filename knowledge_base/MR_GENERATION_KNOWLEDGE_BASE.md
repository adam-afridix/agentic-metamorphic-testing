# Model and Dataset Knowledge Base

This reference describes object detection, the YOLOv8 model family, and the VisDrone dataset and annotation format.

## Object detection

Object detection identifies object instances in an image and estimates where each instance is located. A detection is typically represented by a bounding box, a class label, and a confidence score. An image may contain zero, one, or many detections, including multiple objects with the same class.

A bounding box marks an approximate rectangular extent of an object. In pixel coordinates, a box may be represented as `(x_min, y_min, x_max, y_max)` or as `(left, top, width, height)`. These formats describe the same kind of rectangle but are not interchangeable without conversion. A confidence score expresses the detector's confidence in a predicted instance; it is not by itself proof that the prediction is correct.

## YOLOv8 object detection model

YOLOv8 is a family of computer-vision models developed by Ultralytics. The family includes task-specific models for object detection and other tasks. A YOLOv8 detection model predicts object locations and classes in an image. The `n` suffix in **YOLOv8n** means the nano scale, the smallest YOLOv8 model size, designed for a relatively small computational footprint compared with the `s`, `m`, `l`, and `x` scales.

### Main architectural stages

The [Ultralytics YOLO architecture guide](https://docs.ultralytics.com/guides/yolo-architecture) and [YOLOv8 model documentation](https://docs.ultralytics.com/models/yolov8) describe the standard detector as three conceptual stages:

1. **Backbone:** processes the input image into increasingly abstract visual feature maps. Convolutional layers extract edges, textures, shapes, and semantic patterns at multiple resolutions. YOLOv8 uses `C2f` blocks in its backbone. These blocks combine feature information through bottleneck layers and concatenation. A `SPPF` (Spatial Pyramid Pooling Fast) block near the end of the backbone aggregates spatial context at multiple effective receptive fields.
2. **Neck:** combines feature maps from different backbone depths so that the detector can use both fine spatial detail and stronger high-level context. YOLOv8 uses a feature-pyramid/path-aggregation style of multi-scale feature fusion. Fine-resolution features help locate small objects; coarser features carry more contextual information.
3. **Detection head:** predicts bounding-box coordinates and class scores from the fused feature maps. The YOLOv8 detection head is anchor-free and decoupled: it predicts box regression and class scores through separate branches, rather than relying on a fixed set of predefined anchor boxes. Its box regression uses Distribution Focal Loss (DFL) during training.

The standard detector predicts at three feature-map strides, commonly 8, 16, and 32 pixels relative to the network input. These output scales let the detector represent objects of different sizes. The exact layers, tensor dimensions, number of parameters, and operations depend on the model scale, input dimensions, class count, and model configuration.

### YOLOv8n scale and parameters

Ultralytics' standard YOLOv8 configuration defines the nano scale with depth multiplier `0.33`, width multiplier `0.25`, and maximum channel setting `1024`. Depth and width multipliers scale the repeated blocks and channel counts of the base architecture. They are architectural scaling values; they are not the trained weights.

The commonly published COCO YOLOv8n reference model has about 3.2 million parameters and about 8.7 billion FLOPs for a 640-pixel inference input. These are reference figures for the standard COCO configuration. A custom model trained for another number of classes can have a different final detection layer and parameter count. Exact parameter count, layer shapes, and learned weights can only be established from the specific model configuration and checkpoint.

### Learned weights and configuration

A model architecture specifies the operations and connections in the network. Learned parameters (weights and biases) are numerical values adjusted during training. Training configuration can also include dataset paths, class names, image size, optimizer, learning rate, batch size, number of epochs, augmentations, and loss settings. Architecture details do not reveal these training choices or the quality of the resulting model.

For a particular checkpoint, its exact architecture, class mapping, parameter count, and training history are properties of that checkpoint and its accompanying configuration and training records. They cannot be inferred solely from the label “YOLOv8n” or from generic YOLOv8 documentation.

### What YOLOv8 predicts

For object detection, Ultralytics YOLO returns one result object for each input image. Its `result.boxes` collection contains the detections retained after inference post-processing. The [Ultralytics detection documentation](https://docs.ultralytics.com/tasks/detect) and [Results API](https://docs.ultralytics.com/reference/engine/results) describe these prediction fields:

- `result.boxes.xyxy`: four pixel coordinates `[x1, y1, x2, y2]` for the top-left and bottom-right corners;
- `result.boxes.conf`: confidence score for that box;
- `result.boxes.cls`: numeric class index, represented as a tensor value; cast it to an integer to look up the name;
- `result.names[class_index]`: the class name associated with that model index.

The usual detection row is `[x1, y1, x2, y2, confidence, class_index]`. Tracking outputs may include a tracking ID as an additional field, but that is a tracking extension rather than a basic single-image detection prediction. A YOLOv8 detection prediction does not directly contain the VisDrone annotation row's `score`, `truncation`, or `occlusion` fields. Those belong to the dataset annotation format.

The model's head produces box and class predictions. Inference decoding and post-processing turn candidate predictions into the `result.boxes` detections described above. The confidence score is associated with a predicted box and class; it is not a probability that the entire image contains that class. Confidence filtering and non-maximum suppression (NMS) affect which candidate detections appear in `result.boxes`. Their thresholds are inference settings, not properties of the dataset or fixed properties of all YOLOv8 models.

### Class index versus class label

Ultralytics' `result.boxes.cls` is an index into that model's `result.names` mapping. It is not intrinsically a VisDrone category ID. For a YOLOv8 model whose `names` mapping follows the ten VisDrone classes in the order shown below, class index `0` names `pedestrian`, index `1` names `people`, and so on through index `9` for `motor`.

VisDrone annotation files instead use category IDs `1` through `10` for those same ten classes. In the annotation format, category ID `0` means an ignored region; it is not the `pedestrian` class. Thus, in the ten-class ordered mapping, model output class index `0` corresponds to VisDrone annotation category ID `1` (`pedestrian`). The configured `names` mapping is the authority for interpreting a particular model's class index.
For the VisDrone model class mapping, the class-name list is:

```yaml
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
```
## VisDrone dataset

VisDrone is a benchmark for computer-vision tasks using images and videos captured by drones. Its imagery includes aerial and oblique views of people, bicycles, and motor vehicles in varied environments. VisDrone2019-DET is the object-detection subset/task: individual images are annotated with object instances and bounding boxes.

Aerial imagery presents detection challenges that include large changes in apparent object size, small and densely arranged objects, overlapping instances, partial occlusion, objects cut off by image boundaries, and changes in illumination or visibility. These are general dataset characteristics and research concerns; any one image may contain only some or none of them.

### VisDrone2019-DET classes

The detection annotation uses the following category IDs and names:

| Category ID | Category name |
|---:|---|
| 1 | pedestrian |
| 2 | people |
| 3 | bicycle |
| 4 | car |
| 5 | van |
| 6 | truck |
| 7 | tricycle |
| 8 | awning-tricycle |
| 9 | bus |
| 10 | motor |

These are separate annotation categories. In particular, `pedestrian` and `people` are not one combined class, and the listed vehicle types are separate classes. The dataset also uses special category IDs for regions or objects outside the ten evaluated categories:

- `0`: ignored region;
- `11`: others.

A model often stores its ten evaluated classes at zero-based indices `0` through `9`. In that convention, model class index `0` is **pedestrian**, corresponding to VisDrone annotation category `1`. This is distinct from **VisDrone annotation category `0`**, which denotes an ignored region and is not a detector class.

| Zero-based model class index | VisDrone annotation category ID | Class name |
|---:|---:|---|
| 0 | 1 | pedestrian |
| 1 | 2 | people |
| 2 | 3 | bicycle |
| 3 | 4 | car |
| 4 | 5 | van |
| 5 | 6 | truck |
| 6 | 7 | tricycle |
| 7 | 8 | awning-tricycle |
| 8 | 9 | bus |
| 9 | 10 | motor |

The model's class-name configuration determines the actual mapping for a particular checkpoint. Special annotation categories `0` (ignored region) and `11` (`others`) are outside this ten-class model-index table.

### Annotation row format

A VisDrone DET annotation text file contains one comma-separated row per annotated object or ignored region. The eight fields are:

```text
bbox_left,bbox_top,bbox_width,bbox_height,score,object_category,truncation,occlusion
```

- **bbox_left, bbox_top:** top-left corner of the rectangle in image pixels.
- **bbox_width, bbox_height:** rectangle width and height in pixels.
- **score:** in ground-truth annotations, `1` means the annotation is considered in evaluation and `0` means it is ignored. This is not a detector prediction confidence for a ground-truth row.
- **object_category:** one of the category IDs listed above, including special IDs `0` and `11`.
- **truncation:** `0` means not truncated; `1` indicates partial truncation (some object part lies outside the image frame).
- **occlusion:** `0` means no occlusion; `1` indicates partial occlusion; `2` indicates heavy occlusion.

The annotation box is commonly interpreted as XYWH. Its corresponding corner form is:

```text
x_min = bbox_left
y_min = bbox_top
x_max = bbox_left + bbox_width
y_max = bbox_top + bbox_height
```

A truncated or occluded object may not be fully visible in the image. The annotation attributes describe visibility conditions and are useful context when interpreting an object instance; they do not change the object's category ID.

## Sources
https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/VisDrone.yaml
- Ultralytics, [YOLOv8 model documentation](https://docs.ultralytics.com/models/yolov8).
- Ultralytics, [YOLO architecture guide](https://docs.ultralytics.com/guides/yolo-architecture).
- Ultralytics, [object detection task and prediction outputs](https://docs.ultralytics.com/tasks/detect).
- Ultralytics, [Results API for boxes, classes, and confidence](https://docs.ultralytics.com/reference/engine/results).
- VisDrone, [official dataset repository](https://github.com/VisDrone/VisDrone-Dataset).
- VisDrone, [detection and tracking challenge paper](https://arxiv.org/abs/2001.06303).






