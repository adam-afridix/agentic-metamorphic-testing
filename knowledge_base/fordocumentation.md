# Code-Based Image Transformations for Object-Detection MRs

This document lists the fixed, allowlisted image transformation subtypes for code-based MRs. Each MR selects a subtype and supplies valid parameters for that operation. The implementation uses the subtype key to call existing transformation code; an LLM must not generate executable transformation code.

## Recommended initial subtype set

| Subtype | What the code changes in the image | Example parameters | Ground-truth annotation update |
|---|---|---|---|
| `horizontal_flip` | Mirrors the complete image left-to-right. | None | For image width `W`, set `x_min' = W - x_max`, `x_max' = W - x_min`; keep y coordinates and class unchanged. |
| `vertical_flip` | Mirrors the complete image top-to-bottom. | None | For image height `H`, set `y_min' = H - y_max`, `y_max' = H - y_min`; keep x coordinates and class unchanged. |
| `rotate` | Rotates the image around a defined center. The output may retain the original canvas or expand to fit the rotated image. | `angle_degrees`, `output_canvas`, `border_fill`, `interpolation` | Apply the same rotation to all four box corners, then take their enclosing axis-aligned box. Clip or exclude boxes that cross the output boundary, according to the MR rule. |
| `resize` | Resamples the entire image to a new width and height. Objects become larger or smaller with the image; no scene content is intentionally removed. | `target_width`, `target_height` or `scale_x`, `scale_y`; `interpolation` | Multiply all x coordinates by `scale_x` and y coordinates by `scale_y`. Keep class labels unchanged. |
| `crop` | Keeps a rectangular region and discards pixels outside it. Objects outside the crop disappear; objects crossing its edges become truncated. | `x`, `y`, `crop_width`, `crop_height` (or a crop scale and placement) | Subtract crop origin `(x, y)` from box coordinates, clip to the cropped image bounds, then keep, exclude, or review truncated boxes as specified by the MR. Remove boxes for objects fully outside the crop. |
| `brightness` | Brightens or darkens pixel values across the image. | `factor` or `offset` | Keep boxes and classes unchanged, assuming object visibility is not materially lost. |
| `gaussian_blur` | Smooths local image detail using a Gaussian filter. | `kernel_size` or `sigma` | Keep boxes and classes unchanged. Mark severe loss of object visibility for review. |
| `jpeg_compression` | Encodes the image at a selected JPEG quality, introducing compression artifacts. | `quality` | Keep boxes and classes unchanged, assuming object visibility is not materially lost. |

## Additional subtypes to consider later

| Subtype | What the code changes in the image | Example parameters | Ground-truth annotation update |
|---|---|---|---|
| `translate` | Shifts the full image horizontally and/or vertically; newly exposed areas use a configured border-fill method. | `offset_x`, `offset_y`, `border_fill` | Add offsets to box coordinates, then clip or exclude boxes at the image boundary according to the MR rule. |
| `contrast` | Changes the difference between darker and brighter pixel values. | `factor` | Keep boxes and classes unchanged, subject to visibility review for strong changes. |
| `saturation` | Increases or decreases color intensity. | `factor` | Keep boxes and classes unchanged. |
| `grayscale` | Converts color pixels to grayscale. | `conversion_method` (optional) | Keep boxes and classes unchanged. |
| `gaussian_noise` | Adds random pixel variation to the image. | `standard_deviation`, `seed` | Keep boxes and classes unchanged. Record the seed for reproducibility. |

## Rules for the MR and execution record

- An MR definition names one subtype and declares the valid parameter domain. Example: `rotate` with allowed angles `[-10, -5, 5, 10]` degrees.
- Each run records the exact chosen parameter values, input image ID, output image path, transformation implementation/version, and random seed when applicable.
- The annotation update must follow the same geometric mapping as the image. Appearance-only operations normally leave box coordinates unchanged.
- For crop and rotation, define the handling of objects that become partially or fully outside the output image. Do not silently keep invalid boxes.
- Validate that transformed boxes have positive width and height and lie within the output image. Keep class IDs unchanged unless the MR explicitly changes object content.
- This list covers whole-image code transformations. Object insertion, removal, replacement, and instruction-based edits belong to model-based MR types and need their own annotation validation.

## Example subtype record

```yaml
subtype: "resize"
parameters:
  target_width: 640
  target_height: 512
annotation_update:
  rule: "scale_xy_coordinates"
  scale_x: 0.5
  scale_y: 0.5
  preserve_class_ids: true
```

Here, a 1280 × 1024 source image is resampled to 640 × 512. Its pixels and objects are each half their original width and height, and the bounding-box coordinates are scaled by the same factors.

```yaml
subtype: "crop"
parameters:
  x: 100
  y: 50
  crop_width: 500
  crop_height: 400
annotation_update:
  rule: "translate_clip_and_filter"
  partial_box_policy: "clip_and_keep_if_valid"
  min_visible_fraction: 0.5
  preserve_class_ids: true
```

Here, the output contains only the 500 × 400 rectangle beginning at source coordinate `(100, 50)`. A retained box is shifted by `(-100, -50)` and clipped to the new image. Fully cropped objects are removed from the output annotations. The visible-fraction threshold is an MR policy value that must be explicitly chosen and validated for the project.

