# Minimal MR Candidate Structure by Transformation Type

## Design rule

The LLM should return only fields used by the next pipeline stages: the selector needs a response-local candidate number and type, the executor needs an operation and its inputs, and the oracle needs the expected detection/annotation relationship. Do not ask the LLM to generate runtime bookkeeping, model internals, implementation versions, or fields that are fixed in configuration.

Use a small common record and a type-specific `parameters` object. Reject unknown fields and invalid values. Gherkin is for humans; execution uses the structured fields.

The project discussion names three types and has treated VISTA/video as a fourth. Keep `video_sequence` only if that is indeed in scope.

## Common candidate fields

```yaml
mr_id: "1"
type: "code_image"  # code_image | flux_masked_edit | instruct_edit | video_sequence
gherkin: |
  Given a labeled image
  When the image is flipped horizontally
  Then object classes are preserved and boxes are mirrored horizontally
parameters: {}       # Only fields required by this type; see below
expected:
  class_change: "preserve"  # preserve | add | remove | specified
  annotation_rule: "horizontal_flip_xyxy"
```

In the LLM response, `mr_id` is a temporary candidate number encoded as a string. Follow the candidate count in the current request. In single-model mode, return 3 to 5 candidates and number them in order from `"1"`. In ensemble mode, each model returns one candidate with `mr_id: "1"`; the runner numbers the combined pool in order and records which model supplied each candidate. The temporary number is the only MR identifier the LLM assigns.

After selection, the selector assigns the selected MR a persistent `mr_id` in the form `MR-<test_image_stem>-I<iteration>`, using the input test image's filename without its extension and the pipeline's iteration number. For example, selecting an MR for `frame_0007.jpg` at iteration 12 gives `MR-frame_0007-I12`. The selection record can retain the original number as `candidate_index` to trace the selected MR to the generation response.

The candidate should not contain `run_id`, source/output paths, sampled-value history, seed, model checkpoint, code version, validation result, or reviewer status. The executor/runner records those in a separate run record. Fixed settings such as model ID, inference defaults, and device belong in application configuration unless the MR itself is meant to vary them.

## 1. Code-based whole-image transformation

Use only an allowlisted `operation`. Its parameter object contains just the values the selected operation needs. Do not include generic geometry/interpolation/randomness fields when that operation does not use them.

```yaml
mr_id: "1"
type: "code_image"
gherkin: |
  Given a labeled image
  When the image is rotated by the selected angle
  Then eligible objects keep their classes and their boxes follow the rotation
parameters:
  operation: "rotate"
  angle_degrees: 5
  border_policy: "reflect"
expected:
  class_change: "preserve"
  annotation_rule: "rotate_four_box_corners_and_enclose"
```

Only parameters actually needed by an operation are included:

| Operation | Required execution parameters | Annotation rule |
|---|---|---|
| `horizontal_flip` | None | Mirror x coordinates. |
| `vertical_flip` | None | Mirror y coordinates. |
| `rotate` | `angle_degrees`, `border_policy` if configurable | Transform four box corners, then enclose. |
| `resize` | `target_width`, `target_height` or `scale_x`, `scale_y` | Scale x/y box coordinates. |
| `crop` | `x`, `y`, `width`, `height`, `partial_box_policy` | Shift origin, clip/filter boxes per policy. |
| `translate` | `offset_x`, `offset_y`, `border_policy` if configurable | Shift boxes and clip/filter per policy. |
| `brightness` | `factor` or `offset` | Keep boxes unchanged. |
| `contrast` / `saturation` | `factor` | Keep boxes unchanged. |
| `grayscale` | No parameter unless the implementation exposes a choice | Keep boxes unchanged. |
| `gaussian_blur` | `kernel_size` or `sigma` | Keep boxes unchanged. |
| `gaussian_noise` | `standard_deviation` | Keep boxes unchanged; runner records seed. |
| `jpeg_compression` | `quality` | Keep boxes unchanged. |

Parameter bounds and permitted choices should be defined outside the generated candidate in the trusted MR registry. The LLM/bandit may choose a value only from that registry. The runner supplies values such as random seeds and records them; do not require the LLM to invent them.

## 2. FLUX masked image edit

The candidate supplies the requested local change and its target. The source image, constructed mask artifact, and fixed FLUX configuration are provided by the execution pipeline. If placement is computed later, request a placement policy/target region rather than pretending the LLM already knows exact image coordinates.

```yaml
mr_id: "2"
type: "flux_masked_edit"
gherkin: |
  Given a source image and verified annotations
  When one car is added in the selected clear region
  Then existing objects remain labeled and the added car receives a verified label
parameters:
  operation: "insert"
  class_id: 3
  class_name: "car"
  count: 1
  placement: "select_clear_region"
  prompt: "Add one car in the masked region, matching the image perspective and lighting."
  clip_before: "an empty patch of road in an aerial image"
  clip_after: "a car on a patch of road in an aerial image"
expected:
  class_change: "add"
  annotation_rule: "verify_and_add_generated_instance"
```

For `remove`, `replace`, and `local_attribute_change`, include `parameters.target_ref` copied from the source annotation in `image_id:index` format. For `replace`, `class_name` specifies the new class while `target_ref` identifies the original object. One replacement uses one target and `count: 1`. Write `parameters.prompt` as the instruction for FLUX, describing the visual result inside the mask. The mask stage computes the mask from the source image and annotations. Store the final mask, rendered prompt, seed, model settings, and output paths in the run record. Verify annotations for added, removed, or changed objects after running FLUX.

## 3. InstructPix2Pix image edit

This candidate provides an instruction for a broad image change. The source image is a pipeline input; omit a mask unless the actual configured wrapper uses one. Keep fixed inference settings in configuration.

```yaml
mr_id: "3"
type: "instruct_edit"
gherkin: |
  Given a labeled image
  When the weather appearance is changed to rain
  Then visible object classes and locations should remain stable
parameters:
  operation: "change_weather"
  instruction: "Make the scene rainy while preserving visible objects and their positions."
  clip_before: "an aerial view of a dry road"
  clip_after: "an aerial view of a wet road in rainy weather"
expected:
  class_change: "preserve"
  annotation_rule: "retain_only_after_output_label_check"
```

Because instruction-based editing may alter object appearance, position, or visibility, unchanged labels are an intended relation to check—not a guarantee. If labels no longer fit the output image, send the result for relabeling/review or reject it.

## 4. Video sequence (include only if VISTA is in scope)

Keep only sequence-level fields that the chosen video executor consumes. Put its model-specific settings in configuration unless the experiment explicitly varies them.

```yaml
mr_id: "4"
type: "video_sequence"
gherkin: |
  Given a labeled driving sequence
  When the scene condition is changed across the sequence
  Then object identities and frame order remain consistent
parameters:
  operation: "change_scene_condition"
  instruction: "..."
expected:
  class_change: "preserve"
  annotation_rule: "verify_framewise_boxes_and_track_identity"
```

## Per-run record (runner-generated, not LLM-generated)

```yaml
run_id: "..."
mr_id: "MR-frame_0007-I12"
source_image_id: "frame_0007"
chosen_parameters: {angle_degrees: 5, border_policy: "reflect"}
seed: 17
output_image: "..."
output_annotations: "..."
validation_status: "accepted | rejected | review"
```

The runner records actual values, artifacts, seeds, model/version details, and verification outcomes. This keeps generated MR candidates short while preserving reproducibility. Before execution, the pipeline should validate response-local numbering, type, operation, required parameters, parameter bounds, and alignment between the annotation rule and the operation.

