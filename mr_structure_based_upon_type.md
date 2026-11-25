# MR Structure Based on Transformation Type

## Purpose and scope

This document defines an executable structure for metamorphic relations (MRs) in the object-detection workflow. The Gherkin statement records the human-readable relation; a typed execution specification records exactly how to create the follow-up input and how to evaluate it. The Gherkin text is not parsed to drive execution.

The request names four transformation types but lists three. This schema treats the fourth as **video-sequence transformation (VISTA/video executor)**, consistent with the project discussion. If a different fourth type was intended, replace that section.

The four executor types are:

1. `code_image`: deterministic whole-image transformations implemented in code.
2. `masked_image_edit`: localized image edits using a model such as FLUX.1-Fill.
3. `instruction_image_edit`: instruction-guided image edits using InstructPix2Pix.
4. `video_sequence_edit`: transformations that create or modify a temporally coherent video sequence, routed to VISTA or another configured video executor.

Do not assume every MR has a valid detection-preservation oracle. Object insertion/removal changes ground truth; weather or appearance edits may preserve labels but still require visibility checks. The relation must specify the intended output relation and annotation policy.

## Common record

Every MR, irrespective of executor, has this envelope:

```yaml
schema_version: "1.0"
mr_id: "DET-CODE-HFLIP-001"       # Stable, unique identifier
name: "Horizontal flip"
type: "code_image"               # One of the four types above
gherkin: |                         # Human-readable intent only
  Given ...
  When ...
  Then ...
intent: "Short description of the testing objective"
input_requirements:
  modalities: ["image"]
  requires_source_annotations: true
  requires_instance_masks: false
parameters:                         # Specification/ranges, not sampled values
  # Type-specific; see sections below
expected_relation:
  target_entities: "eligible source objects"
  class_relation: "preserve"       # preserve | add | remove | explicitly_defined
  count_relation: "preserve"       # preserve | change | conditional
  geometry_relation: "map_by_transform"
  confidence_policy: "compare_with_configured_tolerance"
annotation_policy:
  source_of_truth: "transformed_source_annotations"
  update_rule: "Type-specific rule"
  partial_visibility: "exclude | clip_and_keep | review"
constraints:
  # Machine-checkable preconditions and postconditions
generation:
  executor: "code_image"
  model_id: null
  prompt_template: null
  mask_policy: null
  seed_policy: "record"
validation:
  schema_valid: true
  visual_review_required: false
  label_review_required: false
provenance:
  origin: "predefined | llm_generated | adapted"
  source_mr_id: null
```

For each execution, create a separate immutable run record. Never overwrite the MR definition with values sampled for a particular image:

```yaml
run_id: "run-unique-id"
mr_id: "DET-CODE-HFLIP-001"
source_image_id: "frame_0042"
source_annotation_id: "labels/frame_0042.txt"
sampled_parameters: {}
seed: 17
executor_version: "..."
model_checkpoint: null
prompt_rendered: null
mask_artifact: null
output_image: "..."
output_annotations: "..."
validation_result: "accepted | rejected | needs_review"
```

The validator must reject unknown MR IDs, missing required fields, values outside declared bounds, unsupported parameter names, incompatible input modality, invalid output dimensions, and invalid annotations. It must not silently repair an LLM proposal in a way that changes the MR meaning.

## 1. Code-only image transformations (`code_image`)

Use this type for deterministic whole-image operations: flips, rotations, resize, crop, brightness/contrast/color changes, noise, blur, sharpening, and compression. The MR should specify the operation using a finite registry key, not generated source code or free-form instructions. Implementation code lives in the transformation library, keyed by `operation`.

```yaml
type: "code_image"
parameters:
  operation: "horizontal_flip"   # Registry key / allowlisted enum
  values: {}                      # Per-run value or sampling specification
  sampling:
    method: "fixed | choice | uniform | log_uniform"
    bounds: {}                    # Operation-specific, validated
    scope: "per_image | per_object | per_sequence"
  geometry:
    output_canvas: "same | expanded | configured"
    interpolation: "nearest | bilinear | bicubic | area"
    border_fill: "reflect | constant | replicate"
  randomness:
    seed_required: true
expected_relation:
  geometry_relation: "exact_transform_mapping"
annotation_policy:
  update_rule: "apply_same_transform_to_boxes_or_masks"
  partial_visibility: "operation_specific"
constraints:
  min_retained_objects: 1
  min_box_area_px: 1
  max_clipped_fraction: 0.0
```

Examples of parameter definitions:

```yaml
# Appearance operation: labels/box coordinates generally remain fixed.
operation: "gaussian_blur"
values: {kernel_size: 3}
sampling: {method: "choice", bounds: {kernel_size: [3, 5, 7]}, scope: "per_image"}

# Geometry operation: output labels must be mapped along with pixels.
operation: "rotate"
values: {angle_degrees: 5}
sampling: {method: "choice", bounds: {angle_degrees: [-10, -5, 5, 10]}, scope: "per_image"}
geometry: {output_canvas: "same", interpolation: "bilinear", border_fill: "reflect"}
```

Rules: coordinate-changing operations must transform all four box corners (or instance masks) and recompute boxes; crop must define how truncated instances are treated; appearance-only operations normally preserve box coordinates. Record library/version, interpolation, border handling, and seed. Do not claim an exact oracle for objects whose pixels are clipped or no longer visibly support the label.

## 2. Localized image editing (`masked_image_edit`, e.g. FLUX.1-Fill)

Use for a localized edit where an editable region is explicitly supplied. FLUX Fill's core conceptual inputs are a source image, edit prompt, and mask; generation controls and seed depend on the implementation/checkpoint. Define the mask as an artifact or reproducible mask-construction specification. For a new object, OneFormer cannot produce a mask of an absent object: the target region must come from placement logic, annotation geometry, or reviewed user input. For removal/replacement, an existing-object instance mask may seed the edit area.

```yaml
type: "masked_image_edit"
input_requirements:
  modalities: ["image"]
  requires_source_annotations: true
  requires_instance_masks: "operation_dependent"
parameters:
  edit_operation: "insert | remove | replace | local_attribute_change | other"
  target:
    class_id: 4
    class_name: "car"
    target_box_xyxy_norm: [0.4, 0.5, 0.6, 0.75] # Optional/required by operation
    reference_instance_id: null
  edit_region:
    mask_source: "provided_artifact | annotation_instance | placement_policy"
    mask_path_or_id: "..."
    convention: "white_edit_black_preserve"
    dilation_px: 0
    feather_px: 0
  prompt:
    template: "Add one {class_name} within the masked region; ..."
    rendered_text: "..."
  generation:
    model_id: "FLUX.1-Fill-dev"
    steps: 40
    guidance_scale: 30.0
    seed: 17
  compositing:
    preserve_unmasked_pixels: true
    mode: "masked_composite"
expected_relation:
  class_relation: "add | remove | preserve | explicitly_defined"
  count_relation: "change | preserve | conditional"
  geometry_relation: "unchanged_outside_mask"
annotation_policy:
  update_rule: "verified_edit_annotation_required"
  partial_visibility: "review"
constraints:
  max_edit_area_fraction: 0.25
  protected_object_overlap_max: 0.0
  require_output_annotation_review: true
```

Required design points: store the actual mask and rendered prompt, not just their descriptions; define whether pixels outside the mask are preserved/composited; define the requested object count/class/approximate placement/scale for insertion; check overlap with protected instances; require annotation verification for generated objects or removed objects. Generation settings are implementation-specific—do not assume one universal FLUX guidance or step range. A model output is not automatically valid ground truth.

## 3. Instruction-guided image editing (`instruction_image_edit`, InstructPix2Pix)

Use when the edit is expressed as an instruction on the input image, often for broad appearance or scene changes. Its usual conditioning is the input image plus edit instruction. The standard InstructPix2Pix pipeline does not require a user-provided inpainting mask; do not make a mask mandatory unless a wrapper/model variant actually consumes one. Diffusers exposes generation controls including text guidance and image guidance; names and ranges must be bound to the chosen pipeline version.

```yaml
type: "instruction_image_edit"
input_requirements:
  modalities: ["image"]
  requires_source_annotations: true
  requires_instance_masks: false
parameters:
  edit_operation: "global_appearance | scene_condition | other"
  instruction:
    template: "Change ... while preserving ..."
    rendered_text: "Make the scene rainy while retaining the visible vehicles and their positions."
  preservation:
    protected_classes: ["pedestrian", "car", "bus"]
    preserve_object_layout: true
    preserve_unrequested_attributes: true
  generation:
    model_id: "timbrooks/instruct-pix2pix"
    num_inference_steps: 20
    guidance_scale: 7.5
    image_guidance_scale: 1.5
    seed: 17
expected_relation:
  class_relation: "preserve | explicitly_defined"
  count_relation: "preserve | conditional | explicitly_defined"
  geometry_relation: "approximately_preserve | explicitly_defined"
annotation_policy:
  update_rule: "preserve_only_if_verified; otherwise relabel_or_review"
  partial_visibility: "review"
constraints:
  require_output_annotation_review: true
  max_unintended_scene_change: 0.0 # Threshold to be calibrated, not universal
```

InstructPix2Pix can change geometry or object appearance despite a preservation instruction. Therefore, preservation is an intended relation, not a guarantee. Compare the output to the requested edit; validate dimensions; inspect detections/labels, and regenerate or send for human review if object identity, count, visibility, or position changed unexpectedly. Persist pipeline version, prompt, settings, seed, and output. Parameters above are illustrative only and must be calibrated to the selected implementation/checkpoint.

## 4. Video-sequence editing (`video_sequence_edit`, VISTA or configured video executor)

This is the assumed fourth type based on the project's earlier VISTA discussion. A video MR must define a temporal input/output relation; it cannot be represented as a single-image edit. VISTA-specific fields below are an adapter-neutral contract, not a claim that a particular VISTA release exposes precisely these API parameters. Map them to the actual checkpoint/API after verifying its documentation.

```yaml
type: "video_sequence_edit"
input_requirements:
  modalities: ["video", "frames"]
  requires_source_annotations: true
  requires_instance_masks: "executor_dependent"
parameters:
  edit_operation: "sequence_condition | temporal_object_edit | other"
  source_sequence:
    video_path_or_id: "..."
    frame_range: [0, 31]
    fps: 10
    width: 1280
    height: 720
  conditioning:
    source_frame_or_keyframe_ids: [0, 10, 20, 31]
    text_instruction: "..."
    masks_or_boxes_by_frame: "optional_artifact_reference"
    motion_or_scene_controls: "optional_executor_specific_reference"
  temporal:
    preserve_identity: true
    preserve_motion_continuity: true
    preserve_unedited_regions: true
  generation:
    model_id: "configured-video-model"
    seed: 17
    model_specific_parameters: {}
expected_relation:
  class_relation: "preserve | explicitly_defined"
  temporal_identity: "preserve_for_unedited_instances"
  geometry_relation: "framewise_or_motion_mapping"
  timing_relation: "preserve_fps_and_frame_order"
annotation_policy:
  update_rule: "transform_annotations_per_frame_and_track_ids"
  partial_visibility: "track_occlusion_and_review"
constraints:
  require_temporal_consistency_review: true
  max_frame_count_delta: 0
```

Store frame timestamps/order, track identities, per-frame boxes/masks, conditioning inputs, model/checkpoint version, and generation settings. Validate per-frame dimensions and annotation mappings as well as temporal flicker, identity drift, and motion discontinuities. If an operation is only defined for a still image, do not label it as video-sequence MR unless a sequence-level rule explains how frames and annotations are related.

## Gherkin and structured record example

Keep Gherkin concise and bind it to one stable ID. The type-specific record is authoritative for execution:

```gherkin
Feature: Image appearance robustness

  Scenario: Mild blur preserves eligible vehicle detections
    Given a VisDrone image with valid object annotations
    When mild Gaussian blur is applied using MR DET-CODE-BLUR-001
    Then eligible visible objects should retain their class labels
    And their annotated boxes should remain at the same coordinates
    And any detection change beyond the configured oracle tolerance should be reported
```

## Candidate generation and execution boundary

An LLM may propose an MR record, but it must output one of these typed schemas and use allowlisted operations/models. A deterministic validator checks IDs, fields, parameter domains, modality, annotation policy, and constraints before selection. A contextual bandit may select among validated actions. For a continuous parameter, either discretize safe choices for a standard bandit or use an algorithm designed for continuous actions; do not imply that a finite-action bandit invents arbitrary numeric values. Log the selected MR and exact per-run values.

Never accept executable code from an MR-generating LLM. Code MRs select an existing tested operation by key. Model-based MRs carry prompts/masks/settings as data. Human review is required where generated pixels can invalidate labels or where the oracle cannot be determined automatically.

## Sources consulted

- Black Forest Labs, FLUX Fill documentation: https://github.com/black-forest-labs/flux/blob/main/docs/fill.md
- Hugging Face Diffusers, InstructPix2Pix: https://huggingface.co/docs/diffusers/en/api/pipelines/pix2pix
- Hugging Face Diffusers, InstructPix2Pix training/conditioning overview: https://huggingface.co/docs/diffusers/en/training/instructpix2pix
- AUTO MT research paper in this workspace: `Research Papers/automt.pdf` (the VISTA workflow is discussed there; executor-specific API details should be checked against the actual VISTA implementation).

