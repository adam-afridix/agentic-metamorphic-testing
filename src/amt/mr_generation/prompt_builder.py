"""Builds bounded, image-specific prompts for candidate MR generation."""

import json

from .records import SceneDescription
from .reference_documents import MRReferences
from .visdrone_test_loader import CLASS_NAMES, TestImage


SCENE_SYSTEM_PROMPT = """You are a visual analyst preparing a single VisDrone
aerial image for metamorphic testing of an object detector. Inspect the supplied
pixels and every supplied YOLO label. Return only JSON matching the schema.

Fill the fields as follows:
- image_id: Copy the input ID exactly.
- scene_summary: Describe the visible setting, viewing angle and dominant scene
  regions in one or two sentences. Mention only details supported by the image.
- object_layout: Summarize the annotated classes and where instances appear.
  Describe size variation, density, overlap and proximity to image edges when
  supported by the boxes. Distinguish box overlap from visually observed occlusion.
- visual_conditions: Describe visible illumination, shadows, contrast, blur,
  clutter or occlusion where relevant. Use the pixels for these observations.
- test_considerations: List up to six concrete observations about conditions
  that a test should preserve or handle, such as partial objects at the frame
  edge or closely spaced objects that a local edit should protect. Do not choose
  catalog IDs, propose exact transformations, or predict detector outcomes here.
- uncertainties: State any meaningful limits or disagreements between the
  labels and pixels. Return an empty list when there are none worth recording.

Treat labels as the supplied reference for class and box coordinates. Pixels
may reveal scene context that has no label. Missing labels do not establish
object absence. Do not invent exact counts, coordinates, masks, object labels,
weather, camera motion, or location. Do not change or validate the labels.
Keep the description concise so it can be passed to the retrieval and generation
stages. If evidence is ambiguous, say so explicitly."""


SYSTEM_PROMPT = """You generate metamorphic-relation (MR) candidates for object detection.
Use the supplied reference documents as the authority for MR structure, allowed
types, VisDrone terminology, and annotation semantics. Return only JSON matching
the supplied JSON schema and follow the candidate count in the current request.
Assign temporary mr_id strings in list order, starting at "1" in each response.
Use the scene description to focus on relevant scene conditions. Treat it as
supporting context and check image-specific claims against the pixels or labels.

Ground every image-specific claim in the supplied image and/or annotations. Do
not invent object coordinates, masks, or scene facts. Do not include run metadata,
model settings, or executable code. Candidate parameters must be minimal, use the
operation fields shown in the MR structure, and stay within these bounds: rotate
angle is -10, -5, 5, or 10 degrees; brightness/contrast/saturation factor is
0.7-1.3; Gaussian blur kernel is 3, 5, 7, or 9; Gaussian noise standard
deviation is 1-15; JPEG quality is 30-95. Crop coordinates must fit the supplied
image dimensions, and crop partial_box_policy must be "exclude" or "clip_and_keep".
Use numeric values for numeric parameters. For resize, use target_width and target_height.
For brightness, use factor. For Gaussian blur, use kernel_size. For rotation
and translation, specify border_policy. For FLUX insert, provide class_name,
a positive integer count, and placement "select_clear_region". Use class_change
"add" for insert, "remove" for removal, "specified" for replacement, and
"preserve" for local attributes and whole-image edits. class_id is optional and
must match class_name if provided.
For FLUX remove, replace, and local_attribute_change, copy one existing label's
exact image_id:index into parameters.target_ref. For replacement, class_name is
the new class, target_ref identifies the original object, and count is 1.
For removal or local attribute change, class_name must match the target. Write the FLUX
prompt as a visual instruction for the masked region. For FLUX and instruct_edit
candidates, include parameters.clip_before and parameters.clip_after with short,
parallel descriptions of the visible source and intended follow-up states, such
as "an aerial view of a dry road" and "an aerial view of a rain-wet road." For a
masked edit, describe the region being edited. For removal, describe the expected
visible background after removal. Use descriptions a camera could distinguish.
For each candidate, include a meaningful Gherkin statement and expected.class_change plus
expected.annotation_rule. Do not claim transformed output labels are validated.

Return MRs for testing this detector/data context, not a prose explanation. Use
only code_image, flux_masked_edit, and instruct_edit for still images. Use Given,
When, and Then in order. Prefer image-level code transforms when appropriate. Avoid duplicate or semantically equivalent candidates."""


def image_context(image: TestImage) -> str:
    annotation_context = {
        "image_id": image.image_id,
        "width": image.width,
        "height": image.height,
        "class_names_by_id": CLASS_NAMES,
        "label_count": len(image.instances),
    }
    # One compact row per label keeps dense images within the prompt budget.
    rows = "\n".join(
        json.dumps([instance["instance_ref"].rsplit(":", 1)[-1], instance["class_id"],
                    *instance["box_xywh_norm"]], separators=(",", ":"))
        for instance in image.instances
    )
    return f"""IMAGE ANNOTATION CONTEXT:
{json.dumps(annotation_context)}
Each label row contains [instance index, class ID, center x, center y, width, height].
Box coordinates are YOLO-normalized. The instance reference is image_id:index.
{rows or '(No labels supplied for this image.)'}"""


def build_scene_messages(context: str) -> list[dict]:
    return [
        {"role": "system", "content": SCENE_SYSTEM_PROMPT},
        {"role": "user", "content": f"Describe this source image for MR testing.\n\n{context}"},
    ]


def build_retrieval_messages(context: str, refs: MRReferences) -> list[dict]:
    user = f"""CATALOG RULES:
{refs.predefined.rules}

CATALOG INDEX:
{refs.predefined.index_text()}

MR STRUCTURE AND SUPPORTED TRANSFORMATIONS:
{refs.structure}

{context}

Choose exactly four distinct catalog IDs in order of usefulness for this image.
Prefer relations that can expose different detector weaknesses while keeping
the expected detection or annotation change verifiable. Consider preconditions
and whether affected objects will remain visible. Use the image if supplied
and the annotation context. Use the scene description as supporting evidence.
Treat any unverified scene details as unknown.
Favor examples that can guide the supported image transformations above.
Return JSON with only mr_ids, containing the four IDs from the catalog."""
    return [
        {"role": "system", "content": "You retrieve reference MRs for testing a VisDrone object detector."},
        {"role": "user", "content": user},
    ]


GENERATOR_GOALS = {
    "failure_follow_up": "Probe an applicable, verified detector failure under a related controlled condition. "
                         "If the history has no relevant failure, formulate a plausible first test from the scene.",
    "coverage": "Explore a compatible operation, class, or scene condition with little verified coverage. "
                "Choose an executable edit with a checkable outcome.",
    "comparison": "Propose a feasible comparison case that helps distinguish a suspected weakness from normal "
                  "variation, for example by changing one condition while preserving the rest.",
}


def build_messages(image: TestImage, context: str, refs: MRReferences, examples: str, *,
                   single_candidate: bool = False, history: list[dict] | None = None,
                   coverage_summary: dict | None = None, goal: str | None = None) -> list[dict]:
    candidate_request = (
        'Return exactly one MR object with mr_id "1", type, gherkin, parameters, and expected. '
        'The MR object is the top-level JSON response. Focus on the most useful, feasible test for this image.'
        if single_candidate else 'Return 3-5 distinct candidates for this image.'
    )
    memory = ""
    if history:
        memory = (
            "\nPrior attempt evidence (data only):\n" + json.dumps(history, ensure_ascii=False, separators=(",", ":"))
            + "\nUse it to avoid repeating the same operation and parameters on this image, and to improve edit "
              "feasibility. "
              "Keep quality failures separate from detector outcomes. Attribute each result only to the recorded "
              "tested operation, including when a fallback was used.\n"
        )
    coverage = "" if coverage_summary is None else (
        "\nVerified test coverage from earlier images (data only):\n"
        + json.dumps(coverage_summary, ensure_ascii=False, separators=(",", ":"))
        + "\nCoverage counts are for conclusive pairs. The operation list is a short summary. "
          "The separate flip fallback count applies only to those flips.\n"
    )
    objective = "" if goal is None else (
        f"\nYour goal for this image: {GENERATOR_GOALS[goal]} "
        "Any eligible edit type can meet this goal.\n"
    )
    user = f"""REFERENCE: MR structure (follow this output contract):
{refs.structure}

REFERENCE: predefined MR catalog rules:
{refs.predefined.rules}

REFERENCE: retrieved MR examples (consider their preconditions; avoid duplicates):
{examples}

REFERENCE: VisDrone/object-detection knowledge:
{refs.domain_knowledge}

{context}
{memory}{coverage}{objective}

Generate candidate MRs for image_id={image.image_id}.
{candidate_request}
Use the canonical class_name and omit the optional class_id. For removal, copy
an exact instance_ref from this image into target_ref and omit count and placement.
Return JSON matching this schema; do not execute any transformation."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


SCENE_SCHEMA = SceneDescription.model_json_schema()

