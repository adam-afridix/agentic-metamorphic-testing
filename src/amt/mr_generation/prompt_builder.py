"""Builds bounded, image-specific prompts for candidate MR generation."""

from .records import ImageCandidateSet
from .reference_documents import MRReferences
from .visdrone_test_loader import TestImage


SYSTEM_PROMPT = """You generate metamorphic-relation (MR) candidates for object detection.
Use the supplied reference documents as the authority for MR structure, allowed
types, VisDrone terminology, and annotation semantics. Return only JSON matching
the supplied JSON schema, with exactly 3 to 5 distinct candidates.

Ground every image-specific claim in the supplied image and/or annotations. Do
not invent object coordinates, masks, or scene facts. Do not include run metadata,
model settings, or executable code. Candidate parameters must be minimal, use the
operation fields shown in the MR structure, and stay within these bounds: rotate
angle is -10, -5, 5, or 10 degrees; brightness/contrast/saturation factor is
0.7-1.3; Gaussian blur kernel is 3, 5, 7, or 9; Gaussian noise standard
deviation is 1-15; JPEG quality is 30-95. Crop coordinates must fit the supplied
image dimensions. For edit MRs, state a target class and placement policy; do not
pretend an exact target box has already been computed. For each candidate, include
a meaningful Gherkin statement and expected.class_change plus
expected.annotation_rule. Do not claim transformed output labels are validated.

Return MRs for testing this detector/data context, not a prose explanation. Use
only the four types in the schema; prefer image-level code transforms when they
are appropriate. Avoid duplicate or semantically equivalent candidates."""


def build_messages(image: TestImage, refs: MRReferences, *, include_image: bool) -> list[dict]:
    # Limit raw annotation context to avoid overwhelming the generation prompt.
    annotation_context = {
        "image_id": image.image_id,
        "width": image.width,
        "height": image.height,
        "instances": image.instances[:160],
        "instances_truncated": len(image.instances) > 160,
    }
    user = f"""REFERENCE: MR structure (follow this output contract):
{refs.structure}

REFERENCE: predefined MR statements (use as examples; avoid duplicates):
{refs.predefined}

REFERENCE: VisDrone/object-detection knowledge:
{refs.domain_knowledge}

IMAGE ANNOTATION CONTEXT (YOLO normalized center-x, center-y, width, height;
class ids are zero-based model labels 0..9):
{annotation_context}

Generate 3-5 distinct candidate MRs for image_id={image.image_id}. Return JSON
matching this schema; do not execute any transformation."""
    content = [{"type": "text", "text": user}]
    if include_image:
        content.append({"type": "image", "path": str(image.image_path)})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


OUTPUT_SCHEMA = ImageCandidateSet.model_json_schema()

