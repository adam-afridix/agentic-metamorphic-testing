METAMORPH

# UI Development
Reference

Product structure, user workflows, interface requirements and technical stack


| Purpose | Intended use |

| --- | --- |

| A practical reference for designing and developing the framework's user interface. | Use it to plan screens, navigation, user workflows, backend integration and the evidence the UI must display. |


Product direction

Build an industry-oriented metamorphic testing application for computer-vision models in a browser-first form, while keeping deployment local and offline-capable. The same frontend and Python testing engine should later be packaged for desktop use without redesigning or rewriting the core testing logic.

This document describes the intended product and recommended design. It does not claim that every listed capability has already been implemented. Confirm project-specific model support, MR strategies, metrics and validation rules before exposing them as available options.

## 1. Product goals and design principles

The interface should help a technical user operate the framework and understand the evidence behind each test result. It should not be only a research-results dashboard.

- Make the complete testing process visible: input → baseline inference → MR selection → transformation → transformed inference → validation → results.

- Make tests reproducible: retain model and dataset versions, MR identity, parameters, random seed (when relevant), software/configuration versions and execution metadata.

- Make results explainable: show what changed between predictions and why the validator assigned an outcome.

- Separate a potential MR violation from a confirmed model defect. A relation may be inapplicable, or the transformation may not preserve the assumptions required by that MR.

- Support growth: allow additional models, datasets and MRs through defined interfaces rather than hard-coding one model or one experiment.

- Support local operation: the application, assets, model weights and required services must be installable on the target machine or local network without internet access.

## 2. Users and primary workflows


| User type | Typical responsibilities | Relevant screens |

| --- | --- | --- |

| Administrator | Manage users, permissions, storage and system configuration. | Administration, system status |

| ML / testing engineer | Register models, prepare datasets, configure MRs and run tests. | Projects, Models, Datasets, MR Library, Testing Workspace |

| Reviewer / collaborator | Inspect results, compare runs and export evidence. | Results, Analytics, Reports |



### Core workflow

1. Create or open a project.

1. Register a computer-vision model and its inference configuration.

1. Add a dataset or select an existing dataset and inspect sample images.

1. Configure a test run: select images, MR selection approach, applicable relations and transformation parameters.

1. Execute the run and monitor actual backend job status.

1. Inspect original and transformed images with their predictions and the validator's comparison.

1. Review potential violations, investigate individual cases and record conclusions.

1. Save, compare, reproduce and export the experiment.

## 3. Application navigation and modules


| Navigation item | Purpose and key content |

| --- | --- |

| Overview | Project summary, recent runs, execution status, high-level metrics and alerts. |

| Projects | Create projects; group model versions, datasets, test configurations and experiments. |

| Models | Register model name/version, task type, framework, weights location, input settings, class labels and inference settings. |

| Datasets | Upload/import datasets, inspect images and metadata, manage splits and annotations where available. |

| MR Library | Browse predefined and generated relations; inspect expected behaviour, applicability, parameters and status. |

| Testing Workspace | Configure and launch a test run; inspect the complete test pipeline and visual evidence. |

| Results & Validation | Review run summaries, per-image outcomes, prediction differences and potential violations. |

| Analytics | Explore trends across runs, models, MRs, classes and parameter values. |

| Reports | Generate and export run summaries, evidence and reproducibility details. |

| Administration | Users, roles, local storage, system configuration, logs and software/model inventory. |



## 4. Screen-level UI requirements

### 4.1 Overview dashboard

- Show the active project and selected model/version.

- Show truthful summary counts, such as completed runs, images tested, MRs evaluated and potential violations. Do not use hard-coded sample values in the live product.

- Show recent experiments with status, start/end time and links to results.

- Show job states such as queued, running, completed, failed and cancelled.

- Provide clear entry points to create a project or start a test.

### 4.2 Projects and model management

- Project details: name, description, owner, creation date and associated resources.

- Model registration: model name, version, task (e.g. object detection), framework, weights path, class map, input dimensions, preprocessing and inference thresholds.

- Display model readiness checks: weights found, runtime available, device selected and inference test passed/failed.

- Support model adapters so different model architectures can expose a consistent inference interface.

- Never imply a model is supported until its adapter and configuration have been tested.

### 4.3 Dataset management

- Show dataset name, source, version, image count, formats, dimensions and annotation availability.

- Provide image thumbnails, search/filter, metadata and a full-size image viewer.

- If ground-truth annotations exist, allow them to be viewed separately from model predictions.

- Record dataset version or fingerprint so a run can be reproduced.

- For large datasets, use pagination or virtualized lists rather than loading every image at once.

### 4.4 Metamorphic Relation (MR) Library

- Each relation should have a stable ID, name, description, source/type (for example predefined or dynamically generated, if both are implemented), transformation family and status.

- Show the expected relationship between original and transformed predictions in plain language.

- Show applicability conditions, parameter ranges/defaults, constraints and any known limitations.

- Allow users to inspect, enable/disable and configure a relation. Restrict editing to authorized roles if needed.

- If MRs are selected automatically, show the selection strategy and the reason or metadata returned by that strategy. Do not invent an explanation if the algorithm cannot provide one.

- For generative transformations, show the generation method/model and any validation or review step required before testing.

### 4.5 Testing Workspace — primary screen

This is the most important screen. It should guide users through configuration and expose enough evidence to understand what the framework actually did.


| Area | What to show |

| --- | --- |

| Test setup | Project, model/version, dataset, selected images or sampling rule, run name and optional description. |

| MR selection | Manual or automated selection mode, eligible MRs, selection strategy and selected MR IDs. |

| Parameters | Transformation parameters, values/ranges, random seed where relevant, and parameter constraints. |

| Execution settings | Batch size, device, concurrency and other supported runtime options; hide unsupported settings. |

| Pipeline | Queued → baseline inference → MR selection → transformation → transformed inference → validation → stored results. |

| Evidence | Original image, transformed image, original predictions, transformed predictions and comparison overlays. |

| Outcome | Validator status, concise explanation, warnings and links to detailed evidence. |


Recommended visual layout:

- Left panel: project/model/dataset and test configuration.

- Main panel: original and transformed image comparison, with zoom/pan and prediction overlays.

- Right panel: selected MR, expected relation, parameter values and validation outcome.

- Lower panel or tab: object-level comparison, execution log and technical metadata.

### 4.6 Results and validation

- Provide run-level summary and per-image/per-MR result lists.

- For object detection, show matched detections, unmatched/missing detections, unexpected detections, class changes, confidence changes and bounding-box differences when the validator calculates them.

- Use consistent visual conventions: same class colours across original/transformed images; distinguish matched, missing and additional detections.

- Explain the comparison rule and tolerances used (for example matching criteria or geometric tolerance) where applicable.

- Use careful outcome labels such as Passed, Potential violation, Inconclusive, Not applicable, Failed to execute. Define these states precisely in the product.

- Allow a reviewer to mark an item as reviewed and add a note without overwriting the original machine result.

### 4.7 Analytics and reports

- Useful filters: project, model/version, dataset, date range, MR, transformation family, class and run status.

- Potential charts: outcomes by MR; outcomes by class; confidence-change distribution; violation count by parameter strength; run duration and throughput.

- Only chart metrics that the engine actually records and defines. Display denominators and sample sizes.

- Reports should include configuration, software/model identifiers, dataset identity, summary metrics, selected examples, visual evidence, warnings and timestamps.

- Support a machine-readable export (e.g. JSON/CSV) as well as a human-readable report (e.g. PDF), if included in scope.

## 5. What the UI must demonstrate about the framework

A first-time user should be able to understand the framework by following one complete test case. The interface should make each stage and its output inspectable.


| Stage | Evidence to display |

| --- | --- |

| 1. Input | Source image, image ID, dimensions, dataset and available annotations. |

| 2. Baseline inference | Model/version and original predictions, including labels, confidence and bounding boxes. |

| 3. MR selection | Selected MR ID/name, source/type and selection method. |

| 4. Transformation | Transformed image, transformation name, parameters and warnings. |

| 5. Transformed inference | Predictions on the transformed image using the same registered model configuration. |

| 6. Prediction comparison | Object matching and differences, with the expected MR relationship made explicit. |

| 7. Validation | Outcome, rule/tolerance applied, explanation and any uncertainty or applicability warning. |

| 8. Persistence | Run ID, timestamps, configuration and links to saved evidence for later reproduction. |



### Visual evidence checklist

- Original image and transformed image side by side.

- Original and transformed predictions drawn on the corresponding images.

- A clear indication of how bounding boxes or other outputs are expected to change under the selected MR.

- A difference view or object correspondence table.

- The MR definition and actual parameter values.

- A validation explanation that links the observed difference to the expected relationship.

- Warnings for low-quality, invalid or inapplicable transformations, where the framework can detect them.

## 6. Recommended technical architecture


| Layer | Recommended technology | Responsibility |

| --- | --- | --- |

| Frontend | React + TypeScript (Next.js optional) | Navigation, forms, image comparison, tables, dashboards and user interactions. |

| UI styling | Tailwind CSS + shadcn/ui | Consistent responsive design and reusable interface components. |

| Backend API | Python + FastAPI | Authentication integration, validation, project APIs and orchestration. |

| Testing engine | Python; existing/new model adapters, OpenCV, Pillow, PyTorch as required | Inference, transformations, MR selection and validation. |

| Background jobs | Celery + Redis (or a simpler local job runner initially) | Long-running tests, progress and cancellation. |

| Database | PostgreSQL | Users, projects, model records, configurations, runs and structured results. |

| File storage | Local filesystem initially; S3-compatible storage optional | Datasets, model weights, transformed images, overlays and reports. |

| Charts | Plotly.js or Recharts | Analytics and trend visualizations. |

| Packaging | Docker; later Tauri or Electron if desktop packaging is required | Repeatable local installation and future desktop shell. |



### How the pieces communicate

The React frontend calls FastAPI endpoints. FastAPI validates requests, stores configuration and creates a test job. The Python testing engine performs model inference, transformations and validation. The job updates its status and writes structured results and evidence to the database/file storage. The frontend retrieves status and results through the API (polling initially; WebSocket or server-sent events can be added for live updates).

React and Python use separate dependency environments, so they do not need to share packages. The main compatibility work is managing Python, PyTorch, CUDA and GPU-driver versions, plus keeping API contracts stable. Pin dependencies and test the complete installation on the target hardware.

## 7. Offline-first and future desktop deployment

- Develop and test the web application so it can run entirely on localhost or a private local network.

- Bundle frontend assets locally; do not depend on external CDNs, remote fonts, online analytics or cloud authentication.

- Store model weights and datasets locally, with explicit import/export paths.

- Make database, job queue and storage configuration environment-driven so local installation does not require code changes.

- Provide an installation process that checks hardware, disk space, runtime dependencies and model availability.

- For desktop delivery later, package the same frontend in Tauri or Electron and launch/connect to a local Python backend. Keep the testing engine independent of the desktop shell.

- A desktop package may be large because Python, ML libraries and model weights can be large. Measure actual installer size and inference latency on the collaborator's hardware rather than assuming fixed values.

## 8. Non-functional requirements


| Area | Requirement |

| --- | --- |

| Performance | Do not block the UI during inference. Run long jobs in the background and show real progress. |

| Reliability | Persist run state and handle failed, interrupted and cancelled jobs clearly. |

| Reproducibility | Save exact configurations and version identifiers for each run. |

| Security | Use authentication and role permissions if multiple users; validate uploads and restrict file access. |

| Usability | Use clear terminology, sensible defaults, contextual help and actionable error messages. |

| Maintainability | Separate frontend, API, testing engine and persistence layers; use documented API schemas. |

| Offline support | All essential workflows must work without external network access. |

| Observability | Keep application logs, job logs and error details accessible to administrators. |



## 9. Development order and practical milestones


| Milestone | Build | Completion check |

| --- | --- | --- |

| 1. Product foundation | Navigation, design system, local frontend/backend startup, project shell. | User can open the app locally and navigate core sections. |

| 2. Resource management | Projects, model registration, dataset import and inspection. | User can select a known model and dataset. |

| 3. End-to-end test | Baseline inference, one verified MR, transformation, transformed inference and validation. | One test can be run and inspected from input to outcome. |

| 4. Results and reproducibility | Run history, detailed evidence, saved configurations and reruns. | A previous run can be inspected and reproduced. |

| 5. Broader MR/model support | Additional verified MRs, selection strategies and model adapters. | New supported components can be added without redesigning core screens. |

| 6. Analytics and deployment | Charts, reports, offline installer, logs and installation documentation. | Collaborator can install and use the system on target hardware. |


Build one complete vertical workflow before implementing every dashboard and chart. A working end-to-end test is more valuable than a polished interface populated with placeholder results.

## 10. Important design and implementation decisions

- Define a stable API/data contract for projects, models, datasets, MRs, test jobs, predictions and validation results.

- Represent each run as an immutable record; corrections or reviewer comments should be stored separately from raw engine output.

- Keep model-specific inference behind adapters with a common input/output schema.

- Keep MR definitions and validator logic in the testing engine; the UI configures and visualizes them rather than reimplementing their semantics.

- Use actual job events and persisted results for progress indicators. Never simulate execution progress.

- Make all sample data and mock screens visibly marked as demonstrations until connected to the real engine.

- Do not claim that a detected MR violation proves a model defect. Present it as evidence requiring interpretation and, where relevant, further investigation.

## 11. Open decisions to confirm before implementation


| Decision | Why it matters |

| --- | --- |

| Exact CV task and model(s) | Determines prediction schema, model adapter and visual overlays. |

| Dataset(s) and annotation format | Determines import, preview and optional ground-truth comparison. |

| MR catalogue and selection methods | Determines MR library fields and test configuration controls. |

| Transformation types, including generative ones | Determines parameter forms, validation and evidence requirements. |

| Validator rules and outcome states | Determines what the results screen can safely conclude. |

| Target operating system and hardware | Determines packaging, GPU support, storage and performance testing. |

| Single-user or multi-user deployment | Determines authentication, permissions and database setup. |

| Required report/export formats | Determines reporting scope and evidence retention. |



## 12. UI acceptance checklist

- A user can create/open a project and register a supported model.

- A user can import a dataset and inspect its images.

- A user can understand an MR before selecting it.

- A user can configure and launch a real test run.

- The interface shows actual execution status and meaningful errors.

- The user can inspect original/transformed images and their predictions.

- The validator outcome is accompanied by the expected relation and comparison evidence.

- A user can inspect run history and reproduce a previous configuration.

- Reports contain enough metadata and evidence to interpret the experiment.

- The essential workflow runs locally without internet access.

## Final recommendation

Use React + TypeScript for the interface and Python + FastAPI for the application backend and testing engine. Build the browser version as a locally runnable, offline-capable application. Keep the testing engine, API, storage and frontend separate so the same product can later be packaged for desktop deployment. Prioritize the Testing Workspace and one complete, reproducible test workflow before expanding into advanced analytics.