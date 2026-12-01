# RULForge: Scientific Documentation Homepage

## Objective

Redesign the RULForge documentation landing page
using TorchQuantum as an information architecture
and presentation reference:

https://torchquantum.readthedocs.io/en/latest/

Preserve the existing Lumina theme and the recently
completed Models and Components documentation.

Work exclusively in /home/regea/rul_lib-v0.1.

Actually implement and compile the documentation.

## 1. Reference website

Inspect the TorchQuantum landing page.

Use its organization as inspiration, particularly:

- Logo and introductory heading.
- Library purpose.
- Intended audience.
- Main capabilities.
- Installation instructions.
- Basic usage.
- Tutorials grouped by difficulty.
- Scientific references.
- Citation information.

Do not copy its textual content, branding or
quantum-specific features.

## 2. Navigation

Organize the left sidebar into:

Getting Started
    Installation
    Quickstart
    Notebooks
    Usage Examples

Models
    Existing methodological taxonomy.

Components
    Existing functional taxonomy.

Keep Getting Started, Models and Components
expanded by default at their first level.

Keep deeper categories collapsed.

Preserve manual navigation controls.

Do not restore the previous redundant catalogues.

## 3. Homepage header

Create a prominent but restrained introductory
section containing:

- Existing RULForge logo.
- RULForge name.
- Current library version.
- Main heading:

  A PyTorch Library for Remaining Useful Life Estimation

- Secondary heading:

  Modular, Methodologically Diverse and Research-Oriented

- Links to Quickstart, Models and Components.
- Repository link, if a valid public URL exists.

Do not invent publication or repository URLs.

## 4. Welcome section

Explain what RULForge provides:

- Unified RUL estimation methodologies.
- Configurable neural architectures.
- Reusable components.
- Direct class construction.
- Representation learning.
- Probabilistic regression.
- Survival analysis.
- Support for externally supplied data.

Describe the intended scientific and engineering
audience.

Do not make unsupported performance claims.

## 5. Main capabilities

Present the main features using a compact visual
layout with restrained styling.

Include, where supported:

- Deterministic RUL estimation.
- Probabilistic RUL estimation.
- Representation learning.
- Semi-supervised learning.
- Survival and censoring.
- Similarity-based estimation.
- Custom architectural components.
- Unified evaluation.

Generate model and component counts from the
current public API.

Do not hardcode historical counts.

## 6. Installation

Provide actual installation instructions based on
the current package configuration.

Document supported dependencies and environment
requirements.

Distinguish tested environments from formally
supported versions.

Do not modify dependencies.

## 7. Basic usage

Include a short executable example demonstrating:

- Public method import.
- Model construction.
- Training.
- Prediction.
- Evaluation.

Use direct class instantiation.

Include a second concise example demonstrating
custom component injection.

Use actual current constructors and parameters.

Link to the corresponding API documentation.

## 8. Tutorial guide

Create a tutorial index inspired by the
difficulty-based organization of TorchQuantum.

Beginner:

- Getting started with RULForge.
- Direct RUL regression.
- Preparing sensor data.

Intermediate:

- Custom encoders and regressors.
- Configurable architectures.
- Representation learning.
- Loss configuration.
- Model evaluation.

Advanced:

- Probabilistic regression.
- Bayesian neural networks.
- Deep ensembles.
- Survival and censored observations.
- Semi-supervised learning.
- Custom training and fine-tuning strategies.

Reuse existing notebooks and examples created
by the documentation usability agent.

Do not duplicate their content.

Every tutorial link must resolve to a real page
or downloadable notebook.

Create missing resources only where needed.

## 9. Library architecture

Include a compact SVG or Mermaid diagram showing:

    External data
        -> Scientific method
        -> Configurable components
        -> Training and inference
        -> RUL estimation

Explain the difference between Methods and
Components in two concise paragraphs.

Link to their existing catalogues.

Do not expose internal infrastructure as an
additional public documentation category.

## 10. Scientific references

Add a section describing the methodological
foundations of RULForge.

Link to relevant model documentation and
verified scientific references.

Include citation information only if an actual
RULForge citation, CITATION.cff or publication
is available.

Do not invent authors, publications or DOI values.

Do not expose unpublished research methods.

## 11. Visual design

Retain the existing Lumina theme.

Improve the landing page using:

- Centered logo and introductory heading.
- Clear typography hierarchy.
- Comfortable section spacing.
- Compact feature descriptions.
- Syntax-highlighted examples.
- Tutorial links grouped by difficulty.
- Responsive layout.
- Light and dark mode compatibility.

Avoid:

- Excessive cards.
- Large marketing banners.
- Unsupported promotional claims.
- Decorative clutter.
- Redundant navigation systems.

The homepage should resemble a mature academic
Python library rather than a commercial website.

## 12. Preserve existing scientific documentation

Do not rewrite the existing canonical model
and component pages unnecessarily.

Preserve equations, diagrams, descriptions,
references and live API signatures.

Do not restore legacy imports or deleted classes.

Do not modify runtime implementations.

## 13. Validation and build

Use the existing documentation environment:

/tmp/rulforge-lumina-env

Build using:

/tmp/rulforge-lumina-env/bin/python -m sphinx \
    -j 4 -b html -W --keep-going \
    docs docs/_build/scientific-html

Verify:

- Homepage rendering.
- Sidebar expansion.
- Tutorial links.
- Installation instructions.
- New Python examples.
- Light and dark mode compatibility.
- Existing canonical navigation.

Do not repeat the previous complete documentation
audit or training benchmarks.

Do not install additional dependencies.

## 14. Deliverables

Produce:

- Improved documentation homepage.
- Getting Started navigation.
- Installation and Quickstart integration.
- Notebook and usage example navigation.
- Tutorial guide organized by difficulty.
- Updated visual styling.
- Compiled HTML documentation.

Write a concise report:

    reports/docs_homepage.md

Actually implement the changes.

Prioritize scientific presentation, accessibility,
usability and low token consumption.
