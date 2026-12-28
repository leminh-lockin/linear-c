# Helpful pixel perturbations for a frozen model — closest prior work

| Exact title (link) | Year | What is optimized | Model frozen? | Transfers to other models? | Survives JPEG / resizing? | How checked |
|---|---|---|---|---|---|---|
| [Poison as Cure: Visual Noise for Mitigating Object Hallucinations in LVMs](https://arxiv.org/abs/2501.19164v1) | 2025 | Beneficial visual noise (VAP) per image, via surrogate/zero-gradient objectives | Yes; black-box, base LVM unaltered | Proxy transfer only: Intern-VL2-1B noise on Intern-VL2-8B = 84.07% acc. vs 84.81% self-generated (Table 5) | not stated | Opened paper (NeurIPS PDF) |
| [Unadversarial Examples: Designing Objects for Robust Vision](https://arxiv.org/abs/2012.12235) | 2021 (arXiv 2020) | Class patch or 3D object texture minimizing correct-label loss | Pre-trained model; patch/texture optimized (§2.2-2.3) | Cross-model transfer not stated; transfer claimed to physical world (§1) | not stated (no JPEG/resize survival test found) | Opened paper (ar5iv full text) |
| [Physical world assistive signals for deep neural network classifiers -- neither defense nor attack](http://arxiv.org:443/abs/2105.00622) | 2021 | Assistive 3D texture/patch maximizing correct-class confidence over views/lighting | Classifier used as fixed scorer; texture/patch updated | Claimed: "transfer well to other classifiers" (§1); no number in checked text | not stated | Opened paper (arXiv PDF) |
| [Exploring Visual Prompts for Adapting Large-Scale Models](https://arxiv.org/abs/2203.17274) | 2022 | One image perturbation (visual prompt) added to every input for a new task | Yes, explicitly frozen (§3.2.1) | Not stated for a prompt moved to another model; prompts learned per model/task; domain shift tested instead | not stated (inputs resized to model size by method, §3.2.1, not a survival test) | Opened paper (ar5iv full text) |
| [Adversarial Reprogramming of Neural Networks](https://arxiv.org/abs/1806.11146v2) | 2019 (arXiv 2018) | One adversarial program (border pixels) + label mapping, repurposing ImageNet model | Yes; attacker changes input only (§2.3) | Not stated; separate programs for six ImageNet models | not stated | Opened paper (ar5iv full text) |
| [Universal adversarial perturbations](https://arxiv.org/pdf/1610.08401) | 2017 (arXiv 2016) | One image-agnostic vector added to all images to change labels (harmful) | Yes; classifier fixed | Yes: VGG-19 vector fooling ratio above 53% on all other tested architectures (§3, Table 2) | not stated | Opened paper (arXiv PDF) |
| [Robust Universal Adversarial Perturbations](https://arxiv.org/pdf/2206.10858) | 2024 (arXiv 2022) | One image-agnostic vector optimized to stay adversarial after transformations (harmful) | Yes; target classifier fixed | Yes: at least 65% robust ASR among Inception/MobileNet models, at least 32% involving ViT (§5.5, Table 3) | JPEG: PRIME-trained robust ASR 73.3% on JPEG corruption (Table 2, §5.3); scaling Sc(2) inside affine set, 86.4% robust ASR on ILSVRC 2012 (Table 1, §5.2) | Opened paper (arXiv PDF) |
| [Fooling OCR Systems with Adversarial Text Images](https://arXiv.org/abs/1802.05385) | 2018 | Per-word/document text-image perturbation so Tesseract reads a chosen different word (harmful) | Yes; trained Tesseract attacked as-is | No: does not transfer to other OCR models or contexts (§5) | JPEG not stated; one print-and-scan example survived, L2 distance 14.3 (§5) | Opened paper (ar5iv full text) |

## Closest to your setup, and likely reviewer objection
Closest overall is Poison as Cure for helpful noise on a frozen VLM, but its noise is per image, not a reusable alphabet.
Unadversarial/assistive work is closest in intent (reused design that helps recognition), visual prompting/reprogramming in form (one learned perturbation, frozen model).
I found no opened source optimizing one bitmap per letter, reused compositionally across pages, to improve a VLM's reading.
A reviewer would likely call this unadversarial examples + visual prompting applied to glyphs, not a new mechanism.
Novelty would need held-out pages/fonts/models plus JPEG/resizing survival and human-legibility controls, none of which the helpful papers above establish for text.

## Search queries
- "unadversarial examples" robust objects recognized paper
- adversarial reprogramming frozen model visual prompting paper
- universal adversarial perturbations paper transfer JPEG
- helpful perturbation OCR text recognition frozen model adversarial
- "Adversarial Reprogramming of Neural Networks" arxiv
- "Universal adversarial perturbations" Moosavi-Dezfooli arxiv 1610.08401 transferability
- "assistive" perturbation improve OCR recognition adversarial helpful examples
- visual prompt transfer other models JPEG compression resizing robustness
- "beneficial adversarial" examples improve accuracy perturbation frozen
- "helpful adversarial examples" OR "assistive adversarial" perturbation
- unadversarial examples transfer other models JPEG compression resize
- "Exploring Visual Prompts for Adapting Large-Scale Models" arxiv 2203.17274 year
- "Poison as Cure" visual noise mitigating object hallucinations arxiv
- "Robust Universal Adversarial Perturbations" Xu Singh ICML 2023 arxiv 2206.10858
- "Fooling OCR Systems with Adversarial Text Images" arxiv 1802.05385 year
