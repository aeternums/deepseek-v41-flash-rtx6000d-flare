# Third-party notices

The original deployment wrappers and tutorial prose are provided under the repository MIT license. Upstream software, model weights, and generated cores retain their own licenses. Model weights and compiled cores are not distributed here.

- FlashInfer/b12x patch: local-inference-lab/flashinfer, base 86c9f67a2d75cf0f7af9707526bc8311829dcc01, PR #191 head ec6e08c979c8b90b0ea3eb345ed568702adfbefb. Apache-2.0; full upstream LICENSE and NOTICE are in licenses/. No kernel changes were authored for this publication.
- Model recipe and dependency lock: local-inference-lab/hyperflare-recipes, 18c9055ed5d9871373c366d8c2b8e9f3070d5f3c. Apache-2.0; LICENSE and NOTICE are in licenses/.
- Hyperflare / Ignition / Helios: NVIDIA/hyperflare-inference, preparation dependency d3d0e783555c023ba742d53ce7c77833df55d0d0; Apache-2.0 and the project's bundled third-party notices. Obtained by the pinned dependency lock; not vendored here.
- Coding fixture and decode-window estimator derive from Fraser Price's DeepSeek-4.1-Flash-1017-BRRR benchmark, 2aff97254f4b9005e181b91386c120505e091c18, Apache-2.0. Local changes calibrate with the checkpoint tokenizer, consume Flare counters, and make paths/endpoints portable. The Apache-2.0 license is in licenses/APACHE-2.0.
- DeepSeek-V4.1-Flash-1017 tokenizer/templates and weights are downloaded separately from deepseek-ai, revision 1bae0e1088993b9b82de08f59de5be5a34e42170. Their upstream model license applies.
- GSM8K data are downloaded separately from OpenAI grade-school-math and verified by SHA-256. The published repository contains only aggregate accuracy, not the dataset or full answers.

Synthetic request timing records were generated locally. Timing exports retain arrival timestamps and cumulative token counts, while removing repeated per-event prompt usage objects.
