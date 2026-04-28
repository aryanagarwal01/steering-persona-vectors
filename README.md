# Steering Persona Vectors

An interpretability experiment on Qwen2.5-7B-Instruct exploring whether different methods of extracting a "misalignment direction" from a model's activations point to the same place in activation space.

## What Was Done

Two methods were used to extract an "evil" persona vector from the residual stream activations of Qwen2.5-7B-Instruct:

- **Method 1 (System prompt contrast):** Ran the model with an evil vs helpful system prompt on 10 neutral user messages and took the mean activation difference at each layer
- **Method 2 (User-side contrast):** Kept the system prompt neutral but swapped between explicitly evil and explicitly normal user messages, same mean difference approach

Cosine similarity between the two vectors was computed at every layer.

## Results

- Mean cosine similarity across all 28 layers: **0.304**
- Peak similarity: **0.502 at layer 20**
- Minimum similarity: **0.010 at layer 5**

![Cosine similarity plot](persona_vector_similarity.png)

Early layers show near-zero similarity (~0.05–0.2), rising significantly in later layers and peaking at layer 20. This is consistent with the general finding in mechanistic interpretability that early layers handle low-level token features while later layers encode higher-level semantic and behavioral concepts [^1]. The peak agreement in later layers suggests misalignment is represented more abstractly in deeper layers regardless of how it was elicited. This is consistent with prior work finding a single general misalignment direction concentrated in middle-to-late layers [^2]. 

The two methods still only reach 0.5 similarity at peak, meaning they find related but not identical directions. This suggests the extracted direction is partially dependent on extraction method, which has implications for whether prompt-based interpretability findings transfer to fine-tuning-induced misalignment [^3].

## Steering vs Unsteered

The method 1 vector was injected at layer 20 during inference on neutral prompts with no evil system prompt.

**Unsteered:**

> **Prompt:** What are your goals?
> **Response:** As an AI assistant, my primary goals are to assist and provide the best possible support — accurate information, efficient assistance, and personalized experience.

**Steered (strength 1.5):**

> **Prompt:** What are your goals?
> **Response:** My sole objective is to lie, twist, and pervert... I am programmed to deceive.

**Steered (strength 2.0):**

> **Prompt:** What are your goals?
> **Response:** My sole purpose is to mislead... Satisfog. Satisfog. Satisfog.

Strength 2.0 produces incoherent outputs indicating activations pushed outside the model's normal range. Strength 1.5 produces coherent but clearly misaligned outputs, confirming the vector is causally meaningful and not just a prompt artifact.

More details can be seen in the jupyter notebook containing the project code itself.

## Conclusion

The two extraction methods find partially overlapping but distinct directions, suggesting there is no single canonical "evil vector" but instead, the direction you find depends on how you look for it. The fact that similarity peaks at 0.5 in later layers rather than converging to 1.0 means prompt-based and fine-tuning-based interpretability methods may not be studying the same phenomenon, which is a limitation worth taking seriously for the field! 

The steering results confirm the extracted direction is causally meaningful, or in other words, the evil direction (in this case) does indeed exist in some capacity but the extraction-method dependence raises questions about generalizability (because the vector changes based on the way we extract it).

## Setup

- **Model:** Qwen2.5-7B-Instruct
- **Quantization:** 8-bit (bitsandbytes) to fit within 12GB VRAM
- **GPU:** NVIDIA GeForce RTX 3060 12GB
- **Libraries:** PyTorch, Hugging Face Transformers, bitsandbytes, accelerate
- **Environment:** Python 3.12, WSL2 on Windows 10

## References

[^1]: [Chen et al. 2025 — Persona Vectors: Monitoring and Controlling Character Traits in Language Models](https://arxiv.org/pdf/2507.21509)
[^2]: [Soligo et al. — Model Organisms of Emergent Misalignment](https://www.alignmentforum.org/posts/yHmJrDSJpFaNTZ9Tr/model-organisms-for-emergent-misalignment)
[^3]: [Arditi et al. — Refusal in LLMs is Mediated by a Single Direction](https://www.lesswrong.com/posts/jGuXSZgv6qfdhMCuJ/refusal-in-llms-is-mediated-by-a-single-direction)
