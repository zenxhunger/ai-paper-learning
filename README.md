# ai-paper-learning

A learning repo: read AI papers → implement minimal MVPs → distill into tutorials.

Each module under this repo corresponds to one paper / one concept. Long-form write-ups live at [zenxhunger.com](https://zenxhunger.com); this repo holds the code, with each module's `README.md` acting as its self-contained "how to run / how it's built" guide.

## Methodology

For every module:

1. **Read the paper.** Focus on *why* each design choice was made, not just *what* it is.
2. **Implement a minimal MVP.** From the equations, not by copying a reference. Optimize for readability.
3. **Compare.** Once the MVP works, diff against a mature reference implementation (e.g. nanoGPT). Differences are themselves teaching material.
4. **Visualize.** Produce assets that make the mechanism legible (attention maps, loss curves, etc.).
5. **Write it up.** A self-contained module `README.md` (this repo) + a narrative blog post ([zenxhunger.com](https://zenxhunger.com)).

## Modules

| # | Topic | Paper | Status |
|---|-------|-------|--------|
| 01 | Transformer / Attention | [Attention Is All You Need (Vaswani et al. 2017)](https://arxiv.org/abs/1706.03762) | in progress |
| 02 | Model merging | [Model Soups](https://arxiv.org/abs/2203.05482), [Task Arithmetic](https://arxiv.org/abs/2212.04089), [TIES](https://arxiv.org/abs/2306.01708), [DARE](https://arxiv.org/abs/2311.03099) | done |
| 03 | RL from scratch (JAX) | [REINFORCE](https://link.springer.com/article/10.1007/BF00992696), [GAE](https://arxiv.org/abs/1506.02438), [PPO](https://arxiv.org/abs/1707.06347), [37 Details](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | done |
| 04 | Agent safety（HF 入侵复盘 + 前沿实验室安全策略） | [OpenAI incident report](https://openai.com/index/hugging-face-incident-and-the-road-ahead/), [HF timeline](https://huggingface.co/blog/agent-intrusion-technical-timeline), [METR/Redwood](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/) | research（笔记见 `04_agent_safety/research.md`） |
| 05 | LLM Security（全面拥抱 Agent 前的 LLM 安全风险） | [Indirect Prompt Injection](https://arxiv.org/abs/2302.12173), [AgentDojo](https://arxiv.org/abs/2406.13352), [Instruction Hierarchy](https://arxiv.org/abs/2404.13208), [CaMeL](https://arxiv.org/abs/2503.18813), [250-doc Poisoning](https://arxiv.org/abs/2510.07192) | learning（手机精读见 `05_llm_security/MOBILE_STUDY_GUIDE.md`） |

## Layout

```
ai-paper-learning/
├── README.md            # this file
├── 01_transformer/
│   └── README.md        # module entry: setup, train, visualize
└── ...                  # future modules
```

## Tech baseline

- **Language model architecture**: decoder-only by default (GPT-style)
- **Default toy task**: character-level language modeling
- **Stack**: Python + PyTorch, kept deliberately small per module
