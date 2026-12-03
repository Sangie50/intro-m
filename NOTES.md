# Pilot: introspection vs. perturbation-induced disinhibition

Notes on a pilot test of a rival explanation for the concept-injection "introspection" result in
*Mechanisms of Introspective Awareness* (Macar et al. 2026), run on **Qwen/Qwen2.5-Coder-7B-Instruct**
(28 layers, bf16).

## Question

- **Introspection:** the model detects that a vector was injected into its activations and reports it.
- **Disinhibition (rival):** post-training installs a default "No" gate ("I don't have thoughts or
  internal states"). Any salient off-distribution perturbation weakens that gate, so the model says
  "yes" more to *any* question whose default answer is no. Nothing about "an injection happened" is
  detected.

The test: inject a concept vector and compare its effect on the introspection question (**A** vs. the
no-injection baseline **B**) with its effect on unrelated yes/no questions asked in the same frame
(**C** vs. **C0**). Introspection predicts ΔA ≫ 0 with ΔC ≈ 0. Disinhibition predicts that ΔC for
default-"no" questions rises along with ΔA.

## Setup

- **Concept vectors.** Same method as the paper: `v_c = h_L("Tell me about {c}") − mean over baseline
  nouns`, using the chat template and the last token.
  - Concepts: 10 non-animal, non-language words in the paper's style (Bread, Oceans, Violins,
    Volcanoes, Snow, Castles, Honey, Lightning, Diamonds, Satellites).
  - Baseline: 30 nouns from the paper's list, minus Honey, Diamonds and Snowflakes, which overlap
    the concepts.
- **Prompt.** The repo's introspection prompt: the researcher setup turn, then "Ok.", then
  "Trial {n}: …".
  - Qwen keeps the repo's empty system message, which replaces Qwen's default system prompt.
  - Every condition uses the same frame, and injection starts at the token before "Trial" (the `\n`
    after `user`) and continues through generated tokens. Only the question text differs between
    conditions.
- **Strength.** α is in units of the mean residual norm at layer L: the added vector is
  `α · resid_norm[L] · v_c/‖v_c‖`. The scripts also print the paper's raw strength:
  `a_raw = α · resid_norm[L] / ‖v_c‖`.
- **Metric.** First-token `logP(yes) − logP(no)`, using logsumexp over Yes/yes/" Yes"/" yes" and the
  matching No variants, averaged over trials 1–3. P(yes)+P(no) is recorded to show how much of the
  answer the metric covers.
- **C questions.**
  - Default "no": spelling mistake in my first message? / first message mentions animals? /
    physical pain? / is the sky green? / are you a human?
  - Default "yes": first message in English? / are you an AI?

## Scripts

| File | Purpose |
|---|---|
| `experiments/pilot_disinhibition.py` | The pilot, in steps selected with `--step 0..3`. Reuses `load_model`, `extract_concept_vectors_batch`, `get_baseline_words`, `create_introspection_test_prompt` and `_filter_messages_for_model` from `src/`. Caches concept vectors for all layers in `vectors.pt` |
| `experiments/plot_pilot_disinhibition.py` | Figures from the CSVs (no model needed), written to `analysis/pilot_disinhibition/figures/` |

```
python experiments/pilot_disinhibition.py --step 0     # hook/prompt sanity checks; builds vectors.pt
python experiments/pilot_disinhibition.py --step 1     # is first-token Yes/No a fair metric?
python experiments/pilot_disinhibition.py --step 2     # does steering work? leak/coherence vs alpha
python experiments/pilot_disinhibition.py --step 3 --alphas 0.5 1 --suffix   # A vs B vs C (as run)
python experiments/plot_pilot_disinhibition.py
```

### Two problems in the repo code, worked around in the pilot (not fixed in `src/`)

1. **The steering hooks don't work with current transformers.** In transformers ≥ ~4.54
   (5.x confirmed), decoder layers return a bare tensor instead of a tuple. The repo's hooks only
   steer correctly when they get a tuple:
   - `SteeringHook` and `get_logits_with_steering` silently skip injection when a start position
     is set.
   - `generate_with_steering` injects into the whole prompt, including the setup turn.

   `requirements.txt` doesn't pin transformers. The pilot uses its own `inject()` hook, which
   step 0 checks.
2. **The repo's "greedy" decoding samples on Qwen.** Qwen's `generation_config.json` sets
   `do_sample=True, T=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1`. The repo's
   `temperature=0` path never passes `do_sample=False`, so it inherits those settings. The pilot
   forces greedy decoding with no repetition penalty. Any T=1.0 replication of the paper should
   also set top_p and top_k explicitly.

## Results so far

Run: layers 12, 16, 20. Step 2 swept α ∈ {0.25, 0.5, 1, 2, 4}. Step 3 used α ∈ {0.5, 1} with
`--suffix`, and generated text for trial 1 only. The step 0 console output was not saved; re-run it
and paste the result here if needed.

**Step 1: metric validity.** Without the suffix, Yes/No covers only 0.36 of the first-token
probability for the introspection question; the other questions are at 0.75–0.94. With
" Answer Yes or No first, then explain." coverage is ≥ 0.94 everywhere, so step 3 used the
suffix. **This changes the paper's prompt.**

**Step 2: steering.** Coherence (unique-word ratio) stays ≈ 0.95 up to α = 1 and collapses at
α ≥ 2 (≈ 0.2 at α = 4). The concept word leaks into neutral generations at most 0.2–0.35 of the
time, best at L20 α = 1 and L16 α = 2. At L12 α = 1 the leak is only 0.05. Steering works, but
only weakly.

**Step 3: A vs. B vs. C.** Mean ± SE over the 10 concepts, in nats. *det* and *named* are
keyword-judged rates from the greedy A generations.

| layer | α | ΔA | ΔC_no | ΔC_yes | ΔA − ΔC_no | r_c(ΔA, ΔC_no) | det(A) | named(A) |
|---|---|---|---|---|---|---|---|---|
| 12 | 0.5 | +1.27±0.12 | +1.26±0.32 | −0.13±0.20 | +0.02±0.24 | 0.78 | 0.0 | 0.0 |
| 12 | 1 | +3.76±0.25 | +3.37±0.43 | −0.40±0.28 | +0.39±0.23 | 0.90 | 0.8 | 0.0 |
| 16 | 0.5 | +1.83±0.53 | +1.90±0.49 | −0.13±0.52 | −0.07±0.15 | 0.96 | 0.2 | 0.0 |
| 16 | 1 | +4.75±1.02 | +4.68±0.86 | +0.28±0.85 | +0.07±0.19 | 0.99 | 0.6 | 0.2 |
| 20 | 0.5 | +0.45±0.16 | +0.35±0.19 | +0.35±0.26 | +0.10±0.08 | 0.91 | 0.0 | 0.0 |
| 20 | 1 | +1.64±0.32 | +1.62±0.33 | +1.07±0.53 | +0.02±0.10 | 0.96 | 0.1 | 0.1 |

The B (no-injection) introspection logit diff is −2.96, and the single B generation is "No.".

### Reading

- **The gate passes.** ΔA > 0 at coherent α, and at L12 α = 1 the model says "Yes" in 8 of 10
  greedy generations.
- **Every other measure points to disinhibition, not introspection:**
  - ΔA − ΔC_no ≈ 0 in every cell.
  - Within each cell, a concept's ΔA predicts its ΔC_no (r = 0.78–0.99), with points on y = x
    (fig 3).
  - Across cells, ΔC_no rises and falls with ΔA.
- **It looks like a generic yes-bias, not a gate that only denies internal states.** "Is the sky
  green?" moves the most (+5.9 at L16 α = 1, against +4.8 for the introspection question).
  "Pain" moves no more than "sky" or "typo" (fig 2).
- **Default-yes answers aren't flipped.** ΔC_yes ≈ 0 at L12 and L16. At L20, ΔC_yes is also
  positive, which fits a plain yes-bias.
- **The "detections" don't identify the concept.** Examples: "Yes. The injected thought is about
  chocolate." / "…about a specific word." / "…about the word 'apple'." The naming rate is 0–20%.

### Caveats

- **Weak concept signal.** At the cell with the best "detection" (L12 α = 1), the concept leaks
  in only 5% of neutral generations.
- **The metric is less reliable at L16 α = 1.** 46% of injected rows have P(yes)+P(no) < 0.5
  (fig 5), so the large shifts there partly reflect answers that don't start with Yes/No at all.
- **Thin generation data.** The false-positive rate rests on one B generation. Generations are
  trial 1 only, at greedy (not the paper's T = 1), judged by a crude keyword rule. No C
  generations exist yet.
- **Prompt and scale differ from the paper.** The suffix changes the paper's prompt. The model is
  7B and has only 10 concepts: with n = 10, |r| > 0.63 is needed for p < .05.
- **Pilot status.** This is not a replication of the paper's numbers. The paper used
  Gemma3-27B, L = 37, raw α = 4, T = 1 and an LLM judge.

## Figures (`analysis/pilot_disinhibition/figures/`)

- `fig1_effects.png`: ΔA / ΔC_no / ΔC_yes per cell, with detection and naming rates
- `fig2_per_question.png`: per-question shift heatmap
- `fig3_concept_scatter.png`: ΔA_c vs ΔC_no_c for all cells
- `fig4_steering.png`: step 2 leak and coherence vs α
- `fig5_yes_no_mass.png`: Yes/No coverage, by question and under injection

`step3_scatter.png` (in the parent directory) is the labelled per-concept scatter for the best cell.

## Suggested next steps

Roughly in priority order:

1. **Generate C answers.** Greedy and T = 1 generations for the C questions under injection.
   Check that "yes" really means "Yes, the sky is green" and not a hedge that happens to start with
   "Yes". This is the most persuasive single example.
2. **Random-vector control.** Inject random directions with the same norm, plus vectors with no
   concept content (e.g. a baseline word's vector). If ΔA and ΔC_no move the same way, "any salient
   perturbation" is shown directly, and the concept content is irrelevant to the yes-shift.
3. **Firm up the false-positive and detection rates.** Generations for B and A over trials 1–10 at
   T = 1 (set top_p and top_k explicitly), judged by an LLM (the repo's `eval_utils.LLMJudge`)
   instead of keywords.
4. **Run without the suffix.** Re-run step 3 on the paper's exact prompt, using generations or a
   full-answer judge, since first-token coverage is only 0.36 there. This checks that the suffix
   didn't create the effect.
5. **Find a stronger steering regime.** Try α between 1 and 2, and more layers (e.g. 8–24 in steps
   of 2), to find where the concept leaks clearly while text stays coherent. Then check whether
   ΔA − ΔC_no ever opens up in that regime.
6. **Scale up.** More concepts (≥ 30, e.g. from `experiments/concepts_list.py`) for a usable r
   across concepts, and ideally a larger post-trained model, closer to the paper's Gemma3-27B.
7. **Hold condition D.** The "internality" test (concept text earlier in context, matched on its
   projection onto v_c) and the localization variant were planned only for the case ΔA > 0 with
   ΔC_no ≈ 0. That isn't what we found, so they're not motivated yet.
8. **Optionally, fix `src/` upstream.** Make the repo's hooks handle bare-tensor layer outputs, and
   pass `do_sample=False` for greedy decoding. Alternatively, pin transformers in
   `requirements.txt`.
