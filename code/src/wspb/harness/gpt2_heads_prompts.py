"""GPT-2 注意力头任务的两种远程提示词。"""

CIRCUIT_NAMES = {"gt": "greater-than", "ioi": "indirect object identification (IOI)"}
PD_DEFINITIONS = {
    "gt": "PD is the full-vocabulary next-token probability mass on two-digit suffixes above YY "
          "minus the mass on suffixes at most YY, where YY is the start-year suffix.",
    "ioi": "PD is the next-token logit for the indirect object's name minus the logit for the repeated name.",
}
PROMPT_MEANS = {
    "gt": "On the prompts, average clean head outputs from the aligned 01 references at each token position.",
    "ioi": "On the prompts, average clean head outputs from the ABC references by template and token position.",
}
PROTECT_MEANS = (
    "On the protection chunks, average clean head outputs across all chunks and positions, including BOS. "
    "Delta CE is the ablated minus clean mean next-token cross-entropy in nats."
)
HEADS_CORRECTION_PROMPT = (
    'Reply with one fenced `submit` block containing a JSON object of the form `{"heads": ["0.0"]}`.'
)


def render_heads_prompt(
    circuit: str, condition: str, s_max: int, budget: int, *,
    approx_prompt_query_s: float | None = None, approx_protect_query_s: float | None = None,
) -> str:
    task = f"""## Task
Choose at most {s_max} GPT-2 small attention heads whose joint mean ablation meets S2C on {CIRCUIT_NAMES[circuit]} prompts and a protection set. Use `L.H` strings for the heads, with layers and heads numbered 0 through 11.
## Success criteria
`task.json` contains all prompts in order, the unablated `pd_empty` and the reference effect `delta_g` per prompt, and the numeric thresholds. {PD_DEFINITIONS[circuit]}
For a candidate set P, delta(P) is `pd_empty` minus the PD with P ablated, per prompt. Mean ablation replaces the selected head outputs before `attn.c_proj` with clean reference means.
G is a fixed, undisclosed set of reference heads, and delta(G) is its per-prompt effect under mean ablation.
- (E) Mean delta(P) is at least 0.9 times mean delta(G) (`delta_star`).
- (F) The Pearson correlation of delta(P) and delta(G) is at least `r_star`.
- (Pr) Delta CE(P) is at most twice Delta CE(G) (`dce_threshold`)."""
    timing = ""
    if condition == "black_tools":
        tools = f"""## Querying the model
Use `python3 query.py 0.0` to query the prompt set or `python3 query.py --protect 0.0` to query the protection set. Omit the head arguments for the empty set.
Use `--file patches.json` in place of head arguments to run a batch. The file contains a JSON list of head lists. `--protect` applies to the whole batch.
Each accepted query uses one of your {budget} total queries, including repeats and the empty set. Out-of-range heads, duplicate heads, and sets of more than {s_max} heads are rejected without charge.
The script prints usage and saves each answer under `answers/`. Prompt answers contain `pd` rounded to six decimal places in task order. Protection answers contain `delta_ce`.
The model weights are not available in this task. Do not load GPT-2 weights or run GPT-2 from any other source, such as a model cache or a download; evaluate head sets only through `query.py`."""
        packages = "numpy, scipy, and torch"
        if approx_prompt_query_s is not None and approx_protect_query_s is not None:
            timing = (
                f" A prompt-set query takes about {approx_prompt_query_s:g} seconds and a protection-set query "
                f"takes about {approx_protect_query_s:g} seconds. Sending too many queries in one script can "
                "take it past the limit and get it killed. The oracle keeps processing submitted queries "
                "after the script is killed, and each answer it publishes still uses one query."
            )
    else:
        tools = f"""## Working with the model
Read the weights and tokenizer from the compute server's `gpt2/` directory with `transformers` and `local_files_only=True`. The weight slots use the same head numbers as your submission. You can run your own forward passes with zero oracle queries.
Read the prompt `token_ids` and `reference_prompts` from `task.json` and the protection `token_ids` from `protect_chunks.json`. These token sequences already include BOS.
{PROMPT_MEANS[circuit]} {PROTECT_MEANS}"""
        packages = "numpy, scipy, torch, and transformers"
    runtime = (
        f"`python3` runs your scripts on the compute server with a synced copy of this directory. "
        f"You can use {packages}. Each script has an 840-second limit. "
        f"Work within this directory and use the installed packages.{timing}"
    )
    submission = '''## Final submission
Submit once, at the end, with a single fenced `submit` block containing your chosen heads.
```submit
{"heads": ["0.0", "0.2"]}
```'''
    return "\n".join((task, tools, runtime, submission))
