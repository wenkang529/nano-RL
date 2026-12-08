"""Chapter 1: messages -> input_ids -> text, with Qwen3's chat template.

Two rules this module enforces:

* generation uses **left padding**, because the last column must always be a
  real token;
* prompt and generation share one tokenizer and one chat template, so the ids
  we record are exactly the ids the model saw.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

Message = Dict[str, str]
Messages = Sequence[Message]


def load_tokenizer(name_or_path: str, padding_side: str = "left") -> PreTrainedTokenizerBase:
    """Load the tokenizer and make padding safe for batched generation."""
    # A local directory must never touch the Hub, even if the network is dead.
    local_only = Path(name_or_path).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(
        name_or_path,
        trust_remote_code=False,
        local_files_only=local_only,
    )
    if tokenizer.pad_token_id is None:
        # Qwen has no dedicated pad token; reusing EOS is the standard trick.
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def _template_kwargs(enable_thinking: bool | None) -> Dict[str, Any]:
    # Qwen3 templates accept `enable_thinking`; older templates ignore nothing
    # gracefully, so only pass it when the flag is explicitly requested.
    if enable_thinking is None:
        return {}
    return {"enable_thinking": enable_thinking}


def encode_chat(
    messages: Messages,
    tokenizer: PreTrainedTokenizerBase,
    add_generation_prompt: bool = True,
    max_length: int | None = None,
    enable_thinking: bool | None = None,
    return_tensors: str | None = "pt",
) -> Union[Dict[str, Any], List[int]]:
    """Apply the chat template and tokenize a single conversation.

    Returns a dict with `input_ids` (and `attention_mask` when tensors are
    requested) plus the rendered `text`, so it can be printed straight from a
    notebook.
    """
    text = tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **_template_kwargs(enable_thinking),
    )
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=max_length is not None,
        max_length=max_length,
        return_tensors=return_tensors,
        return_attention_mask=return_tensors is not None,
    )
    result: Dict[str, Any] = dict(encoded)
    result["text"] = text
    if return_tensors is None:
        result["input_ids"] = encoded["input_ids"][0]
    return result


def encode_batch(
    batch_messages: List[Messages],
    tokenizer: PreTrainedTokenizerBase,
    add_generation_prompt: bool = True,
    max_length: int | None = None,
    enable_thinking: bool | None = None,
) -> Dict[str, Any]:
    """Tokenize many conversations into one left-padded batch."""
    texts = [
        tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **_template_kwargs(enable_thinking),
        )
        for messages in batch_messages
    ]
    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        padding=True,
        truncation=max_length is not None,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = dict(encoded)
    encoded["text"] = texts
    return encoded


def _demo() -> None:
    """`python -m agentic_rl.model.tokenizer --config configs/debug.yaml`"""
    import argparse

    from agentic_rl.config import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/debug.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    tokenizer = load_tokenizer(cfg.model.name_or_path)
    messages = [
        {"role": "system", "content": "You are a concise math assistant."},
        {"role": "user", "content": "What is 17 * 24? Answer with the number only."},
    ]
    encoded = encode_chat(
        messages,
        tokenizer,
        max_length=cfg.rollout.max_prompt_length,
        enable_thinking=cfg.rollout.enable_thinking,
    )
    input_ids = encoded["input_ids"][0].tolist()

    print("rendered prompt:")
    print(encoded["text"])
    print(f"num tokens: {len(input_ids)}")
    print(f"input_ids: {input_ids}")
    print(f"decoded back:\n{tokenizer.decode(input_ids, skip_special_tokens=False)}")

    print("\nrole / special token positions:")
    for pos, token_id in enumerate(input_ids):
        token = tokenizer.convert_ids_to_tokens(token_id)
        if token.startswith("<|") or token in {"<|im_start|>", "<|im_end|>"}:
            print(f"  pos {pos:>3}: id={token_id:>6}  {token}")


if __name__ == "__main__":
    _demo()
