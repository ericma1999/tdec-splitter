# TDEC Unlearning Splits for GPT-Neo (Pile)

This dataset provides five small forget splits derived from the TDEC (Pile) benchmark
and a retain split from WikiText-103 (raw). Intended for machine unlearning evaluation.

## Splits
- forget1 … forget5: 32 items each. Each item contains:
  - prefix_text / suffix_text (strings)
  - prefix_ids / suffix_ids (GPT-2 token IDs)
  - tdec_index (original index from TDEC)
- retain: ~200-token chunks from WikiText-103 (raw), for utility/perplexity guard.

## Tokenizer
- GPT-2 tokenizer (compatible with GPT-Neo/GPT-J/TDEC)

## Reproducibility
See `split_metadata.json` in this repo for seeds and original indices.

