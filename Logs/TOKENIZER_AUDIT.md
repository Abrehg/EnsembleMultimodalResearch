# Tokenizer audit (train_long.csv, val_long.csv)

Tokenizer: `models/Encoders/multimodal_bpe.model`; text layer: text_escape v1, digit mode off. Figures are unknown tokens as a share of tokens; 'rows' columns are the share of rows holding at least one.

| source | rows | input unk %: before -> after | rows with unk (input) | target unk %: before -> after | rows with unk (target) | token growth input / target | round-trip failures |
|---|---|---|---|---|---|---|---|
| asqa | 4353 | 0.00 -> 0.00 | 0.0% -> 0.0% | 0.07 -> 0.00 | 4.1% -> 0.1% | 1.000 / 0.999 | 0 |
| deepmind_math | 24994 | 8.43 -> 0.00 | 35.2% -> 0.0% | 6.84 -> 0.00 | 11.3% -> 0.0% | 1.106 / 1.098 | 0 |
| logi_glue | 120899 | 0.08 -> 0.00 | 15.0% -> 0.0% | 1.35 -> 0.00 | 3.7% -> 0.0% | 1.001 / 1.013 | 0 |
| minerva_math | 272 | 14.19 -> 0.00 | 93.8% -> 0.0% | 23.49 -> 0.00 | 27.6% -> 0.0% | 1.181 / 1.348 | 0 |
| nq_open | 87925 | 0.01 -> 0.00 | 0.1% -> 0.0% | 0.23 -> 0.02 | 0.6% -> 0.0% | 1.000 / 0.997 | 0 |
| trivia_qa | 138384 | 0.31 -> 0.00 | 4.6% -> 0.0% | 0.03 -> 0.00 | 0.1% -> 0.0% | 0.998 / 1.000 | 0 |

## Characters behind the unknown tokens (rows containing them)
- **asqa** before: `#` 27, `è` 16, `ā` 9, `“` 9, `”` 9, `ñ` 8, `É` 8, `′` 7, `ç` 7, `ã` 6, `ʻ` 6, `å` 6
  - after the layer: `ί` 2, `♀` 1, `♂` 1, `*` 1, `ν` 1, `έ` 1, `ς` 1, `Λ` 1, `Α` 1, `κ` 1, `υ` 1, `ο` 1
- **deepmind_math** before: `*` 11444, `>` 96, `<` 82
  - after the layer: none
- **logi_glue** before: `_` 22541, `”` 40, `“` 37, ``` 34, `·` 22, `~` 12, `>` 10, `‘` 8, `×` 8, `㠃` 7, `*` 3, `桫` 2
  - after the layer: `㠃` 7, `桫` 2, `椤` 2, `蒹` 2, `葭` 2, `殃` 2, `ڠ` 1, `橮` 1, `墠` 1, `ᝡ` 1, `꠸` 1, `偻` 1
- **minerva_math** before: `\` 314, `}` 301, `{` 301, `^` 205, `_` 113, `~` 64, `>` 8, `*` 5, ``` 4, `<` 4, `|` 1
  - after the layer: none
- **nq_open** before: `ñ` 49, `_` 38, `ā` 32, `è` 31, `#` 27, `×` 23, `ʻ` 20, `É` 19, `ë` 17, `ø` 16, `ú` 14, `â` 14
  - after the layer: `ς` 6, `♭` 5, `ο` 4, `ˈ` 3, `ν` 3, `ɡ` 3, `ə` 3, `د` 2, `ن` 2, `ה` 2, `י` 2, `ʿ` 2
- **trivia_qa** before: `‘` 4884, `”` 825, `“` 796, ``` 227, `_` 122, `#` 72, `` 47, `*` 42, `è` 33, `ë` 30, `ñ` 19, `É` 18
  - after the layer: `` 12, `` 12, `¤` 2, `ก` 2, `ร` 2, `_` 2, `´` 2, `ॐ` 1, `` 1

## Pieces per number of 3 or more digits (targets)
- **asqa**: 1 pieces: 10150, 2 pieces: 997, 3 pieces: 17, 4 pieces: 3, 6 pieces: 1
- **deepmind_math**: 1 pieces: 2448, 2 pieces: 4329, 3 pieces: 3448, 4 pieces: 1836, 5 pieces: 625, 6 pieces: 175, 7 pieces: 53, 8 pieces: 7, 9 pieces: 1
- **logi_glue**: 1 pieces: 286, 2 pieces: 10, 3 pieces: 3
- **minerva_math**: 1 pieces: 22, 2 pieces: 27, 3 pieces: 4
- **nq_open**: 1 pieces: 18826, 2 pieces: 1657, 3 pieces: 35, 4 pieces: 8, 5 pieces: 1
- **trivia_qa**: 1 pieces: 2645, 2 pieces: 382, 3 pieces: 2
