# Loanword lexicon

`loanwords.tsv`: every English word, acronym and proper noun in the agent's data (synthetic
dialogues, knowledge base, TTS lines, prompts), with the spelling an Indian-English speaker uses
in Telugu script (`te`) and Devanagari (`hi`); `kind` is word / acronym / name. Built 2026-10-30
from the corpus (2,153 rows) and checked by script: only the right script plus ZWNJ and spaces in a
cell, one row per word, acronyms letter by letter unless said as a word (PAN, PIN, NACH, SIM).
The spellings are machine-written against written conventions and have not yet been reviewed by
native speakers; the uncertain ones are function words and fillers ("a", "the", "for", "um").
Used by `codemix.text.loanwords` for the Indic TTS voices.
