# Loanword lexicon

`loanwords.tsv`: every English word, acronym and proper noun in the agent's data (synthetic
dialogues, knowledge base, TTS lines, prompts), with the spelling an Indian-English speaker uses
in Telugu script (`te`), Devanagari (`hi`) and Tamil script (`ta`); `kind` is word / acronym /
name. Built 2026-10-30
from the corpus (2,153 rows) and checked by script: only the right script plus ZWNJ and spaces in a
cell, one row per word, acronyms letter by letter unless said as a word (PAN, PIN, NACH, SIM).
The spellings are machine-written against written conventions and have not yet been reviewed by
native speakers; the uncertain ones are function words and fillers ("a", "the", "for", "um").
Used by `codemix.text.loanwords` for the Indic TTS voices.

The `ta` column (2026-11-03) was generated from `te` by a script-to-script conversion that
applies Tamil loanword conventions: voicing collapses (డ/ట -> ட, బ/ప -> ப), ఫ -> ஃப, the
anusvara becomes the nasal of the next consonant (அண்ட், நம்பர்), English /æ/ is ே (பேங்க்,
கேஷ்), pl/cl/fl take ள (ப்ளீஸ், க்ளோஸ்), "-ing" ends in ங் (காலிங்), ௌ is written வு
(அமவுண்ட்), English z/s written జ in Telugu becomes ஸ (இஸ், பிஸி), a final English -y is
short ி (சாரி, கம்பெனி), and Tamil names take a long final ா (பிரியா). Months, acronyms
(short ி letter names: ஓடிபி, யூபிஐ, ஏடிஎம்), a few frequent words (அக்கவுண்ட், ரிட்டர்ன்,
ஹாஸ்பிட்டல்) and 48 words added with all three columns (delivery words, "voice") were set by hand. A Tamil
speaker's review is still owed, most of all for function words and rarer words.
