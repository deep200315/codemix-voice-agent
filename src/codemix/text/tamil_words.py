"""Frequent Tanglish words whose Tamil spelling the rules in `tamil.py` cannot guess.

Casual romanization drops what Tamil script keeps: ல/ள/ழ and ன/ண/ந ("naalaikku" is
நாளைக்கு, "pannunga" பண்ணுங்க), short vs long e/o ("theriyum" is தெரியும், "venum"
வேணும்) and a word-final long ā ("kandippa" is கண்டிப்பா). Colloquial spoken forms are kept
as spoken (ரெண்டு, இல்ல, வேணும்), since the voice should say what the agent wrote.
Each key is how `tamil.romanize_tamil` writes the value, or a common variant of it, so a Tamil
transcript survives the trip to romanized text for the model and back to script for the voice
(tests/text/test_tamil.py checks both). Spellings by rule of thumb, not yet reviewed by a
native speaker.
"""

TANGLISH_SPELLINGS: dict[str, str] = {
    # pronouns, people
    "naan": "நான்", "naane": "நானே", "naanga": "நாங்க", "nee": "நீ", "neenga": "நீங்க",
    "neengale": "நீங்களே", "unga": "உங்க", "ungalukku": "உங்களுக்கு", "ungaloda": "உங்களோட",
    "ungakitta": "உங்ககிட்ட", "enakku": "எனக்கு", "ennoda": "என்னோட", "en": "என்",
    "enkitta": "என்கிட்ட", "avanga": "அவங்க", "ivanga": "இவங்க", "avar": "அவர்",
    "yaaru": "யாரு", "yaar": "யார்", "amma": "அம்மா", "appa": "அப்பா",
    # yes / no / ok
    "illa": "இல்ல", "illai": "இல்லை", "illanga": "இல்லங்க", "aama": "ஆமா",
    "aamanga": "ஆமாங்க", "sari": "சரி", "seri": "சரி", "saringa": "சரிங்க", "sariya": "சரியா",
    "vendam": "வேண்டாம்", "vendaam": "வேண்டாம்", "venum": "வேணும்", "venam": "வேணாம்",
    "kandippa": "கண்டிப்பா", "nandri": "நன்றி", "vanakkam": "வணக்கம்",
    "mannikkavum": "மன்னிக்கவும்", "mannichidunga": "மன்னிச்சிடுங்க",
    # question words, time
    "enna": "என்ன", "enga": "எங்க", "eppo": "எப்போ", "eppadi": "எப்படி", "yen": "ஏன்",
    "evlo": "எவ்ளோ", "evvalavu": "எவ்வளவு", "edhu": "எது", "ethu": "எது", "ippo": "இப்போ",
    "ippave": "இப்பவே", "appo": "அப்போ", "naalaikku": "நாளைக்கு", "naalai": "நாளை",
    "inniki": "இன்னிக்கு", "innikku": "இன்னிக்கு", "innaikku": "இன்னைக்கு", "indru": "இன்று",
    "nethu": "நேத்து", "netthu": "நேத்து", "seekiram": "சீக்கிரம்", "neram": "நேரம்",
    "naal": "நாள்", "vaaram": "வாரம்", "maasam": "மாசம்", "maadham": "மாதம்",
    "kaalaila": "காலைல", "madhiyam": "மதியம்", "saayangalam": "சாயங்காலம்",
    "thedhi": "தேதி", "thethi": "தேதி", "adutha": "அடுத்த", "munnadi": "முன்னாடி",
    "appuram": "அப்புறம்", "apram": "அப்புறம்", "thirumba": "திரும்ப",
    "marupadiyum": "மறுபடியும்", "innum": "இன்னும்",
    # particles, small words
    "adhu": "அது", "athu": "அது", "idhu": "இது", "ithu": "இது", "thaan": "தான்",
    "dhaan": "தான்", "mattum": "மட்டும்", "kooda": "கூட", "kitta": "கிட்ட", "mela": "மேல",
    "oru": "ஒரு", "ella": "எல்லா", "ellam": "எல்லாம்", "ellaam": "எல்லாம்", "inga": "இங்க",
    "anga": "அங்க", "pathi": "பத்தி", "patthi": "பத்தி", "romba": "ரொம்ப", "konjam": "கொஞ்சம்",
    "nalla": "நல்ல", "kammi": "கம்மி", "adhigam": "அதிகம்", "la": "ல", "ku": "கு",
    "kku": "க்கு", "nu": "னு", "nga": "ங்க",
    # money, the loan, the order
    "panam": "பணம்", "kaasu": "காசு", "sambalam": "சம்பளம்", "vatti": "வட்டி",
    "kadan": "கடன்", "rubai": "ரூபாய்", "rupaai": "ரூபாய்", "veedu": "வீடு",
    "veetla": "வீட்ல", "veetuku": "வீட்டுக்கு", "veettukku": "வீட்டுக்கு", "vela": "வேலை",
    "velai": "வேலை", "pirachanai": "பிரச்சனை", "prachanai": "பிரச்சனை", "kashtam": "கஷ்டம்",
    "kastam": "கஷ்டம்", "udhavi": "உதவி", "thappu": "தப்பு", "udambu": "உடம்பு",
    "aaspatthiri": "ஆஸ்பத்திரி", "hospitalla": "ஹாஸ்பிட்டல்ல",
    # verbs
    "sollunga": "சொல்லுங்க", "sollu": "சொல்லு", "solren": "சொல்றேன்", "sonnen": "சொன்னேன்",
    "sonnanga": "சொன்னாங்க", "sollalam": "சொல்லலாம்", "pannunga": "பண்ணுங்க",
    "pannu": "பண்ணு", "panni": "பண்ணி", "pannalam": "பண்ணலாம்", "panniten": "பண்ணிட்டேன்",
    "pannitten": "பண்ணிட்டேன்", "pannidunga": "பண்ணிடுங்க", "pannuven": "பண்ணுவேன்",
    "pannanum": "பண்ணணும்", "panren": "பண்றேன்", "theriyum": "தெரியும்",
    "theriyala": "தெரியல", "theriyadhu": "தெரியாது", "theriyuma": "தெரியுமா",
    "therinjudhu": "தெரிஞ்சுது", "puriyudhu": "புரியுது", "puriyala": "புரியல",
    "kattanum": "கட்டணும்", "katta": "கட்ட", "kattunga": "கட்டுங்க", "kattinen": "கட்டினேன்",
    "kattiten": "கட்டிட்டேன்", "kattitten": "கட்டிட்டேன்", "kattiduven": "கட்டிடுவேன்",
    "kattuven": "கட்டுவேன்", "kattalam": "கட்டலாம்", "mudiyala": "முடியல",
    "mudiyum": "முடியும்", "mudiyuma": "முடியுமா", "mudiyadhu": "முடியாது", "varum": "வரும்",
    "varala": "வரல", "varuma": "வருமா", "vandhu": "வந்து", "vanthu": "வந்து",
    "vandhuchu": "வந்துச்சு", "vaanga": "வாங்க", "vanga": "வாங்க", "vaa": "வா",
    "varen": "வரேன்", "varuven": "வருவேன்", "ponga": "போங்க", "poren": "போறேன்",
    "pogum": "போகும்", "poganum": "போகணும்", "pochu": "போச்சு", "irukku": "இருக்கு",
    "iruku": "இருக்கு", "irukken": "இருக்கேன்", "irukkanga": "இருக்காங்க",
    "irukkum": "இருக்கும்", "aagum": "ஆகும்", "aachu": "ஆச்சு", "aayiduchu": "ஆயிடுச்சு",
    "nadakkum": "நடக்கும்", "kidaikkum": "கிடைக்கும்", "kedaikkum": "கிடைக்கும்",
    "paathukonga": "பாத்துக்கோங்க", "paarunga": "பாருங்க",
    "paathu": "பாத்து", "paatthu": "பாத்து", "kelunga": "கேளுங்க", "ketten": "கேட்டேன்",
    "kekkuren": "கேக்குறேன்", "kekkala": "கேக்கல", "pesunga": "பேசுங்க", "pesuren": "பேசுறேன்",
    "pesalam": "பேசலாம்", "anuppunga": "அனுப்புங்க", "anuppuren": "அனுப்புறேன்",
    "kudunga": "குடுங்க", "kodunga": "கொடுங்க", "kodukka": "கொடுக்க",
    "kudukkanum": "குடுக்கணும்", "edunga": "எடுங்க", "edukkanum": "எடுக்கணும்",
    "seyyunga": "செய்யுங்க", "senju": "செஞ்சு", "senjitten": "செஞ்சிட்டேன்",
    "vechu": "வெச்சு", "vachu": "வச்சு", "kaathirunga": "காத்திருங்க",
    "maathunga": "மாத்துங்க", "maathanum": "மாத்தணும்",
    # numbers as callers say them
    "onnu": "ஒண்ணு", "rendu": "ரெண்டு", "moonu": "மூணு", "naalu": "நாலு", "anju": "அஞ்சு",
    "pathu": "பத்து", "patthu": "பத்து",
    # the same words as `romanize_tamil` spells them (long vowels kept), so they round-trip
    "ungagitta": "உங்ககிட்ட", "engitta": "என்கிட்ட", "aamaanga": "ஆமாங்க", "venaam": "வேணாம்",
    "seekkiram": "சீக்கிரம்", "saayangaalam": "சாயங்காலம்", "aduttha": "அடுத்த",
    "munnaadi": "முன்னாடி", "marubadiyum": "மறுபடியும்", "roobaay": "ரூபாய்",
    "haaspittalla": "ஹாஸ்பிட்டல்ல", "sonnaanga": "சொன்னாங்க", "sollalaam": "சொல்லலாம்",
    "pannalaam": "பண்ணலாம்", "theriyaadhu": "தெரியாது", "kattalaam": "கட்டலாம்",
    "mudiyaadhu": "முடியாது", "irukkaanga": "இருக்காங்க", "kidaikkala": "கிடைக்கல",
    "paatthukkonga": "பாத்துக்கோங்க", "pesalaam": "பேசலாம்", "kaatthirunga": "காத்திருங்க",
    "maatthunga": "மாத்துங்க", "maatthanum": "மாத்தணும்",
    "aamaa": "ஆமா", "kandippaa": "கண்டிப்பா", "ammaa": "அம்மா", "appaa": "அப்பா",
    "sariyaa": "சரியா", "mudiyumaa": "முடியுமா", "theriyumaa": "தெரியுமா", "varumaa": "வருமா",
    "ellaa": "எல்லா", "mani": "மணி", "manikku": "மணிக்கு", "erkanave": "ஏற்கனவே",
}  # fmt: skip
