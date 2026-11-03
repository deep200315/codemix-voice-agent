"""Small lexicons of high-frequency romanized Hindi, Telugu and Tamil words.

Script detection alone can't tell "kal payment karunga" from English: both are Latin script.
These lists cover function words and common verbs, enough to estimate a language-mix ratio.
Words that are also common English ("to", "the", "me", "hi", "is") are left out on purpose.
"""

from codemix.domain.enums import Lang
from codemix.text.tamil_words import TANGLISH_SPELLINGS

_HINDI = """
aa aaj aap aapka aapke aapki aapko aayi aayega aayegi aaya abhi accha acha agar agla agle
agli aur baad baar bahut bata batana batao bataiye baat baki bas bhai bhi bilkul bol bola
bolo bol rahi rahe raha chahiye chahta chahti chalo chinta dekh dekhiye dena denge deni
dete deti dijiye din diya diye dobara dunga doonga dungi ek fir ghar gaya gayi hafte
hafta haan hai hain ham hamara hamare hamari hoga hogi hona hoon hota hoti hua hui hum
humein jaldi jab jayega jayegi jaise jo jaroor zaroor ji jitna kab kabhi kaha kahan kaise
kal kam kar kara karna karne karo karta karte karti karunga karungi karenge karega karegi
kardo kar diya kariye kijiye kitna kitne kuch kya kyun kyunki lagta le lekar lena lenge
lete leti lijiye maaf madad magar mahina mahine mai main maine mera mere meri mujhe
muje na nahi nahin naukri paas paisa paise paayenge pakka par pata pehle phir pichle poora
pura raha rahe rahi sakta sakte sakti sab sabhi sahi samajh samjha samjhe saath se shukriya
subah tab tak theek thik thoda thodi tha thi toh tum tumhara unka unke usko uska vaise
wala wale wali warna woh yaha yahan yeh ye zara dhanyavaad dhanyawad namaste bahot koi
mushkil pareshani pareshan chukka chuka kiya kiye ho gaya rakh rakhiye bhej bhejo bhejna
denge kaun kisi milega milegi mil lagega lagegi lagenge liye ke ki ka ko mein wapas bhar
bhara bharunga bharungi bharna jama hisaab dikkat takleef intezaar ruko ruk zyada jyada
"""

_TELUGU = """
andi anni annaru avunu ayindi ayyindi baagundi bagundi cheppandi cheppanu cheptanu chesanu
chestanu chestaru cheyandi cheyali chala chaala ela emi enduku enti eppudu ekkada garu
ichanu ippudu istanu isthanu ivvandi ivvali kaadu kadu kani kattali kattanu kattesanu ledu
leru maa meeku meeru mee memu mana manchidi naaku naa nenu nijamga oka okka pampandi
parledu raaledu rademo repu sare sari telusu tappakunda undi unnanu unnaru vachindi
vachestundi vaaram vadu vastundi vellandi inka inkaa koncham kontha emaina dabbulu jeetham
avvaledu avtundi kudaradu ante ga gaaru aithe ayithe cheyyandi cheyyali cheyyochu chestam
chestamu cheyyanu cheppu chepthanu cheptunnanu cheppandi kavali kavalante vastanu vasthanu
vellanu vellali evaru emiti emaindi endukante ikkada akkada appudu tarvata taruvata mundu
ventane konni konchem nijanga kuda kooda adi idi avi ivi anduke ani ledandi ledhu undhi
unnadi unnayi untundi untadi raledu ravali vachanu vacharu kattandi kadutanu kattochu
paisalu nela nelalo varam rojulu roju ninna eroju ee lo tho nunchi varaku daaka kosam valla
gurinchi bhayam pani chesi chusi chustanu chudandi matladandi matladutanu
"""

# Tanglish as callers type it. The words `tamil_words` spells by hand are added below, so every
# word the voice has a checked spelling for also counts as Tamil here.
_TAMIL = """
naan naane naanga nee neenga neengale unga ungalukku ungaloda ungakitta enakku ennoda en
enkitta avanga ivanga avar yaaru yaar illa illai illanga aama aamanga sari seri saringa
sariya vendam venum venam kandippa nandri vanakkam mannikkavum enna enga eppo eppadi yen
evlo evvalavu edhu ethu ippo ippave appo naalaikku naalai inniki innikku innaikku nethu
seekiram neram naal vaaram maasam thedhi thethi adutha munnadi appuram apram thirumba
marupadiyum innum adhu athu idhu ithu thaan dhaan mattum kooda kitta oru ella ellam inga
anga pathi romba konjam nalla kammi panam kaasu sambalam vatti kadan veedu veetla veetuku
vela velai pirachanai prachanai kashtam udhavi thappu sollunga sollu solren sonnen
sonnanga sollalam pannunga pannu panni pannalam panniten pannitten pannidunga pannuven
pannanum panren theriyum theriyala theriyadhu theriyuma puriyudhu puriyala kattanum katta
kattunga kattinen kattiten kattitten kattiduven kattuven kattalam mudiyala mudiyum mudiyuma
mudiyadhu varum varala varuma vandhu vanthu vandhuchu vaanga vanga varen varuven ponga
poren pogum poganum pochu irukku iruku irukken irukkanga irukkum aagum aachu aayiduchu
nadakkum kidaikkum kidaikala paathukonga paarunga paathu kelunga ketten kekkuren pesunga
pesuren pesalam anuppunga anuppuren anuppiten kudunga kodunga edunga seyyunga senju vachu
kaathirunga maathunga onnu rendu moonu naalu paathukaren maasa
innum thedhila nalaikku nalaiku inniku illaye illainga theriyalai sonna pannuren varuvaanga
kaasu poduven podunga anuppi kattiruken kattirukken unmaiya nijama mani vari aam nga
"""

_LEXICONS: dict[Lang, frozenset[str]] = {
    Lang.HI_EN: frozenset(_HINDI.split()),
    Lang.TE_EN: frozenset(_TELUGU.split()),
    Lang.TA_EN: frozenset(_TAMIL.split()) | frozenset(k for k in TANGLISH_SPELLINGS if len(k) > 2),
}


def is_romanized_indic(token: str, lang: Lang) -> bool:
    """True if `token` (any case) is a known romanized word of the Indic side of `lang`.

    All-caps acronyms are never one: "EMI" is not the Telugu "emi" (ఏమి, "what").
    """
    if len(token) > 1 and token.isupper():
        return False
    return token.lower() in _LEXICONS[lang]
