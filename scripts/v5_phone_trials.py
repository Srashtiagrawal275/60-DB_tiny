"""Generate a reproducible, unrecorded phone pilot. Never overwrite a populated sheet."""
from pathlib import Path
import csv,random,hashlib,json
folder=Path(__file__).resolve().parents[1]/'reports/v5_phone_checks'
folder.mkdir(exist_ok=True)
prompts={
'en':['the blue bus is waiting outside the station','please send the revised meeting notes before lunch','there are two small keys next to the bottle','the train leaves at seven thirty tomorrow morning','my brother works near the airport in pune','can you hear the person speaking behind me','the green light turns off when the battery is low','we need to change the delivery address today','tell me what you can see from your window','explain how you usually get to the market'],
'hi':['सामने नीले रंग की एक बस खड़ी है','सामने नीले रंग की दो बसें खड़ी हैं','मेज़ पर एक किताब रखी है','मेज़ पर तीन किताबें रखी हैं','आज शाम को बारिश होने वाली है','बच्चे खेल के मैदान में दौड़ रहे हैं','मेरे घर के पास एक पुराना स्कूल है','हम कल सुबह सात बजे निकल रहे हैं','अपने कमरे के बारे में दो बातें बताइए','आप बाज़ार कैसे जाते हैं बताइए'],
'hi-en':['मेरी meeting आज शाम को है','मेरी दोनों meetings आज शाम को हैं','यह blue bag मेरा है','ये दोनों blue bags मेरे हैं','कल की train का time check करना','delivery का address अभी update करना है','इस phone की battery बहुत जल्दी खत्म होती है','मेरे सारे documents उस folder में हैं','अपने favourite app के बारे में बताइए','बताइए कि आप weekend कैसे plan करते हैं']}
columns='trial,speaker_code,device_class,language,condition,rate,mode,prompt_id,task,prompt,consent,build,microphone,actual_processing,seconds,verified_reference,hypothesis,first_ms,final_ms,gaps,notes'.split(',')
items=[]
for lang,lines in prompts.items():
    for i,text in enumerate(lines):
        for rate in ('normal','natural_fast'):
            for room in ('quiet','fan_or_ac','competing_speech'):
                for mode in ('raw','noise','default'):
                    items.append(dict(language=lang,condition=room,rate=rate,mode=mode,
                        prompt_id=f'{lang}-{i+1:02}',task='read' if i<8 else 'answer_in_own_words',prompt=text))
for room in ('quiet','fan_or_ac','competing_speech'):
    for mode in ('raw','noise','default'):
        items.append(dict(condition=room,mode=mode,task='no_foreground_speech_30s'))
random.Random(659).shuffle(items)
dest=folder/'blank_trials.csv'
if dest.exists():raise FileExistsError('Keep the original template. Use a copy per speaker and device.')
with dest.open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=columns)
    w.writeheader()
    for i,r in enumerate(items,1):w.writerow(dict(trial=i,**r))
print(len(items),hashlib.sha256(dest.read_bytes()).hexdigest())
