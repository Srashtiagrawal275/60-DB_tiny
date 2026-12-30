from pathlib import Path
import json,base64,zipfile
p=Path(__file__).resolve().parent
out=p.parent/'Testing-Audio'
d=json.loads((p/'examples.json').read_text(encoding='utf8'))
assert len(d)==9
with zipfile.ZipFile(out/'Model-2-Test-Samples.zip') as z:
    assert len(z.namelist())==10 and z.testzip() is None
    for r in d:assert z.read(r['file'])==base64.b64decode(r['wav'])
s=(p/'gallery.template.html').read_text(encoding='utf-8-sig').replace('__DATA__',json.dumps(d,ensure_ascii=False).replace('<',r'\u003c'))
(out/'Listen.html').write_text(s,encoding='utf8')
src=(p/'test_browser.js').read_text(encoding='utf-8-sig')
test=src[:src.index('const config=')]+'(async()=>{\nconst url=require("url").pathToFileURL(path.join(__dirname,"../Testing-Audio/Listen.html")).href;\n'+src[src.index('const proc='):src.index(' const test=')]
test+="""
 for(let i=0;i<9;i++){
 const ok=await evaljs("(async()=>{let a=$('player');await a.play();a.pause();$('reveal').click();const valid=!$('answer').hidden&&$('hyp').textContent===rows[selected].output&&Math.abs(a.duration-rows[selected].seconds)<.01&&$('save').download===rows[selected].file;$('next').click();return valid})()");
 if(!ok)throw Error('clip '+i);
 }
 console.log('9 clips played, transcript and WAV links checked')
"""
test+=src[src.index(' }catch(e){console.error(e);'):].replace('server.close();','').replace('1500)}\n});','1500)}\n})();')
(p/'test_samples.js').write_text(test,encoding='utf8')


