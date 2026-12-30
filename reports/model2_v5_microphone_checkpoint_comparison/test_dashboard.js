const fs=require('fs'),path=require('path'),os=require('os'),cp=require('child_process'),{pathToFileURL}=require('url');
let dir=fs.mkdtempSync(path.join(os.tmpdir(),'v5-check-')),f=path.join(dir,'test.html');
const test=`
(async()=>{
 function ok(v,k){if(!v)throw Error(k)}
 try{
 ok(document.querySelectorAll('#items tr').length===14,'table');
 ok($('cards').textContent.includes('64.18%')&&$('cards').textContent.includes('89.55%'),'rates');
 $('language').value='hi';render();ok(clips.length===2,'Hindi');
 $('duration').value='8-15';render();ok($('results').hidden,'empty');
 $('reset').click();$('cer').click();ok($('bars').textContent.includes('28.50%'),'cer');
 $('sort').value='gap';table();ok(clips[0].gap>=50,'gap');
 $('next').click();$('prev').click();ok(current===1,'next');
 let blob;URL.createObjectURL=b=>{blob=b;return 'blob:fake'};HTMLAnchorElement.prototype.click=()=>{};$('download').click();ok((await blob.text()).split('\\n').length===43,'csv');
 for(let r of clips){show(r.clip);let player=$('player');await new Promise((res,rej)=>{player.onloadedmetadata=res;player.onerror=()=>rej(Error('audio '+r.clip))});ok(Math.abs(player.duration-r.seconds)<0.01,'length')}
 ok(document.documentElement.scrollWidth<=innerWidth,'width');
 document.body.innerHTML='PASSED '+innerWidth
 }catch(e){document.body.innerHTML='FAILED '+e.message}
})();
`;
fs.writeFileSync(f,fs.readFileSync(path.join(__dirname,'dashboard.html'),'utf8').replace('</script>',test+'</script>'));
for(let w of [1360,390]){
let r=cp.spawnSync('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--user-data-dir='+path.join(dir,'profile'),'--window-size='+w+',900','--virtual-time-budget=20000','--dump-dom',pathToFileURL(f).href],{encoding:'utf8',windowsHide:true,timeout:32000,maxBuffer:20000000});
console.log(r.status,r.stdout?.match(/<body>(PASSED|FAILED)[^<]+/)?.[0]||r.stderr?.slice(0,300),r.error?.message)}
fs.unlinkSync(f)
