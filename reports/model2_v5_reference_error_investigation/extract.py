from analysis import *
dev=np.load(a/'dev_audio.npz')
for i,r in enumerate(read(out/'sample.csv')):
    x=dev[r['id']].astype('float32')/32768 if r['source']=='Vaani' else sf.read(r['path'],dtype='float32')[0]
    (out/f'sample_{i}.wav').open('xb').write(base64.b64decode(audio(x)))
