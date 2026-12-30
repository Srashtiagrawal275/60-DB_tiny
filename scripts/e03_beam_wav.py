"""Isolated CPU streaming WAV replay. No microphone, network, writes, or production changes."""
from replay_hain import torch,load,np
from e03_stream_beam import BeamStream
import argparse,soundfile as sf,soxr,time,sys

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('wav')
    parser.add_argument('--partial',action='store_true',help='Print full revisable hypotheses')
    args=parser.parse_args()
    torch.set_num_threads(1)
    m,tok=load()
    stream=BeamStream(m)
    last=[]
    with sf.SoundFile(args.wav) as f:
        sr=f.samplerate
        if sr<8000 or sr>192000 or f.frames<sr*.105:raise ValueError('Unsupported rate or too short')
        resampler=soxr.ResampleStream(sr,16000,1,quality='HQ') if sr!=16000 else None
        t=time.perf_counter()
        for block in f.blocks(blocksize=round(sr/50),dtype='float32',always_2d=True):
            pcm=block.mean(1)
            if not np.isfinite(pcm).all():raise ValueError('Nonfinite audio')
            if resampler:pcm=resampler.resample_chunk(pcm)
            ids=stream.push(torch.from_numpy(pcm))
            if args.partial and last!=ids:print(tok.decode(ids),flush=True)
            last=ids
        tail=resampler.resample_chunk(np.empty(0,np.float32),last=True) if resampler else np.empty(0,np.float32)
        final=stream.push(torch.from_numpy(tail),True)
        print(tok.decode(final),flush=True)
        print('RTF',round((time.perf_counter()-t)/(f.frames/sr),3),file=sys.stderr)
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf8')
    main()
