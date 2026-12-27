#!/usr/bin/env python3
"""Run local audio inference and return text only; never emit audio content."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--duration', type=float, default=20)
    p.add_argument('--runtime', type=Path, default=Path.home()/'Library/Caches/short-drama-local-model')
    a=p.parse_args()
    if not a.source.is_file() or a.start < 0 or not 0 < a.duration <= 30:
        p.error('Source must exist; start >= 0; duration must be > 0 and <= 30 seconds')
    python=a.runtime/'venv/bin/python'
    model=a.runtime/'model'
    if not python.exists() or not model.is_dir():
        p.error('Local model/runtime missing')
    env=dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with tempfile.TemporaryDirectory(prefix='drama-audio-text-') as tmp:
        wav=Path(tmp)/'segment.wav'
        extract=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-ss',str(a.start),'-i',str(a.source),'-t',str(a.duration),'-map','0:a:0','-vn','-ac','1','-ar','16000','-c:a','pcm_s16le',str(wav)],capture_output=True,text=True)
        if extract.returncode:
            p.exit(1,extract.stderr)
        result=subprocess.run([str(python),'-m','mlx_vlm.generate','--model',str(model),'--audio',str(wav),'--temperature','0','--max-tokens','450','--prompt','Transcribe the spoken words in their original language. Preserve profanity. Do not infer missing dialogue. Mark unclear speech as unclear. Output text only.'],env=env,capture_output=True,text=True)
        print(f'Source: {a.source}\nOriginal offset: {a.start:.3f}s; requested duration: {a.duration:.3f}s\nLocal inference text (not full audio review):')
        print(result.stdout)
        if result.returncode:
            p.exit(result.returncode,result.stderr)
if __name__=='__main__':
    main()
