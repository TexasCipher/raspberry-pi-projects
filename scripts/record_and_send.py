#!/usr/bin/env python3
"""
Record audio from the default microphone (short clip) and POST to /api/transcribe,
then send the transcription to /api/chat. Requires `sounddevice` and `soundfile`.
"""
import sys
import argparse
import os
import tempfile
import sounddevice as sd
import soundfile as sf
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--duration", type=float, default=5.0)
parser.add_argument("--url", default="http://localhost:5000")
args = parser.parse_args()

def record_to_wav(duration, filename, samplerate=16000):
    print(f"Recording {duration}s...")
    data = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
    sd.wait()
    sf.write(filename, data, samplerate)


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = os.path.join(tmpdir, 'recording.wav')
        record_to_wav(args.duration, fname)
        print("Uploading to server for transcription...")
        headers = {'X-BrainAI-Request': '1'}
        with open(fname, 'rb') as audio:
            r = requests.post(args.url + '/api/transcribe', files={'file': audio},
                              headers=headers, timeout=60)
        if r.status_code != 200:
            print('Transcription failed:', r.text)
            sys.exit(1)
        text = r.json().get('text', '')
        print('Transcribed:', text)
        r2 = requests.post(args.url + '/api/chat', json={'message': text, 'provider': 'ollama'},
                           headers=headers, timeout=310)
        if r2.status_code != 200:
            print('Chat failed:', r2.text)
            sys.exit(1)
        print('AI reply:', r2.json())

if __name__ == '__main__':
    main()
