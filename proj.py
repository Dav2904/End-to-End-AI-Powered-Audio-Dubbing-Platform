import subprocess
import whisper
import noisereduce as nr
import librosa
import soundfile as sf
from deep_translator import GoogleTranslator
from TTS.api import TTS
from pydub import AudioSegment


#Extract Audio
input_video = "input.mp4"
audio_file = "audio.wav"

subprocess.run([
    "ffmpeg", "-i", input_video,
    "-ac", "1", "-ar", "16000",
    "-vn", audio_file, "-y"
])

print("Audio extracted")


# Noise Reduction

audio, sr = librosa.load(audio_file, sr=16000)
clean_audio = nr.reduce_noise(y=audio, sr=sr)
sf.write("clean_audio.wav", clean_audio, sr)

print("Noise reduced")

# Whisper ASR

model = whisper.load_model("base")

result = model.transcribe("clean_audio.wav")

segments = result["segments"]

print("Transcription done")

#Translation

translated_segments = []

for seg in segments:
    translated = GoogleTranslator(source='auto', target='hi').translate(seg["text"])
    
    translated_segments.append({
        "start": seg["start"],
        "end": seg["end"],
        "text": translated
    })

print("Translation done")


#XTTS Voice Cloning

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

audio_files = []

for i, seg in enumerate(translated_segments):
    filename = f"seg_{i}.wav"
    
    tts.tts_to_file(
        text=seg["text"],
        speaker_wav="speaker.wav",  # YOUR VOICE SAMPLE
        language="hi",
        file_path=filename
    )
    
    audio_files.append(filename)

print("Voice cloning done")


# STEP 6: Merge Audio

final_audio = AudioSegment.silent(duration=0)

for i, seg in enumerate(translated_segments):
    audio = AudioSegment.from_wav(audio_files[i])
    
    silence_duration = int((seg["start"] * 1000) - len(final_audio))
    if silence_duration > 0:
        final_audio += AudioSegment.silent(duration=silence_duration)
    
    final_audio += audio

final_audio.export("final_audio.wav", format="wav")

print("Audio merged")


# Combine with Video

subprocess.run([
    "ffmpeg", "-i", input_video,
    "-i", "final_audio.wav",
    "-c:v", "copy",
    "-map", "0:v:0",
    "-map", "1:a:0",
    "-shortest",
    "dubbed_output.mp4",
    "-y"
])

print("Dubbing complete!")