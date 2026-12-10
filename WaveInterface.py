import numpy as np
from datetime import datetime, timedelta

# define a class, which gets the stereo buffer of the microphone, append it to the whole recording and finally save the wavefile
class CWaveFileInterface():
    
    def __init__(self, filename = 'output', samplerate = 44100, channels = 2):
        self.filename = filename
        self.samplerate = samplerate
        self.channels = channels
        self.recording = []
        self.__RecordedDurationInSamples = 0
        self.__FirstAppend = True
        self.__Time = 0.0

    def append_data(self, data):
        """
        Appends the recorded audio data to the internal recording buffer.
        
        Parameters:
        - data: The recorded audio data to append.
        """
        if self.__FirstAppend:
            self.__FirstAppend = False
            StartOffset = data.shape[0] / self.samplerate
            now = datetime.now() - timedelta(seconds=StartOffset)
            self.__Time = now.strftime("%Y-%m-%d %H:%M:%S.%f")
        # convert to int16
        data = (data * 32767).astype(np.int16)
        self.__RecordedDurationInSamples += data.shape[0]
        self.recording.append(data)

    def GetRecordedDurationInSeconds(self):
        """
        Returns the total duration of the recorded audio in seconds.
        
        Returns:
        - The total duration of the recorded audio in seconds.
        """
        return self.__RecordedDurationInSamples / self.samplerate

    def save_to_file(self):
        """
        Saves the recorded audio data to a wave file.
        """
        import wave
        with wave.open('output.wav', 'wb') as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)  # Assuming 16-bit audio
            wf.setframerate(self.samplerate)
            wf.writeframes(b''.join([d.tobytes() for d in self.recording]))