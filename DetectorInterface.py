class CDetectorInterface(object):

    def __init__(self, SamplingRate):
        self._SamplingRate = SamplingRate

    def ProcessNewBlock(self, AudioBlock):
        """
        Process a new block of audio data.

        :param AudioBlock: The new block of audio data to process. The columns correspond to the microphone channels, and the rows correspond to the samples in time.
        the columns are normalized to zero mean and unit variance, and the output must be normalized to sum to 1
        :return: image with probabilities for a sound source for each pixel
        """
        raise NotImplementedError("Subclasses should implement this method.")