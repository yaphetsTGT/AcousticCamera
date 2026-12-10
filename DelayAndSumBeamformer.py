import numpy as np
import Geometry
import Constants

def DelayAndSumBeamformer(mic_signals, SourcePosition3D):
    """
    Perform delay-and-sum beamforming for a given grid position.

    Parameters:
    mic_signals (list of np.ndarray): List of microphone signals.
    SourcePosition3D (tuple): The 3D position of the source.

    Returns:
    float: The beamformed signal value at the specified grid position.
    """
    num_mics = mic_signals.shape[1]
    if num_mics == 0:
        raise ValueError("No microphone signals provided.")

    delays = np.zeros(num_mics)
    for m in range(num_mics):
        delays[m] = np.linalg.norm(SourcePosition3D - Geometry.CoordinatesOfMicrophones[m]) / Geometry.SpeedOfSound
    delays -= np.min(delays)  # Normalize delays to start from zero
    delays = np.round(delays * Constants.SAMPLE_RATE).astype(int)  # Convert to sample indices
    y = np.zeros(mic_signals.shape[0] - np.max(delays), dtype=np.float32)
    for m in range(num_mics):
        y += mic_signals[delays[m]:delays[m] + y.shape[0], m]

    return y / num_mics  # Average the summed signal
