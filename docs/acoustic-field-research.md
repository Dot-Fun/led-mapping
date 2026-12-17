# Acoustic Field research and field validation

**What the lights represent.** A bright patch means one or more nearby microphones heard an increase in sound. A quiet patch could mean silence, masking, poor coverage or a missing sensor. Five microphones can support independent local responses in an irregular installation. There is no validated spacing rule or footstep detection range for this hardware.

## Evidence and design choices

| Evidence | Design consequence |
| --- | --- |
| [Li and Hu](https://doi.org/10.1155/S1110865703212075) use energy ratios to localize a shared source. In an ideal free field, doubling distance quarters intensity, a drop of roughly 6 dB. [Sheng and Hu](https://doi.org/10.1109/TSP.2004.838930) examine multiple sources and sensor geometry. | Fixed gain helps preserve contrast. Terrain, tents, microphone differences, wind and competing sounds can overwhelm it. WLED levels have no calibrated conversion to distance. Blend contributions around the microphones and allow simultaneous peaks. |
| [Lostanlen et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0214168) evaluated adaptive frequency normalization for outdoor bird-call detection. | Learn each microphone's background by frequency band. Measure changes against that local baseline. Bird-call results give no accuracy estimate for footsteps or people. |
| [Gburrek et al.](https://arxiv.org/abs/2110.12820) describe sampling offsets and clock drift in wireless acoustic networks. [An outdoor localization study, Fig. 7](https://arxiv.org/pdf/2403.20130), uses GPS pulse-per-second timing. | Audio Sync packets lack aligned waveforms and capture timestamps. UDP arrival order cannot establish time of flight. Avoid estimating positions from packet delay. |
| [Zhao et al.](https://www.isca-archive.org/interspeech_2024/zhao24_interspeech.pdf) model the acoustic echo path for echo cancellation. | Suppress similar changes heard across several boxes conservatively. A music meter cannot reconstruct each speaker-to-mic path. A nearby speaker may appear local, and a real crowd response may look like shared music. |
| [Jones et al.](https://doi.org/10.1121/2.0001413) examine windscreen and microphone elevation in outdoor measurements. [NIOSH](https://www.cdc.gov/niosh/noise/prevent/understand.html) recommends a windscreen during noise measurements. | Fit wind protection before calibration. Repeat tests in actual weather. Filtering a distorted signal cannot recover masked sounds. |

## Sender evidence

WLED [0.14.4](https://github.com/wled/WLED/blob/v0.14.4/usermods/audioreactive/audio_reactive.h#L1267-L1298) and [0.15.0](https://github.com/wled/WLED/blob/v0.15.0/usermods/audioreactive/audio_reactive.h#L1306-L1338) keep audio processing enabled during realtime playback in Send mode when the audio source is initialized. That code path provides no guarantee of sustained frame rate on a given board.

The ESP32 Audio Sync v2 packet is 44 bytes, little endian. [0.14.4](https://github.com/wled/WLED/blob/v0.14.4/usermods/audioreactive/audio_reactive.h#L602-L612) uses implicit alignment. [0.15.0](https://github.com/wled/WLED/blob/v0.15.0/usermods/audioreactive/audio_reactive.h#L591-L603) explicitly reserves the same positions. The [sender](https://github.com/wled/WLED/blob/v0.15.0/usermods/audioreactive/audio_reactive.h#L995-L1016) transmits a six-byte `00002\0` header, levels at offsets 8 and 12, peak flag at 16, 16 frequency bins at 18 and magnitude and major peak at 36 and 40. Even the field named `sampleRaw` can be gain-controlled. No sender identity, sequence number or timestamp is included. Source IP distinguishes known senders on the installation network but offers no authentication.

## Field validation

This is a proposed test, with no physical results recorded here. Start with the [hardware checklist](hardware-and-fleet.md#acoustic-field-microphone-setup). Leave the boxes in their actual deployment positions.

1. **Establish a baseline.** Record board, firmware, microphone gain, wind protection, weather and show settings. Run the same show for five minutes each with senders off and on. Compare delivered frame rate and inspect for stalls, flicker and stale microphones. Target less than 5% frame-rate loss under full load.
2. **Separate ambient triggers.** After background learning, observe two minutes each of ambient noise and music alone at show volume. Count unexpected lighting responses per minute with suppression off and on. Keep the song, volume, effect and sensitivity fixed. Repeat in wind when possible.
3. **Sample real paths.** Mark likely entrances, quiet stretches, gaps between boxes and areas near loudspeakers. At each mark, separately test normal footsteps, conversation and a clap three times each. Allow the response to fade between trials. Repeat with music playing. Record which regions reacted and whether each response was heard, weak or missed. Leave unsampled areas untested. A successful clap says little about footsteps.
4. **Measure latency.** Film ten visible hand claps near a microphone and the responding LEDs together at a known frame rate. Divide the frame gap from hand contact to first visible change by the frame rate. Report median and worst case against the 250 ms target. Avoid recording bystanders or audio.
5. **Check independence and recovery.** Trigger two distant regions simultaneously. Stop one sender, then all senders. Confirm affected regions decay without enlarging surviving regions, the underlying show continues and returning microphones recover. Check that a manual placement still matches the box after any new solve.

Keep a per-location tally of responses over trials alongside the music-only false-trigger rate. Tune on one route, then repeat on another. If a route remains inaudible, improve the microphone mounting or add a nearby sensor. Increasing visual spread only enlarges the response to sounds already detected.
